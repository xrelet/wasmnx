#include "recompiler/ir_to_wasm.hpp"
#include "interpose/interpose_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/terminal.h"
#include "dynarmic/ir/type.h"

namespace wasmnx::recompiler {

namespace {

using namespace wasmnx::wasm;
using IRBlock = Dynarmic::IR::Block;
using IRInst = Dynarmic::IR::Inst;
using IROp = Dynarmic::IR::Opcode;
using IRType = Dynarmic::IR::Type;
using IRValue = Dynarmic::IR::Value;
using IRCond = Dynarmic::IR::Cond;
using HostImport = wasmnx::abi::HostImport;
using FpHelperOp = wasmnx::abi::FpHelperOp;
using VecHelperOp = wasmnx::abi::VecHelperOp;

constexpr u32 kMemRam   = 0;
constexpr u32 kMemPt    = 1;
// Multi-value guest function parameters: (ctx, x0, x1, x2, x3, sp) -> (x0, x1, x2, x3, sp)
constexpr u32 kParamCtx = 0;
constexpr u32 kParamX0  = 1;
constexpr u32 kParamX1  = 2;
constexpr u32 kParamX2  = 3;
constexpr u32 kParamX3  = 4;
constexpr u32 kParamSp  = 5;
constexpr u32 kNumMvParams = 6;

// Scratch v128 slots right after CpuContext::v[0..31] (0x150..0x34F) inside the 0x400-byte stride
constexpr u32 kScratchVecRd  = 32;  // 0x350
constexpr u32 kScratchVecRn  = 33;  // 0x360
constexpr u32 kScratchVecRm  = 34;  // 0x370

constexpr u32 HostFn(HostImport h) {
    return static_cast<u32>(h);
}

// Most backward branches between two chances for another thread to run. The host lowers it for slow
// loops, where a frame would otherwise wait behind a loading thread of the same core.
constexpr u32 kMaxYieldFuel = 0x4000;

// Internal module-level helper function indices (emitted right after all guest functions)
struct ModuleHelpers {
    u32 ty_guest_func = 0;
    u32 fn_mulhi_u64 = 0;
    u32 fn_mulhi_s64 = 0;
    u32 fn_f16_to_f32 = 0;
    u32 fn_f32_to_f16 = 0;
    u32 fn_pt_ld8 = 0;
    u32 fn_pt_ld16 = 0;
    u32 fn_pt_ld32 = 0;
    u32 fn_pt_ld64 = 0;
    u32 fn_pt_ld128 = 0;
    u32 fn_pt_st8 = 0;
    u32 fn_pt_st16 = 0;
    u32 fn_pt_st32 = 0;
    u32 fn_pt_st64 = 0;
    u32 fn_pt_st128 = 0;
    u32 fn_landing_pad = 0;
    u32 shard_begin = 0;
    u32 shard_end = 0;
};

// Compact pure-WASM64 PageTable load helper (used on cold paths and unaligned / cross-page fallback)
std::vector<u8> BuildPtReadHelper(u32 bytesize) {
    // params: 0 = ctx (i64), 1 = va (i64)
    FuncBuilder fb(2);
    const u32 loc_pte = fb.AddLocal(ValType::I64);
    const u32 loc_off = fb.AddLocal(ValType::I64);

    // Check va < kVaSize && (bytesize == 1 || (va & 0xFFF) <= (0x1000 - bytesize))
    fb.LocalGet(1);
    fb.I64ConstU(abi::kPageMask);
    fb.I64And();
    fb.LocalSet(loc_off);

    fb.LocalGet(1);
    fb.I64ConstU(abi::kVaSize);
    fb.I64LtU();
    if (bytesize > 1) {
        fb.LocalGet(loc_off);
        fb.I64ConstU(abi::kPageSize - bytesize);
        fb.I64LeU();
        fb.I32And();
    }
    fb.If(BlockType::Empty);
        fb.LocalGet(1);
        fb.I64Const(abi::kPageShift);
        fb.I64ShrU();
        fb.I64Const(3);
        fb.I64Shl();
        fb.I64Load(3, 0, kMemPt);
        fb.LocalTee(loc_pte);
        fb.I32WrapI64();
        fb.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteRead));
        fb.I32And();
        fb.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteRead));
        fb.I32Eq();
        fb.If(BlockType::Empty);
            fb.LocalGet(loc_pte);
            fb.I64ConstU(abi::kPteAddrMask);
            fb.I64And();
            fb.LocalGet(loc_off);
            fb.I64Or();
            switch (bytesize) {
            case 1:  fb.I32Load8U(0, 0, kMemRam); break;
            case 2:  fb.I32Load16U(0, 0, kMemRam); break;
            case 4:  fb.I32Load(0, 0, kMemRam); break;
            case 8:  fb.I64Load(0, 0, kMemRam); break;
            case 16: fb.SimdMem(SimdOp::V128Load, 0, 0, kMemRam); break;
            }
            fb.Return();
        fb.End();
    fb.End();

    // Slow path (unaligned page-crossing, unmapped, or fault)
    fb.LocalGet(0);
    fb.LocalGet(1);
    if (bytesize == 16) {
        fb.ReturnCall(static_cast<u32>(HostImport::MemRead128));
    } else if (bytesize == 8) {
        fb.I32ConstU(8);
        fb.ReturnCall(static_cast<u32>(HostImport::MemReadSlow));
    } else {
        fb.I32ConstU(bytesize);
        fb.Call(static_cast<u32>(HostImport::MemReadSlow));
        fb.I32WrapI64();
    }
    return fb.Finish();
}

// Compact pure-WASM64 PageTable store helper (tail-call slow path on demand-zero/page-crossing)
std::vector<u8> BuildPtWriteHelper(u32 bytesize) {
    // params: 0 = ctx (i64), 1 = va (i64), 2 = val (i32/i64/v128)
    FuncBuilder fb(3);
    const u32 loc_pte = fb.AddLocal(ValType::I64);
    const u32 loc_off = fb.AddLocal(ValType::I64);

    fb.LocalGet(1);
    fb.I64ConstU(abi::kPageMask);
    fb.I64And();
    fb.LocalSet(loc_off);

    fb.LocalGet(1);
    fb.I64ConstU(abi::kVaSize);
    fb.I64LtU();
    if (bytesize > 1) {
        fb.LocalGet(loc_off);
        fb.I64ConstU(abi::kPageSize - bytesize);
        fb.I64LeU();
        fb.I32And();
    }
    fb.If(BlockType::Empty);
        fb.LocalGet(1);
        fb.I64Const(abi::kPageShift);
        fb.I64ShrU();
        fb.I64Const(3);
        fb.I64Shl();
        fb.I64Load(3, 0, kMemPt);
        fb.LocalTee(loc_pte);
        fb.I32WrapI64();
        fb.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteWrite));
        fb.I32And();
        fb.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteWrite));
        fb.I32Eq();
        fb.If(BlockType::Empty);
            fb.LocalGet(loc_pte);
            fb.I64ConstU(abi::kPteAddrMask);
            fb.I64And();
            fb.LocalGet(loc_off);
            fb.I64Or();
            fb.LocalGet(2);
            switch (bytesize) {
            case 1:  fb.I32Store8(0, 0, kMemRam); break;
            case 2:  fb.I32Store16(0, 0, kMemRam); break;
            case 4:  fb.I32Store(0, 0, kMemRam); break;
            case 8:  fb.I64Store(0, 0, kMemRam); break;
            case 16: fb.SimdMem(SimdOp::V128Store, 0, 0, kMemRam); break;
            }
            fb.Return();
        fb.End();
    fb.End();

    fb.LocalGet(0);
    fb.LocalGet(1);
    if (bytesize == 16) {
        fb.LocalGet(2);
        fb.ReturnCall(static_cast<u32>(HostImport::MemWrite128));
    } else {
        fb.LocalGet(2);
        if (bytesize < 8) {
            fb.I64ExtendI32U();
        }
        fb.I32ConstU(bytesize);
        fb.ReturnCall(static_cast<u32>(HostImport::MemWriteSlow));
    }
    return fb.Finish();
}

// Emit internal pure-WASM helper: (a: i64, b: i64) -> i64 = (u128(a) * u128(b)) >> 64
std::vector<u8> BuildMulHiU64Helper() {
    FuncBuilder fb(2);  // param 0 = a, param 1 = b
    const u32 a_lo = fb.AddLocal(ValType::I64);
    const u32 a_hi = fb.AddLocal(ValType::I64);
    const u32 b_lo = fb.AddLocal(ValType::I64);
    const u32 b_hi = fb.AddLocal(ValType::I64);
    const u32 p0   = fb.AddLocal(ValType::I64);
    const u32 p1   = fb.AddLocal(ValType::I64);
    const u32 p2   = fb.AddLocal(ValType::I64);
    const u32 mid  = fb.AddLocal(ValType::I64);

    // a_lo = a & 0xFFFFFFFF; a_hi = a >> 32
    fb.LocalGet(0); fb.I64ConstU(0xFFFFFFFFULL); fb.I64And(); fb.LocalSet(a_lo);
    fb.LocalGet(0); fb.I64Const(32); fb.I64ShrU(); fb.LocalSet(a_hi);
    // b_lo = b & 0xFFFFFFFF; b_hi = b >> 32
    fb.LocalGet(1); fb.I64ConstU(0xFFFFFFFFULL); fb.I64And(); fb.LocalSet(b_lo);
    fb.LocalGet(1); fb.I64Const(32); fb.I64ShrU(); fb.LocalSet(b_hi);

    fb.LocalGet(a_lo); fb.LocalGet(b_lo); fb.I64Mul(); fb.LocalSet(p0);
    fb.LocalGet(a_lo); fb.LocalGet(b_hi); fb.I64Mul(); fb.LocalSet(p1);
    fb.LocalGet(a_hi); fb.LocalGet(b_lo); fb.I64Mul(); fb.LocalSet(p2);

    // mid = (p0 >> 32) + (p1 & 0xFFFFFFFF) + (p2 & 0xFFFFFFFF)
    fb.LocalGet(p0); fb.I64Const(32); fb.I64ShrU();
    fb.LocalGet(p1); fb.I64ConstU(0xFFFFFFFFULL); fb.I64And(); fb.I64Add();
    fb.LocalGet(p2); fb.I64ConstU(0xFFFFFFFFULL); fb.I64And(); fb.I64Add();
    fb.LocalSet(mid);

    // res = a_hi * b_hi + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
    fb.LocalGet(a_hi); fb.LocalGet(b_hi); fb.I64Mul();
    fb.LocalGet(p1); fb.I64Const(32); fb.I64ShrU(); fb.I64Add();
    fb.LocalGet(p2); fb.I64Const(32); fb.I64ShrU(); fb.I64Add();
    fb.LocalGet(mid); fb.I64Const(32); fb.I64ShrU(); fb.I64Add();
    return fb.Finish();
}

// Emit internal pure-WASM helper: (a: i64, b: i64) -> i64 = (i128(a) * i128(b)) >> 64
std::vector<u8> BuildMulHiS64Helper(u32 fn_mulhi_u64) {
    FuncBuilder fb(2);
    // hi_u - ((a <s 0) ? b : 0) - ((b <s 0) ? a : 0)
    fb.LocalGet(0); fb.LocalGet(1); fb.Call(fn_mulhi_u64);

    fb.LocalGet(1); fb.I64Const(0);
    fb.LocalGet(0); fb.I64Const(0); fb.I64LtS();
    fb.Select();
    fb.I64Sub();

    fb.LocalGet(0); fb.I64Const(0);
    fb.LocalGet(1); fb.I64Const(0); fb.I64LtS();
    fb.Select();
    fb.I64Sub();
    return fb.Finish();
}

// Emit internal pure-WASM IEEE-754 F16 -> F32 bit conversion: (h: i32) -> i32
std::vector<u8> BuildF16ToF32Helper() {
    FuncBuilder fb(1);  // param 0 = h (low 16 bits)
    const u32 sign = fb.AddLocal(ValType::I32);
    const u32 exp  = fb.AddLocal(ValType::I32);
    const u32 mant = fb.AddLocal(ValType::I32);

    fb.LocalGet(0); fb.I32ConstU(0x8000u); fb.I32And(); fb.I32Const(16); fb.I32Shl(); fb.LocalSet(sign);
    fb.LocalGet(0); fb.I32Const(10); fb.I32ShrU(); fb.I32Const(0x1F); fb.I32And(); fb.LocalSet(exp);
    fb.LocalGet(0); fb.I32Const(0x3FF); fb.I32And(); fb.LocalSet(mant);

    // exp == 0
    fb.LocalGet(exp); fb.I32Eqz();
    fb.If(BlockType::I32);
        fb.LocalGet(mant); fb.I32Eqz();
        fb.If(BlockType::I32);
            fb.LocalGet(sign);
        fb.Else();
            // Subnormal: normalize mantissa
            const u32 e_loc = fb.AddLocal(ValType::I32);
            fb.I32Const(127 - 14); fb.LocalSet(e_loc);
            fb.Loop();
                fb.LocalGet(mant); fb.I32Const(0x400); fb.I32And(); fb.I32Eqz();
                fb.If();
                    fb.LocalGet(mant); fb.I32Const(1); fb.I32Shl(); fb.LocalSet(mant);
                    fb.LocalGet(e_loc); fb.I32Const(1); fb.I32Sub(); fb.LocalSet(e_loc);
                    fb.Br(1);
                fb.End();
            fb.End();
            fb.LocalGet(sign);
            fb.LocalGet(e_loc); fb.I32Const(23); fb.I32Shl(); fb.I32Or();
            fb.LocalGet(mant); fb.I32Const(0x3FF); fb.I32And(); fb.I32Const(13); fb.I32Shl(); fb.I32Or();
        fb.End();
    fb.Else();
        // exp == 31 (Inf / NaN)
        fb.LocalGet(exp); fb.I32Const(31); fb.I32Eq();
        fb.If(BlockType::I32);
            fb.LocalGet(sign);
            fb.I32ConstU(0x7F800000u); fb.I32Or();
            fb.LocalGet(mant); fb.I32Const(13); fb.I32Shl(); fb.I32Or();
            // Quiet NaN bit if mant != 0
            fb.I32ConstU(0x00400000u); fb.I32Const(0); fb.LocalGet(mant); fb.Select(); fb.I32Or();
        fb.Else();
            // Normal
            fb.LocalGet(sign);
            fb.LocalGet(exp); fb.I32Const(127 - 15); fb.I32Add(); fb.I32Const(23); fb.I32Shl(); fb.I32Or();
            fb.LocalGet(mant); fb.I32Const(13); fb.I32Shl(); fb.I32Or();
        fb.End();
    fb.End();
    return fb.Finish();
}

// Emit internal pure-WASM IEEE-754 F32 -> F16 bit conversion (RNE): (f: i32) -> i32
std::vector<u8> BuildF32ToF16Helper() {
    FuncBuilder fb(1);  // param 0 = f bits
    const u32 sign = fb.AddLocal(ValType::I32);
    const u32 exp  = fb.AddLocal(ValType::I32);
    const u32 mant = fb.AddLocal(ValType::I32);

    fb.LocalGet(0); fb.I32Const(16); fb.I32ShrU(); fb.I32ConstU(0x8000u); fb.I32And(); fb.LocalSet(sign);
    fb.LocalGet(0); fb.I32Const(23); fb.I32ShrU(); fb.I32Const(0xFF); fb.I32And(); fb.LocalSet(exp);
    fb.LocalGet(0); fb.I32ConstU(0x7FFFFFu); fb.I32And(); fb.LocalSet(mant);

    // exp == 255 -> Inf or NaN
    fb.LocalGet(exp); fb.I32Const(255); fb.I32Eq();
    fb.If(BlockType::I32);
        fb.LocalGet(mant); fb.I32Eqz();
        fb.If(BlockType::I32);
            fb.LocalGet(sign); fb.I32Const(0x7C00); fb.I32Or();
        fb.Else();
            fb.LocalGet(sign); fb.I32Const(0x7E00); fb.I32Or();
            fb.LocalGet(mant); fb.I32Const(13); fb.I32ShrU(); fb.I32Or();
        fb.End();
    fb.Else();
        const u32 new_exp = fb.AddLocal(ValType::I32);
        fb.LocalGet(exp); fb.I32Const(127 - 15); fb.I32Sub(); fb.LocalSet(new_exp);
        // Overflow -> Inf
        fb.LocalGet(new_exp); fb.I32Const(31); fb.I32GeS();
        fb.If(BlockType::I32);
            fb.LocalGet(sign); fb.I32Const(0x7C00); fb.I32Or();
        fb.Else();
            // Subnormal / underflow
            fb.LocalGet(new_exp); fb.I32Const(0); fb.I32LeS();
            fb.If(BlockType::I32);
                fb.LocalGet(new_exp); fb.I32Const(-10); fb.I32LtS();
                fb.If(BlockType::I32);
                    fb.LocalGet(sign);
                fb.Else();
                    const u32 shift = fb.AddLocal(ValType::I32);
                    fb.I32Const(14); fb.LocalGet(new_exp); fb.I32Sub(); fb.LocalSet(shift);
                    fb.LocalGet(mant); fb.I32ConstU(0x800000u); fb.I32Or(); fb.LocalSet(mant);
                    // Round to nearest even
                    fb.LocalGet(mant);
                    fb.I32Const(1); fb.LocalGet(shift); fb.I32Const(1); fb.I32Sub(); fb.I32Shl();
                    fb.I32Const(1); fb.I32Sub();
                    fb.LocalGet(mant); fb.LocalGet(shift); fb.I32ShrU(); fb.I32Const(1); fb.I32And();
                    fb.I32Add(); fb.I32Add();
                    fb.LocalGet(shift); fb.I32ShrU();
                    fb.LocalGet(sign); fb.I32Or();
                fb.End();
            fb.Else();
                // Normal with round-to-nearest-even
                fb.LocalGet(mant);
                fb.I32Const(0xFFF);
                fb.LocalGet(mant); fb.I32Const(13); fb.I32ShrU(); fb.I32Const(1); fb.I32And();
                fb.I32Add(); fb.I32Add();
                fb.LocalSet(mant);
                fb.LocalGet(mant); fb.I32ConstU(0x800000u); fb.I32And();
                fb.If();
                    fb.I32Const(0); fb.LocalSet(mant);
                    fb.LocalGet(new_exp); fb.I32Const(1); fb.I32Add(); fb.LocalSet(new_exp);
                fb.End();
                fb.LocalGet(new_exp); fb.I32Const(31); fb.I32GeS();
                fb.If(BlockType::I32);
                    fb.LocalGet(sign); fb.I32Const(0x7C00); fb.I32Or();
                fb.Else();
                    fb.LocalGet(sign);
                    fb.LocalGet(new_exp); fb.I32Const(10); fb.I32Shl(); fb.I32Or();
                    fb.LocalGet(mant); fb.I32Const(13); fb.I32ShrU(); fb.I32Or();
                fb.End();
            fb.End();
        fb.End();
    fb.End();
    return fb.Finish();
}

// Build an interposed wrapper function with uniform multi-value signature:
//   (ctx, x0, x1, x2, x3, sp) -> (x0, x1, x2, x3, sp)
//   1. ctx->pc = ctx->x[30] (LR)
//   2. Spill x0..x3, sp to ctx
//   3. interpose(ctx, hook_id)
//   4. Reload x0..x3, sp from ctx and return them
std::vector<u8> BuildInterposeFunction(u32 hook_id) {
    FuncBuilder fb(kNumMvParams);
    // Set ctx->pc = ctx->x[30] (LR) BEFORE calling interpose so caller return check passes
    // unless the interpose handler intentionally overrides ctx->pc.
    fb.LocalGet(kParamCtx);
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffX + 30 * 8, kMemRam);
    fb.I64Store(3, abi::kOffPc, kMemRam);

    // Spill promoted hot regs to CpuContext for host interpose handler
    for (u32 r = 0; r < 4; ++r) {
        fb.LocalGet(kParamCtx);
        fb.LocalGet(kParamX0 + r);
        fb.I64Store(3, abi::kOffX + r * 8, kMemRam);
    }
    fb.LocalGet(kParamCtx);
    fb.LocalGet(kParamSp);
    fb.I64Store(3, abi::kOffSp, kMemRam);

    fb.LocalGet(kParamCtx);
    fb.I32ConstU(hook_id);
    fb.Call(HostFn(HostImport::Interpose));

    // Reload promoted hot regs directly onto multi-value return stack
    for (u32 r = 0; r < 4; ++r) {
        fb.LocalGet(kParamCtx);
        fb.I64Load(3, abi::kOffX + r * 8, kMemRam);
    }
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffSp, kMemRam);
    fb.Return();
    return fb.Finish();
}

// Build a thin (ctx: i64) -> () entry wrapper calling a specific multi-value guest function
std::vector<u8> BuildThinDirectEntryWrapper(u32 target_mv_wasm_idx) {
    FuncBuilder fb(1);  // param 0 = ctx
    const u32 r_x0 = fb.AddLocal(ValType::I64);
    const u32 r_x1 = fb.AddLocal(ValType::I64);
    const u32 r_x2 = fb.AddLocal(ValType::I64);
    const u32 r_x3 = fb.AddLocal(ValType::I64);
    const u32 r_sp = fb.AddLocal(ValType::I64);

    fb.LocalGet(kParamCtx);
    for (u32 r = 0; r < 4; ++r) {
        fb.LocalGet(kParamCtx);
        fb.I64Load(3, abi::kOffX + r * 8, kMemRam);
    }
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffSp, kMemRam);

    fb.Call(target_mv_wasm_idx);

    fb.LocalSet(r_sp);
    fb.LocalSet(r_x3);
    fb.LocalSet(r_x2);
    fb.LocalSet(r_x1);
    fb.LocalSet(r_x0);

    fb.LocalGet(kParamCtx); fb.LocalGet(r_x0); fb.I64Store(3, abi::kOffX + 0,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x1); fb.I64Store(3, abi::kOffX + 8,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x2); fb.I64Store(3, abi::kOffX + 16, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x3); fb.I64Store(3, abi::kOffX + 24, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_sp); fb.I64Store(3, abi::kOffSp,     kMemRam);
    return fb.Finish();
}

// Build universal thin entry wrapper: call_fn(ctx: i64, dispatch_slot: i32) -> ()
std::vector<u8> BuildCallFnTrampoline(u32 ty_mv_guest) {
    FuncBuilder fb(2);  // param 0 = ctx, param 1 = slot
    const u32 r_x0 = fb.AddLocal(ValType::I64);
    const u32 r_x1 = fb.AddLocal(ValType::I64);
    const u32 r_x2 = fb.AddLocal(ValType::I64);
    const u32 r_x3 = fb.AddLocal(ValType::I64);
    const u32 r_sp = fb.AddLocal(ValType::I64);

    fb.LocalGet(kParamCtx);
    for (u32 r = 0; r < 4; ++r) {
        fb.LocalGet(kParamCtx);
        fb.I64Load(3, abi::kOffX + r * 8, kMemRam);
    }
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffSp, kMemRam);
    fb.LocalGet(1);  // dispatch_slot
    fb.CallIndirect(ty_mv_guest, 0);

    fb.LocalSet(r_sp);
    fb.LocalSet(r_x3);
    fb.LocalSet(r_x2);
    fb.LocalSet(r_x1);
    fb.LocalSet(r_x0);

    fb.LocalGet(kParamCtx); fb.LocalGet(r_x0); fb.I64Store(3, abi::kOffX + 0,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x1); fb.I64Store(3, abi::kOffX + 8,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x2); fb.I64Store(3, abi::kOffX + 16, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x3); fb.I64Store(3, abi::kOffX + 24, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_sp); fb.I64Store(3, abi::kOffSp,     kMemRam);
    return fb.Finish();
}

// Build universal thin entry wrapper: run(ctx: i64) -> () dispatching via resolve_pc(ctx->pc)
// Tail-calls the landing pad at ctx->pc, or returns the hot registers if there is no code for it
std::vector<u8> BuildLandingPadHelper(u32 ty_mv_guest) {
    FuncBuilder fb(kNumMvParams);
    const u32 loc_slot = fb.AddLocal(ValType::I32);
    for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffPc, kMemRam);
    fb.Call(HostFn(HostImport::ResolvePc));
    fb.LocalTee(loc_slot);
    fb.If(BlockType::Empty);
        for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
        fb.LocalGet(loc_slot);
        fb.ReturnCallIndirect(ty_mv_guest, 0);
    fb.End();
    fb.Return();
    return fb.Finish();
}

std::vector<u8> BuildRunTrampoline(u32 ty_mv_guest) {
    FuncBuilder fb(1);  // param 0 = ctx
    const u32 r_x0 = fb.AddLocal(ValType::I64);
    const u32 r_x1 = fb.AddLocal(ValType::I64);
    const u32 r_x2 = fb.AddLocal(ValType::I64);
    const u32 r_x3 = fb.AddLocal(ValType::I64);
    const u32 r_sp = fb.AddLocal(ValType::I64);

    fb.LocalGet(kParamCtx);
    for (u32 r = 0; r < 4; ++r) {
        fb.LocalGet(kParamCtx);
        fb.I64Load(3, abi::kOffX + r * 8, kMemRam);
    }
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffSp, kMemRam);
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffPc, kMemRam);
    fb.Call(HostFn(HostImport::ResolvePc));
    fb.CallIndirect(ty_mv_guest, 0);

    fb.LocalSet(r_sp);
    fb.LocalSet(r_x3);
    fb.LocalSet(r_x2);
    fb.LocalSet(r_x1);
    fb.LocalSet(r_x0);

    fb.LocalGet(kParamCtx); fb.LocalGet(r_x0); fb.I64Store(3, abi::kOffX + 0,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x1); fb.I64Store(3, abi::kOffX + 8,  kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x2); fb.I64Store(3, abi::kOffX + 16, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_x3); fb.I64Store(3, abi::kOffX + 24, kMemRam);
    fb.LocalGet(kParamCtx); fb.LocalGet(r_sp); fb.I64Store(3, abi::kOffSp,     kMemRam);
    return fb.Finish();
}

struct SplitBlockLoc {
    u32 chunk_idx = 0;
    u32 local_idx = 0;
};

struct SplitChunkContext {
    std::vector<std::vector<u32>> chunks;  // chunk_idx -> global block indices in fn_.blocks
    std::vector<SplitBlockLoc> block_loc;  // global_blk_idx -> (chunk_idx, local_idx)
    std::vector<u32> chunk_wasm_idx;       // chunk_idx -> WASM func index (ty_mv_chunk)
    u32 br_dispatch_wasm_idx = 0;          // WASM func index (ty_mv_guest) when has_br_dispatch
    bool has_br_dispatch = false;
};

struct ExtraWasmFunc {
    u32 type_idx = 0;
    std::vector<u8> body;
};

// Per-function WASM emitter
class FunctionEmitter {
public:
    FunctionEmitter(const LiftedModule& mod,
                    const LiftedFunction& fn,
                    const EmitOptions& opts,
                    const ModuleHelpers& helpers,
                    EmitStats* stats,
                    const SplitChunkContext* chunk_ctx = nullptr,
                    u32 my_chunk_idx = 0,
                    bool inline_pt_fastpath = false)
        : mod_(mod),
          fn_(fn),
          opts_(opts),
          helpers_(helpers),
          stats_(stats),
          chunk_ctx_(chunk_ctx),
          my_chunk_idx_(my_chunk_idx),
          inline_pt_fastpath_(inline_pt_fastpath),
          fb_(chunk_ctx ? (kNumMvParams + 1) : kNumMvParams) {
        loc_blk_idx_   = chunk_ctx ? kNumMvParams : fb_.AddLocal(ValType::I32);
        loc_check_bit_ = fb_.AddLocal(ValType::I32);
        loc_tmp32_a_   = fb_.AddLocal(ValType::I32);
        loc_tmp32_b_   = fb_.AddLocal(ValType::I32);
        loc_tmp32_c_   = fb_.AddLocal(ValType::I32);
        loc_tmp64_a_   = fb_.AddLocal(ValType::I64);
        loc_tmp64_b_   = fb_.AddLocal(ValType::I64);
        loc_tmp64_c_   = fb_.AddLocal(ValType::I64);
        loc_tmp64_d_   = fb_.AddLocal(ValType::I64);
        loc_tmpf32_a_  = fb_.AddLocal(ValType::F32);
        loc_tmpf32_b_  = fb_.AddLocal(ValType::F32);
        loc_tmpf64_a_  = fb_.AddLocal(ValType::F64);
        loc_tmpf64_b_  = fb_.AddLocal(ValType::F64);
        loc_tmpv128_a_ = fb_.AddLocal(ValType::V128);
        loc_tmpv128_b_ = fb_.AddLocal(ValType::V128);
        loc_tmpv128_c_ = fb_.AddLocal(ValType::V128);
    }

    std::vector<u8> Emit() {
        if (chunk_ctx_) {
            const auto& my_blocks = chunk_ctx_->chunks[my_chunk_idx_];
            const u32 num_local = static_cast<u32>(my_blocks.size());
            if (num_local == 0) {
                EmitReturnHotRegs();
                return fb_.Finish();
            }

            fb_.Loop();  // $dispatch
            for (u32 i = 0; i < num_local; ++i) {
                fb_.Block();
            }
            fb_.LocalGet(loc_blk_idx_);
            std::vector<u32> targets(num_local);
            for (u32 i = 0; i < num_local; ++i) targets[i] = i;
            fb_.BrTable(targets, 0);

            for (u32 i = 0; i < num_local; ++i) {
                fb_.End();
                base_dispatch_depth_ = (num_local - 1) - i;
                extra_depth_ = 0;
                EmitBlock(fn_.blocks[my_blocks[i]]);
            }

            fb_.End();  // Close loop $dispatch
            EmitReturnHotRegs();
            return fb_.Finish();
        }

        const u32 num_blocks = static_cast<u32>(fn_.blocks.size());
        if (num_blocks == 0) {
            EmitReturnHotRegs();
            return fb_.Finish();
        }

        // Pre-sort (pc, blk_idx) pairs for intra-function BR binary search dispatch
        u32 br_block_count = 0;
        sorted_blocks_.reserve(num_blocks);
        for (u32 i = 0; i < num_blocks; ++i) {
            sorted_blocks_.emplace_back(fn_.blocks[i].pc, i);
            if (fn_.blocks[i].is_br) ++br_block_count;
        }
        std::sort(sorted_blocks_.begin(), sorted_blocks_.end());

        // Share a single intra-function BR dispatch block when multiple BR sites exist,
        // avoiding O(num_br * num_blocks) bytecode blowup in multi-switch / VM functions.
        use_shared_br_block_ = (br_block_count > 1 && num_blocks > 1);
        shared_br_slot_ = num_blocks;
        const u32 dispatch_slots = use_shared_br_block_ ? (num_blocks + 1) : num_blocks;

        // Use structured (loop $dispatch (block $b_{M-1} ... (block $b_0 br_table) ...))
        // Even for M == 1, the loop cleanly supports self-loops!
        fb_.Loop();  // $dispatch
        for (u32 i = 0; i < dispatch_slots; ++i) {
            fb_.Block();
        }
        fb_.LocalGet(loc_blk_idx_);
        std::vector<u32> targets(dispatch_slots);
        for (u32 i = 0; i < dispatch_slots; ++i) targets[i] = i;
        fb_.BrTable(targets, 0);

        for (u32 i = 0; i < num_blocks; ++i) {
            fb_.End();  // Close block $b_i -> execution for block i lands here!
            // From here, $dispatch is at depth (dispatch_slots - 1 - i)
            base_dispatch_depth_ = (dispatch_slots - 1) - i;
            extra_depth_ = 0;

            EmitBlock(fn_.blocks[i]);
        }

        if (use_shared_br_block_) {
            fb_.End();  // Close shared BR dispatch slot
            base_dispatch_depth_ = 0;
            extra_depth_ = 0;
            in_shared_br_dispatch_ = true;
            EmitInlineBrDispatch();
            in_shared_br_dispatch_ = false;
        }

        fb_.End();  // Close loop $dispatch
        EmitReturnHotRegs();
        return fb_.Finish();
    }

private:
    void EmitPushCallArgs() {
        fb_.LocalGet(kParamCtx);
        fb_.LocalGet(kParamX0);
        fb_.LocalGet(kParamX1);
        fb_.LocalGet(kParamX2);
        fb_.LocalGet(kParamX3);
        fb_.LocalGet(kParamSp);
    }

    void EmitPopCallResults() {
        fb_.LocalSet(kParamSp);
        fb_.LocalSet(kParamX3);
        fb_.LocalSet(kParamX2);
        fb_.LocalSet(kParamX1);
        fb_.LocalSet(kParamX0);
    }

    void EmitReturnHotRegs() {
        fb_.LocalGet(kParamX0);
        fb_.LocalGet(kParamX1);
        fb_.LocalGet(kParamX2);
        fb_.LocalGet(kParamX3);
        fb_.LocalGet(kParamSp);
        fb_.Return();
    }

    void EmitSpillHotRegs() {
        for (u32 r = 0; r < 4; ++r) {
            fb_.LocalGet(kParamCtx);
            fb_.LocalGet(kParamX0 + r);
            fb_.I64Store(3, abi::kOffX + r * 8, kMemRam);
        }
        fb_.LocalGet(kParamCtx);
        fb_.LocalGet(kParamSp);
        fb_.I64Store(3, abi::kOffSp, kMemRam);
    }

    void EmitReloadHotRegs() {
        for (u32 r = 0; r < 4; ++r) {
            fb_.LocalGet(kParamCtx);
            fb_.I64Load(3, abi::kOffX + r * 8, kMemRam);
            fb_.LocalSet(kParamX0 + r);
        }
        fb_.LocalGet(kParamCtx);
        fb_.I64Load(3, abi::kOffSp, kMemRam);
        fb_.LocalSet(kParamSp);
    }
    const LiftedModule& mod_;
    const LiftedFunction& fn_;
    const EmitOptions& opts_;
    const ModuleHelpers& helpers_;
    EmitStats* stats_;
    const SplitChunkContext* chunk_ctx_ = nullptr;
    u32 my_chunk_idx_ = 0;
    bool inline_pt_fastpath_ = false;
    FuncBuilder fb_;

    u32 loc_blk_idx_ = 0;
    u32 loc_check_bit_ = 0;
    u32 loc_tmp32_a_ = 0, loc_tmp32_b_ = 0, loc_tmp32_c_ = 0;
    u32 loc_tmp64_a_ = 0, loc_tmp64_b_ = 0, loc_tmp64_c_ = 0, loc_tmp64_d_ = 0;
    u32 loc_tmpf32_a_ = 0, loc_tmpf32_b_ = 0;
    u32 loc_tmpf64_a_ = 0, loc_tmpf64_b_ = 0;
    u32 loc_tmpv128_a_ = 0, loc_tmpv128_b_ = 0, loc_tmpv128_c_ = 0;

    // Reusable per-block SSA local pools
    std::vector<u32> pool_i32_, pool_i64_, pool_v128_;
    u32 used_i32_ = 0, used_i64_ = 0, used_v128_ = 0;
    std::unordered_map<const IRInst*, u32> inst_local_;
    std::unordered_map<const IRInst*, std::vector<IRValue>> vector_tables_;

    std::vector<std::pair<VAddr, u32>> sorted_blocks_;
    bool use_shared_br_block_ = false;
    bool in_shared_br_dispatch_ = false;
    VAddr current_block_pc_ = 0;
    u32 shared_br_slot_ = 0;
    u32 base_dispatch_depth_ = 0;
    u32 extra_depth_ = 0;

    u32 CurDispatchDepth() const { return base_dispatch_depth_ + extra_depth_; }

    // Structured control flow helpers that keep extra_depth_ exact
    void PushIf(BlockType bt = BlockType::Empty) { fb_.If(bt); ++extra_depth_; }
    void PushElse() { fb_.Else(); }
    void PushBlock(BlockType bt = BlockType::Empty) { fb_.Block(bt); ++extra_depth_; }
    void PopEnd() { fb_.End(); --extra_depth_; }

    // Lightweight cooperative yield check on backward branches (PageTable mode only).
    // Counts [ctx + kOffYieldFuel] down and calls Interpose(ctx, kCooperativeYieldHookId) when it runs
    // out, so pure-Wasm infinite loops yield to the browser and unwind immediately when
    // halt_reason != 0. The hook may refill the counter with less than kMaxYieldFuel.
    void EmitCooperativeYieldCheck() {
        if (opts_.memory_mode != abi::MemoryMode::PageTable) {
            return;
        }
        fb_.LocalGet(kParamCtx);
        fb_.LocalGet(kParamCtx);
        fb_.I32Load(2, abi::kOffYieldFuel, kMemRam);
        fb_.I32Const(1);
        fb_.I32Sub();
        fb_.LocalTee(loc_tmp32_a_);
        fb_.I32Store(2, abi::kOffYieldFuel, kMemRam);
        fb_.LocalGet(loc_tmp32_a_);
        fb_.I32Const(0);
        fb_.I32LeS();
        PushIf();
            fb_.LocalGet(kParamCtx);
            fb_.I32ConstU(kMaxYieldFuel);
            fb_.I32Store(2, abi::kOffYieldFuel, kMemRam);
            EmitSpillHotRegs();  // svcGetThreadContext3 reads the registers of a thread paused here
            fb_.LocalGet(kParamCtx);
            fb_.I32ConstU(interpose::kCooperativeYieldHookId);
            fb_.Call(HostFn(HostImport::Interpose));
            fb_.LocalGet(kParamCtx);
            fb_.AtomicMem(AtomicOp::I32AtomicLoad, 2, abi::kOffHaltReason, kMemRam);
            PushIf();
                EmitReturnHotRegs();
            PopEnd();
        PopEnd();
    }

    void JumpToBlock(u32 global_blk_idx) {
        if (!in_shared_br_dispatch_ && fn_.blocks[global_blk_idx].pc <= current_block_pc_) {
            EmitCooperativeYieldCheck();
        }
        if (chunk_ctx_) {
            const auto& loc = chunk_ctx_->block_loc[global_blk_idx];
            if (loc.chunk_idx == my_chunk_idx_) {
                fb_.I32ConstU(loc.local_idx);
                fb_.LocalSet(loc_blk_idx_);
                fb_.Br(CurDispatchDepth());
            } else {
                EmitPushCallArgs();
                fb_.I32ConstU(loc.local_idx);
                fb_.ReturnCall(chunk_ctx_->chunk_wasm_idx[loc.chunk_idx]);
            }
        } else {
            fb_.I32ConstU(global_blk_idx);
            fb_.LocalSet(loc_blk_idx_);
            fb_.Br(CurDispatchDepth());
        }
    }

    void EmitInlineBrDispatch() {
        fb_.LocalGet(kParamCtx);
        fb_.I64Load(3, abi::kOffPc, kMemRam);
        fb_.LocalSet(loc_tmp64_a_);

        if (in_shared_br_dispatch_) {
            EmitCooperativeYieldCheck();
        }

        if (sorted_blocks_.size() > 1) {
            fb_.LocalGet(loc_tmp64_a_);
            fb_.I64ConstU(sorted_blocks_.front().first);
            fb_.I64GeU();
            fb_.LocalGet(loc_tmp64_a_);
            fb_.I64ConstU(sorted_blocks_.back().first);
            fb_.I64LeU();
            fb_.I32And();
            PushIf();
                EmitBrIntraDispatch(0, sorted_blocks_.size());
            PopEnd();
        }

        EmitPushCallArgs();
        fb_.LocalGet(loc_tmp64_a_);
        fb_.Call(HostFn(HostImport::ResolvePc));
        fb_.ReturnCallIndirect(helpers_.ty_guest_func, 0);
    }

    u32 AllocPoolLocal(ValType ty) {
        auto alloc = [&](std::vector<u32>& pool, u32& used) -> u32 {
            if (used < pool.size()) {
                return pool[used++];
            }
            const u32 idx = fb_.AddLocal(ty);
            pool.push_back(idx);
            ++used;
            return idx;
        };
        switch (ty) {
        case ValType::I32:  return alloc(pool_i32_, used_i32_);
        case ValType::I64:  return alloc(pool_i64_, used_i64_);
        case ValType::V128: return alloc(pool_v128_, used_v128_);
        default:            return fb_.AddLocal(ty);
        }
    }

    static ValType IrTypeToWasm(IRType t) {
        switch (t) {
        case IRType::U1:
        case IRType::U8:
        case IRType::U16:
        case IRType::U32:
        case IRType::NZCVFlags:
            return ValType::I32;
        case IRType::U64:
            return ValType::I64;
        case IRType::U128:
            return ValType::V128;
        default:
            return ValType::I32;
        }
    }

    u32 GetOrAllocLocal(const IRInst* inst) {
        auto it = inst_local_.find(inst);
        if (it != inst_local_.end()) return it->second;
        const u32 loc = AllocPoolLocal(IrTypeToWasm(inst->GetType()));
        inst_local_[inst] = loc;
        return loc;
    }

    void EmitValI32(const IRValue& v) {
        if (v.IsImmediate()) {
            switch (v.GetType()) {
            case IRType::U1:  fb_.I32Const(v.GetU1() ? 1 : 0); break;
            case IRType::U8:  fb_.I32ConstU(v.GetU8()); break;
            case IRType::U16: fb_.I32ConstU(v.GetU16()); break;
            case IRType::U32: fb_.I32ConstU(v.GetU32()); break;
            case IRType::U64: fb_.I32ConstU(static_cast<u32>(v.GetU64())); break;
            case IRType::NZCVFlags: fb_.I32Const(0); break;
            default: fb_.I32Const(0); break;
            }
            return;
        }
        const IRInst* inst = v.GetInstRecursive();
        fb_.LocalGet(GetOrAllocLocal(inst));
        if (inst->GetType() == IRType::U64) {
            fb_.I32WrapI64();
        }
    }

    void EmitValI64(const IRValue& v) {
        if (v.IsImmediate()) {
            fb_.I64ConstU(v.GetImmediateAsU64());
            return;
        }
        const IRInst* inst = v.GetInstRecursive();
        fb_.LocalGet(GetOrAllocLocal(inst));
        if (inst->GetType() != IRType::U64) {
            fb_.I64ExtendI32U();
        }
    }

    void EmitValV128(const IRValue& v) {
        if (v.IsImmediate()) {
            fb_.V128ConstZero();
            return;
        }
        const IRInst* inst = v.GetInstRecursive();
        fb_.LocalGet(GetOrAllocLocal(inst));
    }

    // Emit NZCV condition test from ctx->nzcv; pushes i32 (0 or 1)
    void EmitCondCheck(IRCond cond) {
        if (cond == IRCond::AL || cond == IRCond::NV) {
            fb_.I32Const(1);
            return;
        }
        fb_.LocalGet(kParamCtx);
        fb_.I32Load(2, abi::kOffNzcv, kMemRam);
        fb_.LocalSet(loc_tmp32_a_);

        switch (cond) {
        case IRCond::EQ:  // Z == 1
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x40000000u); fb_.I32And(); fb_.I32Const(0); fb_.I32Ne();
            break;
        case IRCond::NE:  // Z == 0
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x40000000u); fb_.I32And(); fb_.I32Eqz();
            break;
        case IRCond::CS:  // C == 1
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x20000000u); fb_.I32And(); fb_.I32Const(0); fb_.I32Ne();
            break;
        case IRCond::CC:  // C == 0
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x20000000u); fb_.I32And(); fb_.I32Eqz();
            break;
        case IRCond::MI:  // N == 1
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(0); fb_.I32LtS();
            break;
        case IRCond::PL:  // N == 0
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(0); fb_.I32GeS();
            break;
        case IRCond::VS:  // V == 1
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x10000000u); fb_.I32And(); fb_.I32Const(0); fb_.I32Ne();
            break;
        case IRCond::VC:  // V == 0
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x10000000u); fb_.I32And(); fb_.I32Eqz();
            break;
        case IRCond::HI:  // C == 1 && Z == 0
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x60000000u); fb_.I32And();
            fb_.I32ConstU(0x20000000u); fb_.I32Eq();
            break;
        case IRCond::LS:  // C == 0 || Z == 1
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x60000000u); fb_.I32And();
            fb_.I32ConstU(0x20000000u); fb_.I32Ne();
            break;
        case IRCond::GE:  // N == V  <=>  (nzcv ^ (nzcv << 3)) >=s 0
            fb_.LocalGet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(3); fb_.I32Shl();
            fb_.I32Xor(); fb_.I32Const(0); fb_.I32GeS();
            break;
        case IRCond::LT:  // N != V  <=>  (nzcv ^ (nzcv << 3)) <s 0
            fb_.LocalGet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(3); fb_.I32Shl();
            fb_.I32Xor(); fb_.I32Const(0); fb_.I32LtS();
            break;
        case IRCond::GT:  // Z == 0 && N == V
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x40000000u); fb_.I32And(); fb_.I32Eqz();
            fb_.LocalGet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(3); fb_.I32Shl();
            fb_.I32Xor(); fb_.I32Const(0); fb_.I32GeS();
            fb_.I32And();
            break;
        case IRCond::LE:  // Z == 1 || N != V
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x40000000u); fb_.I32And(); fb_.I32Const(0); fb_.I32Ne();
            fb_.LocalGet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(3); fb_.I32Shl();
            fb_.I32Xor(); fb_.I32Const(0); fb_.I32LtS();
            fb_.I32Or();
            break;
        default:
            fb_.I32Const(1);
            break;
        }
    }

    // Store NZ flags (C=0, V=0) for 32-bit or 64-bit result into associated GetNZCVFromOp/GetNZFromOp pseudo-ops
    void EmitLogicalFlags32(IRInst& inst, u32 res_loc) {
        IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
        IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
        if (!nzcv_inst && !nz_inst) return;

        // flags = (res & 0x80000000) | ((res == 0) << 30)
        fb_.LocalGet(res_loc); fb_.I32ConstU(0x80000000u); fb_.I32And();
        fb_.LocalGet(res_loc); fb_.I32Eqz(); fb_.I32Const(30); fb_.I32Shl();
        fb_.I32Or();
        if (nzcv_inst && nz_inst) {
            fb_.LocalTee(GetOrAllocLocal(nzcv_inst));
            fb_.LocalSet(GetOrAllocLocal(nz_inst));
        } else if (nzcv_inst) {
            fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
        } else {
            fb_.LocalSet(GetOrAllocLocal(nz_inst));
        }
    }

    void EmitLogicalFlags64(IRInst& inst, u32 res_loc) {
        IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
        IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
        if (!nzcv_inst && !nz_inst) return;

        // N = (res >> 32) & 0x80000000; Z = (res == 0) << 30
        fb_.LocalGet(res_loc); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
        fb_.I32ConstU(0x80000000u); fb_.I32And();
        fb_.LocalGet(res_loc); fb_.I64Eqz(); fb_.I32Const(30); fb_.I32Shl();
        fb_.I32Or();
        if (nzcv_inst && nz_inst) {
            fb_.LocalTee(GetOrAllocLocal(nzcv_inst));
            fb_.LocalSet(GetOrAllocLocal(nz_inst));
        } else if (nzcv_inst) {
            fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
        } else {
            fb_.LocalSet(GetOrAllocLocal(nz_inst));
        }
    }

    static bool IsOrderedAccType(Dynarmic::IR::AccType acc) {
        switch (acc) {
        case Dynarmic::IR::AccType::ATOMIC:
        case Dynarmic::IR::AccType::ORDERED:
        case Dynarmic::IR::AccType::ORDEREDRW:
        case Dynarmic::IR::AccType::LIMITEDORDERED:
            return true;
        default:
            return false;
        }
    }

    // Memory access lowering (Direct & PageTable modes)
    void EmitMemRead(const IRValue& va_val, u32 bytesize, u32 dst_loc, bool ordered = false) {
        if (opts_.memory_mode == abi::MemoryMode::Direct) {
            EmitValI64(va_val);
            switch (bytesize) {
            case 1:  fb_.I32Load8U(0, 0, kMemRam); fb_.LocalSet(dst_loc); break;
            case 2:  fb_.I32Load16U(0, 0, kMemRam); fb_.LocalSet(dst_loc); break;
            case 4:  fb_.I32Load(0, 0, kMemRam); fb_.LocalSet(dst_loc); break;
            case 8:  fb_.I64Load(0, 0, kMemRam); fb_.LocalSet(dst_loc); break;
            case 16: fb_.SimdMem(SimdOp::V128Load, 0, 0, kMemRam); fb_.LocalSet(dst_loc); break;
            default: fb_.Drop(); break;
            }
            if (ordered) fb_.AtomicFence();
            return;
        }

        if (inline_pt_fastpath_ && (bytesize == 1 || bytesize == 2 || bytesize == 4 || bytesize == 8 || bytesize == 16)) {
            // Single-mask check: (va < kVaSize) AND naturally aligned (cannot cross 4 KiB page).
            // Unaligned, unmapped, or out-of-range accesses fall back to the pure-WASM helper.
            static_assert((abi::kVaSize & (abi::kVaSize - 1)) == 0, "kVaSize must be power of two");
            const u64 align_bounds_mask = (~(abi::kVaSize - 1ULL)) | static_cast<u64>(bytesize - 1u);
            const BlockType bt = (bytesize == 16) ? BlockType::V128
                                 : (bytesize == 8) ? BlockType::I64
                                                   : BlockType::I32;
            const u32 helper_fn = (bytesize == 1) ? helpers_.fn_pt_ld8
                                : (bytesize == 2) ? helpers_.fn_pt_ld16
                                : (bytesize == 4) ? helpers_.fn_pt_ld32
                                : (bytesize == 8) ? helpers_.fn_pt_ld64
                                                  : helpers_.fn_pt_ld128;

            EmitValI64(va_val);
            fb_.LocalSet(loc_tmp64_a_);

            fb_.Block(bt);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.I64ConstU(align_bounds_mask);
                fb_.I64And();
                fb_.I64Eqz();
                fb_.If(BlockType::Empty);
                    fb_.LocalGet(loc_tmp64_a_);
                    fb_.I64Const(abi::kPageShift);
                    fb_.I64ShrU();
                    fb_.I64Const(3);
                    fb_.I64Shl();
                    fb_.I64Load(3, 0, kMemPt);
                    fb_.LocalTee(loc_tmp64_b_);
                    fb_.I32WrapI64();
                    fb_.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteRead));
                    fb_.I32And();
                    fb_.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteRead));
                    fb_.I32Eq();
                    fb_.If(BlockType::Empty);
                        fb_.LocalGet(loc_tmp64_b_);
                        fb_.I64ConstU(abi::kPteAddrMask);
                        fb_.I64And();
                        fb_.LocalGet(loc_tmp64_a_);
                        fb_.I64ConstU(abi::kPageMask);
                        fb_.I64And();
                        fb_.I64Or();
                        if (ordered && bytesize <= 8) {
                            switch (bytesize) {
                            case 1: fb_.AtomicMem(AtomicOp::I32AtomicLoad8U, 0, 0, kMemRam); break;
                            case 2: fb_.AtomicMem(AtomicOp::I32AtomicLoad16U, 1, 0, kMemRam); break;
                            case 4: fb_.AtomicMem(AtomicOp::I32AtomicLoad, 2, 0, kMemRam); break;
                            case 8: fb_.AtomicMem(AtomicOp::I64AtomicLoad, 3, 0, kMemRam); break;
                            }
                        } else {
                            switch (bytesize) {
                            case 1:  fb_.I32Load8U(0, 0, kMemRam); break;
                            case 2:  fb_.I32Load16U(1, 0, kMemRam); break;
                            case 4:  fb_.I32Load(2, 0, kMemRam); break;
                            case 8:  fb_.I64Load(3, 0, kMemRam); break;
                            case 16:
                                fb_.SimdMem(SimdOp::V128Load, 4, 0, kMemRam);
                                if (ordered) fb_.AtomicFence();
                                break;
                            }
                        }
                        fb_.Br(2);
                    fb_.End();
                fb_.End();
                fb_.LocalGet(kParamCtx);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.Call(helper_fn);
                if (ordered) fb_.AtomicFence();
            fb_.End();
            fb_.LocalSet(dst_loc);
            return;
        }

        // PageTable mode fallback: compact call to pure-WASM64 PageTable helper
        fb_.LocalGet(kParamCtx);
        EmitValI64(va_val);
        switch (bytesize) {
        case 1:  fb_.Call(helpers_.fn_pt_ld8); break;
        case 2:  fb_.Call(helpers_.fn_pt_ld16); break;
        case 4:  fb_.Call(helpers_.fn_pt_ld32); break;
        case 8:  fb_.Call(helpers_.fn_pt_ld64); break;
        case 16: fb_.Call(helpers_.fn_pt_ld128); break;
        default: fb_.Drop(); fb_.Drop(); return;
        }
        if (ordered) fb_.AtomicFence();
        fb_.LocalSet(dst_loc);
    }

    void EmitMemWrite(const IRValue& va_val, const IRValue& data_val, u32 bytesize, bool ordered = false) {
        if (opts_.memory_mode == abi::MemoryMode::Direct) {
            if (ordered) fb_.AtomicFence();
            EmitValI64(va_val);
            switch (bytesize) {
            case 1:  EmitValI32(data_val); fb_.I32Store8(0, 0, kMemRam); break;
            case 2:  EmitValI32(data_val); fb_.I32Store16(0, 0, kMemRam); break;
            case 4:  EmitValI32(data_val); fb_.I32Store(0, 0, kMemRam); break;
            case 8:  EmitValI64(data_val); fb_.I64Store(0, 0, kMemRam); break;
            case 16: EmitValV128(data_val); fb_.SimdMem(SimdOp::V128Store, 0, 0, kMemRam); break;
            }
            if (ordered) fb_.AtomicFence();
            return;
        }

        if (inline_pt_fastpath_ && (bytesize == 1 || bytesize == 2 || bytesize == 4 || bytesize == 8 || bytesize == 16)) {
            const u64 align_bounds_mask = (~(abi::kVaSize - 1ULL)) | static_cast<u64>(bytesize - 1u);
            const u32 helper_fn = (bytesize == 1) ? helpers_.fn_pt_st8
                                : (bytesize == 2) ? helpers_.fn_pt_st16
                                : (bytesize == 4) ? helpers_.fn_pt_st32
                                : (bytesize == 8) ? helpers_.fn_pt_st64
                                                  : helpers_.fn_pt_st128;

            EmitValI64(va_val);
            fb_.LocalSet(loc_tmp64_a_);
            if (bytesize == 16) {
                EmitValV128(data_val);
                fb_.LocalSet(loc_tmpv128_a_);
            } else if (bytesize == 8) {
                EmitValI64(data_val);
                fb_.LocalSet(loc_tmp64_c_);
            } else {
                EmitValI32(data_val);
                fb_.LocalSet(loc_tmp32_a_);
            }

            fb_.Block(BlockType::Empty);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.I64ConstU(align_bounds_mask);
                fb_.I64And();
                fb_.I64Eqz();
                fb_.If(BlockType::Empty);
                    fb_.LocalGet(loc_tmp64_a_);
                    fb_.I64Const(abi::kPageShift);
                    fb_.I64ShrU();
                    fb_.I64Const(3);
                    fb_.I64Shl();
                    fb_.I64Load(3, 0, kMemPt);
                    fb_.LocalTee(loc_tmp64_b_);
                    fb_.I32WrapI64();
                    fb_.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteWrite));
                    fb_.I32And();
                    fb_.I32ConstU(static_cast<u32>(abi::kPteValid | abi::kPteWrite));
                    fb_.I32Eq();
                    fb_.If(BlockType::Empty);
                        if (ordered && bytesize == 16) fb_.AtomicFence();
                        fb_.LocalGet(loc_tmp64_b_);
                        fb_.I64ConstU(abi::kPteAddrMask);
                        fb_.I64And();
                        fb_.LocalGet(loc_tmp64_a_);
                        fb_.I64ConstU(abi::kPageMask);
                        fb_.I64And();
                        fb_.I64Or();
                        if (bytesize == 16) {
                            fb_.LocalGet(loc_tmpv128_a_);
                            fb_.SimdMem(SimdOp::V128Store, 4, 0, kMemRam);
                            if (ordered) fb_.AtomicFence();
                        } else if (bytesize == 8) {
                            fb_.LocalGet(loc_tmp64_c_);
                            if (ordered) fb_.AtomicMem(AtomicOp::I64AtomicStore, 3, 0, kMemRam);
                            else         fb_.I64Store(3, 0, kMemRam);
                        } else if (bytesize == 4) {
                            fb_.LocalGet(loc_tmp32_a_);
                            if (ordered) fb_.AtomicMem(AtomicOp::I32AtomicStore, 2, 0, kMemRam);
                            else         fb_.I32Store(2, 0, kMemRam);
                        } else if (bytesize == 2) {
                            fb_.LocalGet(loc_tmp32_a_);
                            if (ordered) fb_.AtomicMem(AtomicOp::I32AtomicStore16, 1, 0, kMemRam);
                            else         fb_.I32Store16(1, 0, kMemRam);
                        } else {
                            fb_.LocalGet(loc_tmp32_a_);
                            if (ordered) fb_.AtomicMem(AtomicOp::I32AtomicStore8, 0, 0, kMemRam);
                            else         fb_.I32Store8(0, 0, kMemRam);
                        }
                        fb_.Br(2);
                    fb_.End();
                fb_.End();
                if (ordered) fb_.AtomicFence();
                fb_.LocalGet(kParamCtx);
                fb_.LocalGet(loc_tmp64_a_);
                if (bytesize == 16) {
                    fb_.LocalGet(loc_tmpv128_a_);
                } else if (bytesize == 8) {
                    fb_.LocalGet(loc_tmp64_c_);
                } else {
                    fb_.LocalGet(loc_tmp32_a_);
                }
                fb_.Call(helper_fn);
                if (ordered) fb_.AtomicFence();
            fb_.End();
            return;
        }

        if (ordered) fb_.AtomicFence();
        fb_.LocalGet(kParamCtx);
        EmitValI64(va_val);
        switch (bytesize) {
        case 1:  EmitValI32(data_val); fb_.Call(helpers_.fn_pt_st8); break;
        case 2:  EmitValI32(data_val); fb_.Call(helpers_.fn_pt_st16); break;
        case 4:  EmitValI32(data_val); fb_.Call(helpers_.fn_pt_st32); break;
        case 8:  EmitValI64(data_val); fb_.Call(helpers_.fn_pt_st64); break;
        case 16: EmitValV128(data_val); fb_.Call(helpers_.fn_pt_st128); break;
        default: fb_.Drop(); fb_.Drop(); break;
        }
        if (ordered) fb_.AtomicFence();
    }

    void EmitFpHelperCall(FpHelperOp op, u64 fixed_c_or_flag,
                          IRValue a, IRValue b, IRValue c,
                          u32 dst_loc, bool ret_64) {
        if (stats_) stats_->fp_helper_calls++;
        fb_.LocalGet(kParamCtx);
        fb_.I32ConstU(static_cast<u32>(op));
        if (!a.IsEmpty()) EmitValI64(a); else fb_.I64Const(0);
        if (!b.IsEmpty()) EmitValI64(b); else fb_.I64Const(0);
        if (!c.IsEmpty()) EmitValI64(c); else fb_.I64ConstU(fixed_c_or_flag);
        fb_.Call(HostFn(HostImport::FpHelper));
        if (!ret_64) fb_.I32WrapI64();
        fb_.LocalSet(dst_loc);
    }

    struct VecHelperCall {
        VecHelperOp op;
        u32 element_bytes = 0;
    };

    static std::optional<VecHelperCall> VecHelperCallFor(IROp op) {
        switch (op) {
        case IROp::AESEncryptSingleRound: return VecHelperCall{VecHelperOp::AesEncryptRound};
        case IROp::AESDecryptSingleRound: return VecHelperCall{VecHelperOp::AesDecryptRound};
        case IROp::AESMixColumns: return VecHelperCall{VecHelperOp::AesMixColumns};
        case IROp::AESInverseMixColumns: return VecHelperCall{VecHelperOp::AesInvMixColumns};
        case IROp::VectorPolynomialMultiply8: return VecHelperCall{VecHelperOp::PolynomialMultiply, 1};
        case IROp::VectorPolynomialMultiplyLong8: return VecHelperCall{VecHelperOp::PolynomialMultiplyLong, 1};
        case IROp::VectorPolynomialMultiplyLong64: return VecHelperCall{VecHelperOp::PolynomialMultiplyLong, 8};
        case IROp::VectorRoundingShiftLeftS8: return VecHelperCall{VecHelperOp::RoundingShiftLeftSigned, 1};
        case IROp::VectorRoundingShiftLeftS16: return VecHelperCall{VecHelperOp::RoundingShiftLeftSigned, 2};
        case IROp::VectorRoundingShiftLeftS32: return VecHelperCall{VecHelperOp::RoundingShiftLeftSigned, 4};
        case IROp::VectorRoundingShiftLeftS64: return VecHelperCall{VecHelperOp::RoundingShiftLeftSigned, 8};
        case IROp::VectorRoundingShiftLeftU8: return VecHelperCall{VecHelperOp::RoundingShiftLeftUnsigned, 1};
        case IROp::VectorRoundingShiftLeftU16: return VecHelperCall{VecHelperOp::RoundingShiftLeftUnsigned, 2};
        case IROp::VectorRoundingShiftLeftU32: return VecHelperCall{VecHelperOp::RoundingShiftLeftUnsigned, 4};
        case IROp::VectorRoundingShiftLeftU64: return VecHelperCall{VecHelperOp::RoundingShiftLeftUnsigned, 8};
        case IROp::VectorSignedSaturatedAccumulateUnsigned8: return VecHelperCall{VecHelperOp::AccumulateUnsigned, 1};
        case IROp::VectorSignedSaturatedAccumulateUnsigned16: return VecHelperCall{VecHelperOp::AccumulateUnsigned, 2};
        case IROp::VectorSignedSaturatedAccumulateUnsigned32: return VecHelperCall{VecHelperOp::AccumulateUnsigned, 4};
        case IROp::VectorSignedSaturatedAccumulateUnsigned64: return VecHelperCall{VecHelperOp::AccumulateUnsigned, 8};
        case IROp::VectorUnsignedSaturatedAccumulateSigned8: return VecHelperCall{VecHelperOp::AccumulateSigned, 1};
        case IROp::VectorUnsignedSaturatedAccumulateSigned16: return VecHelperCall{VecHelperOp::AccumulateSigned, 2};
        case IROp::VectorUnsignedSaturatedAccumulateSigned32: return VecHelperCall{VecHelperOp::AccumulateSigned, 4};
        case IROp::VectorUnsignedSaturatedAccumulateSigned64: return VecHelperCall{VecHelperOp::AccumulateSigned, 8};
        case IROp::VectorSignedSaturatedDoublingMultiplyLong16: return VecHelperCall{VecHelperOp::DoublingMultiplyLong, 2};
        case IROp::VectorSignedSaturatedDoublingMultiplyLong32: return VecHelperCall{VecHelperOp::DoublingMultiplyLong, 4};
        case IROp::VectorSignedSaturatedAbs64: return VecHelperCall{VecHelperOp::SaturatedAbs64, 8};
        case IROp::VectorSignedSaturatedNeg64: return VecHelperCall{VecHelperOp::SaturatedNeg64, 8};
        case IROp::VectorUnsignedRecipEstimate: return VecHelperCall{VecHelperOp::RecipEstimate, 4};
        case IROp::VectorUnsignedRecipSqrtEstimate: return VecHelperCall{VecHelperOp::RecipSqrtEstimate, 4};
        case IROp::FPVectorMulX32: return VecHelperCall{VecHelperOp::FpMultiplyExtended, 4};
        case IROp::FPVectorMulX64: return VecHelperCall{VecHelperOp::FpMultiplyExtended, 8};
        default: return std::nullopt;
        }
    }

    // Call HostImport::VecHelper with the operands in the scratch slots of the CPU context
    void EmitVecHelperCall(IRInst& inst) {
        const auto call = VecHelperCallFor(inst.GetOpcode());
        if (stats_) {
            stats_->vec_helper_calls++;
            if (!call) stats_->unimplemented_opcodes[Dynarmic::IR::GetNameOf(inst.GetOpcode())]++;
        }
        u32 slot_reg = kScratchVecRn;
        for (size_t i = 0; i < inst.NumArgs() && slot_reg <= kScratchVecRm; ++i) {
            const IRValue arg = inst.GetArg(i);
            if (arg.GetType() != IRType::U128) continue;
            fb_.LocalGet(kParamCtx);
            EmitValV128(arg);
            fb_.SimdMem(SimdOp::V128Store, 4, abi::kOffV + slot_reg * 16, kMemRam);
            ++slot_reg;
        }
        const auto [helper_op, element_bytes] = call.value_or(VecHelperCall{});
        fb_.LocalGet(kParamCtx);
        fb_.I32ConstU(static_cast<u32>(helper_op));
        fb_.I32ConstU(kScratchVecRd);
        fb_.I32ConstU(kScratchVecRn);
        fb_.I32ConstU(kScratchVecRm);
        fb_.I32ConstU(element_bytes);
        fb_.Call(HostFn(HostImport::VecHelper));

        if (inst.GetType() == IRType::U128) {
            fb_.LocalGet(kParamCtx);
            fb_.SimdMem(SimdOp::V128Load, 4, abi::kOffV + kScratchVecRd * 16, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
        } else if (inst.GetType() != IRType::Void) {
            fb_.LocalGet(kParamCtx);
            if (inst.GetType() == IRType::U64) {
                fb_.I64Load(3, abi::kOffV + kScratchVecRd * 16, kMemRam);
            } else {
                fb_.I32Load(2, abi::kOffV + kScratchVecRd * 16, kMemRam);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
        }
    }

    // Scalar float rounding helper (pushes rounded f32 or f64 onto stack)
    void EmitScalarFloatRound(bool is_f64, u8 rmode, u32 val_loc) {
        using RM = Dynarmic::FP::RoundingMode;
        const auto mode = static_cast<RM>(rmode);
        if (is_f64) {
            fb_.LocalGet(val_loc);
            switch (mode) {
            case RM::ToNearest_TieEven:   fb_.F64Nearest(); break;
            case RM::TowardsPlusInfinity: fb_.F64Ceil(); break;
            case RM::TowardsMinusInfinity: fb_.F64Floor(); break;
            case RM::TowardsZero:         fb_.F64Trunc(); break;
            case RM::ToNearest_TieAwayFromZero:
                // trunc(x) + ((abs(x - trunc(x)) >= 0.5) ? copysign(1.0, x) : 0.0)
                fb_.F64Trunc();
                fb_.LocalTee(loc_tmpf64_b_);
                fb_.LocalGet(loc_tmpf64_b_);
                fb_.F64Const(1.0); fb_.LocalGet(val_loc); fb_.F64Copysign();
                fb_.F64Add();
                fb_.LocalGet(loc_tmpf64_b_);
                fb_.LocalGet(val_loc); fb_.LocalGet(loc_tmpf64_b_); fb_.F64Sub(); fb_.F64Abs();
                fb_.F64Const(0.5); fb_.F64Ge();
                fb_.Select();
                fb_.LocalSet(loc_tmpf64_b_);
                fb_.Drop();
                fb_.LocalGet(loc_tmpf64_b_);
                break;
            default:
                fb_.F64Nearest();
                break;
            }
        } else {
            fb_.LocalGet(val_loc);
            switch (mode) {
            case RM::ToNearest_TieEven:   fb_.F32Nearest(); break;
            case RM::TowardsPlusInfinity: fb_.F32Ceil(); break;
            case RM::TowardsMinusInfinity: fb_.F32Floor(); break;
            case RM::TowardsZero:         fb_.F32Trunc(); break;
            case RM::ToNearest_TieAwayFromZero:
                fb_.F32Trunc();
                fb_.LocalTee(loc_tmpf32_b_);
                fb_.LocalGet(loc_tmpf32_b_);
                fb_.F32Const(1.0f); fb_.LocalGet(val_loc); fb_.F32Copysign();
                fb_.F32Add();
                fb_.LocalGet(loc_tmpf32_b_);
                fb_.LocalGet(val_loc); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Sub(); fb_.F32Abs();
                fb_.F32Const(0.5f); fb_.F32Ge();
                fb_.Select();
                fb_.LocalSet(loc_tmpf32_b_);
                fb_.Drop();
                fb_.LocalGet(loc_tmpf32_b_);
                break;
            default:
                fb_.F32Nearest();
                break;
            }
        }
    }

    // Vector permute shuffle generators
    static std::array<u8, 16> MakeInterleaveShuffle(u32 elem_bytes, bool upper) {
        std::array<u8, 16> s{};
        const u32 half_elems = 8 / elem_bytes;
        const u32 base_elem = upper ? half_elems : 0;
        u32 out = 0;
        for (u32 e = 0; e < half_elems; ++e) {
            const u32 src_e = base_elem + e;
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(src_e * elem_bytes + b);
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(16 + src_e * elem_bytes + b);
        }
        return s;
    }

    static std::array<u8, 16> MakeDeinterleaveShuffle(u32 elem_bytes, bool odd, bool lower64) {
        std::array<u8, 16> s{};
        const u32 elems_per_vec = (lower64 ? 8 : 16) / elem_bytes;
        const u32 picked = elems_per_vec / 2;
        u32 out = 0;
        for (u32 i = 0; i < picked; ++i) {
            const u32 e = i * 2 + (odd ? 1 : 0);
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(e * elem_bytes + b);
        }
        for (u32 i = 0; i < picked; ++i) {
            const u32 e = i * 2 + (odd ? 1 : 0);
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(16 + e * elem_bytes + b);
        }
        while (out < 16) s[out++] = 0;
        return s;
    }

    // Combine neighbouring elements of the two operands, taken as one long vector
    void EmitPaired(IRInst& inst, u32 element_bytes, SimdOp combine, bool lower) {
        EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
        EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
        fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
        fb_.I8x16Shuffle(MakeDeinterleaveShuffle(element_bytes, false, lower));
        fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
        fb_.I8x16Shuffle(MakeDeinterleaveShuffle(element_bytes, true, lower));
        fb_.Simd(combine);
        if (lower) { fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); }
        fb_.LocalSet(GetOrAllocLocal(&inst));
    }

    // (a - b) >> 1 without the carry out: (a >> 1) - (b >> 1) - (~a & b & 1)
    void EmitHalvingSub(IRInst& inst, i32 bits, SimdOp halve, SimdOp shl, SimdOp shr_u, SimdOp sub) {
        EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
        EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
        fb_.LocalGet(loc_tmpv128_a_); fb_.I32Const(1); fb_.Simd(halve);
        fb_.LocalGet(loc_tmpv128_b_); fb_.I32Const(1); fb_.Simd(halve);
        fb_.Simd(sub);
        fb_.LocalGet(loc_tmpv128_b_); fb_.LocalGet(loc_tmpv128_a_); fb_.Simd(SimdOp::V128AndNot);
        fb_.I32Const(bits - 1); fb_.Simd(shl);
        fb_.I32Const(bits - 1); fb_.Simd(shr_u);
        fb_.Simd(sub);
        fb_.LocalSet(GetOrAllocLocal(&inst));
    }

    static std::array<u8, 16> MakeTransposeShuffle(u32 elem_bytes, bool odd) {
        std::array<u8, 16> s{};
        const u32 pairs = 16 / (elem_bytes * 2);
        u32 out = 0;
        for (u32 p = 0; p < pairs; ++p) {
            const u32 e = p * 2 + (odd ? 1 : 0);
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(e * elem_bytes + b);
            for (u32 b = 0; b < elem_bytes; ++b) s[out++] = static_cast<u8>(16 + e * elem_bytes + b);
        }
        return s;
    }

    static std::array<u8, 16> MakeReverseGroupShuffle(u32 group_bytes, u32 elem_bytes) {
        std::array<u8, 16> s{};
        const u32 elems_per_group = group_bytes / elem_bytes;
        for (u32 g = 0; g < 16 / group_bytes; ++g) {
            for (u32 e = 0; e < elems_per_group; ++e) {
                const u32 rev_e = elems_per_group - 1 - e;
                for (u32 b = 0; b < elem_bytes; ++b) {
                    s[g * group_bytes + e * elem_bytes + b] =
                        static_cast<u8>(g * group_bytes + rev_e * elem_bytes + b);
                }
            }
        }
        return s;
    }

    void EmitBlock(const LiftedBlock& lb) {
        current_block_pc_ = lb.pc;
        used_i32_ = 0;
        used_i64_ = 0;
        used_v128_ = 0;
        inst_local_.clear();
        vector_tables_.clear();

        if (stats_) stats_->total_blocks++;

        for (IRInst& inst : *lb.ir_block) {
            if (stats_) stats_->total_ir_insts++;
            EmitInst(inst);
        }

        EmitBlockTerminal(lb);
    }

    void EmitInst(IRInst& inst) {
        const IROp op = inst.GetOpcode();

        // Skip dead non-side-effecting instructions
        if (!inst.HasUses() && !inst.MayHaveSideEffects() && !inst.HasAssociatedPseudoOperation() &&
            op != IROp::VectorTable) {
            return;
        }

        switch (op) {
        case IROp::Void:
        case IROp::Breakpoint:
        case IROp::PushRSB:
            // Pseudo-ops computed when emitting their parent instruction:
        case IROp::GetCarryFromOp:
        case IROp::GetOverflowFromOp:
        case IROp::GetGEFromOp:
        case IROp::GetNZCVFromOp:
        case IROp::GetNZFromOp:
        case IROp::GetUpperFromOp:
        case IROp::GetLowerFromOp:
            break;

        case IROp::Identity: {
            const IRValue arg = inst.GetArg(0);
            const u32 dst = GetOrAllocLocal(&inst);
            switch (IrTypeToWasm(inst.GetType())) {
            case ValType::I32:  EmitValI32(arg); fb_.LocalSet(dst); break;
            case ValType::I64:  EmitValI64(arg); fb_.LocalSet(dst); break;
            case ValType::V128: EmitValV128(arg); fb_.LocalSet(dst); break;
            default: break;
            }
            break;
        }

        // =====================================================================
        // A64 Context Getters / Setters
        // =====================================================================
        case IROp::A64SetCheckBit:
            EmitValI32(inst.GetArg(0));
            fb_.LocalSet(loc_check_bit_);
            break;

        case IROp::A64GetCFlag:
            fb_.LocalGet(kParamCtx);
            fb_.I32Load(2, abi::kOffNzcv, kMemRam);
            fb_.I32Const(29);
            fb_.I32ShrU();
            fb_.I32Const(1);
            fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64GetNZCVRaw:
            fb_.LocalGet(kParamCtx);
            fb_.I32Load(2, abi::kOffNzcv, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64SetNZCVRaw:
            fb_.LocalGet(kParamCtx);
            EmitValI32(inst.GetArg(0));
            fb_.I32ConstU(0xF0000000u);
            fb_.I32And();
            fb_.I32Store(2, abi::kOffNzcv, kMemRam);
            break;

        case IROp::A64SetNZCV:
            fb_.LocalGet(kParamCtx);
            EmitValI32(inst.GetArg(0));
            fb_.I32Store(2, abi::kOffNzcv, kMemRam);
            break;

        case IROp::A64GetW: {
            const u32 r = static_cast<u32>(Dynarmic::A64::RegNumber(inst.GetArg(0).GetA64RegRef()));
            if (r == 31) {
                fb_.I32Const(0);
            } else if (r < 4) {
                fb_.LocalGet(kParamX0 + r);
                fb_.I32WrapI64();
            } else {
                fb_.LocalGet(kParamCtx);
                fb_.I32Load(2, abi::kOffX + r * 8, kMemRam);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64GetX: {
            const u32 r = static_cast<u32>(Dynarmic::A64::RegNumber(inst.GetArg(0).GetA64RegRef()));
            if (r == 31) {
                fb_.I64Const(0);
            } else if (r < 4) {
                fb_.LocalGet(kParamX0 + r);
            } else {
                fb_.LocalGet(kParamCtx);
                fb_.I64Load(3, abi::kOffX + r * 8, kMemRam);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64SetW: {
            const u32 r = static_cast<u32>(Dynarmic::A64::RegNumber(inst.GetArg(0).GetA64RegRef()));
            if (r < 4) {
                EmitValI32(inst.GetArg(1));
                fb_.I64ExtendI32U();
                fb_.LocalSet(kParamX0 + r);
            } else if (r < 31) {
                // Writing W zero-extends to 64 bits in X[r]
                fb_.LocalGet(kParamCtx);
                EmitValI32(inst.GetArg(1));
                fb_.I64ExtendI32U();
                fb_.I64Store(3, abi::kOffX + r * 8, kMemRam);
            }
            break;
        }

        case IROp::A64SetX: {
            const u32 r = static_cast<u32>(Dynarmic::A64::RegNumber(inst.GetArg(0).GetA64RegRef()));
            if (r < 4) {
                EmitValI64(inst.GetArg(1));
                fb_.LocalSet(kParamX0 + r);
            } else if (r < 31) {
                fb_.LocalGet(kParamCtx);
                EmitValI64(inst.GetArg(1));
                fb_.I64Store(3, abi::kOffX + r * 8, kMemRam);
            }
            break;
        }

        case IROp::A64GetS: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            fb_.SimdMem(SimdOp::V128Load32Zero, 2, abi::kOffV + v * 16, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64GetD: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            fb_.SimdMem(SimdOp::V128Load64Zero, 3, abi::kOffV + v * 16, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64GetQ: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            fb_.SimdMem(SimdOp::V128Load, 4, abi::kOffV + v * 16, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64SetS: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            EmitValV128(inst.GetArg(1));
            fb_.V128ConstU64(0xFFFFFFFFULL, 0);
            fb_.Simd(SimdOp::V128And);
            fb_.SimdMem(SimdOp::V128Store, 4, abi::kOffV + v * 16, kMemRam);
            break;
        }

        case IROp::A64SetD: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            EmitValV128(inst.GetArg(1));
            fb_.I64Const(0);
            fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.SimdMem(SimdOp::V128Store, 4, abi::kOffV + v * 16, kMemRam);
            break;
        }

        case IROp::A64SetQ: {
            const u32 v = static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()));
            fb_.LocalGet(kParamCtx);
            EmitValV128(inst.GetArg(1));
            fb_.SimdMem(SimdOp::V128Store, 4, abi::kOffV + v * 16, kMemRam);
            break;
        }

        case IROp::A64GetSP:
            fb_.LocalGet(kParamSp);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64SetSP:
            EmitValI64(inst.GetArg(0));
            fb_.LocalSet(kParamSp);
            break;

        case IROp::A64GetFPCR:
            fb_.LocalGet(kParamCtx);
            fb_.I32Load(2, abi::kOffFpcr, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64SetFPCR:
            fb_.LocalGet(kParamCtx);
            EmitValI32(inst.GetArg(0));
            fb_.I32Store(2, abi::kOffFpcr, kMemRam);
            break;

        case IROp::A64GetFPSR:
            fb_.LocalGet(kParamCtx);
            fb_.I32Load(2, abi::kOffFpsr, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64SetFPSR:
            fb_.LocalGet(kParamCtx);
            EmitValI32(inst.GetArg(0));
            fb_.I32Store(2, abi::kOffFpsr, kMemRam);
            break;

        case IROp::A64SetPC:
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(0));
            fb_.I64Store(3, abi::kOffPc, kMemRam);
            break;

        case IROp::A64CallSupervisor:
            EmitSpillHotRegs();
            fb_.LocalGet(kParamCtx);
            EmitValI32(inst.GetArg(0));
            fb_.Call(HostFn(HostImport::Svc));
            EmitReloadHotRegs();
            break;

        case IROp::A64ExceptionRaised:
            EmitSpillHotRegs();
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(0));  // pc
            EmitValI32(inst.GetArg(1));  // exc
            fb_.Call(HostFn(HostImport::Exception));
            EmitReloadHotRegs();
            break;

        case IROp::A64DataCacheOperationRaised:
            // arg 0 = loc, arg 1 = DataCacheOperation, arg 2 = vaddr
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(2));  // va
            EmitValI32(inst.GetArg(1));  // op
            fb_.Call(HostFn(HostImport::DataCacheOp));
            break;

        case IROp::A64InstructionCacheOperationRaised:
            // No-op in AOT WASM (code is immutable)
            break;

        case IROp::A64DataSynchronizationBarrier:
        case IROp::A64DataMemoryBarrier:
        case IROp::A64InstructionSynchronizationBarrier:
            fb_.AtomicFence();
            break;

        case IROp::A64GetCNTFRQ:
            // Nintendo Switch Tegra X1 standard timer frequency: 19.2 MHz
            fb_.I32ConstU(19200000u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64GetCNTPCT:
            fb_.LocalGet(kParamCtx);
            fb_.Call(HostFn(HostImport::GetCntpct));
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64GetCTR:
            fb_.I32ConstU(0x8444C004u);  // Standard Cortex-A57 CTR_EL0
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64GetDCZID:
            fb_.LocalGet(kParamCtx);
            fb_.I32Load(2, abi::kOffDczid, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64GetTPIDR:
            fb_.LocalGet(kParamCtx);
            fb_.I64Load(3, abi::kOffTpidr, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64SetTPIDR:
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(0));
            fb_.I64Store(3, abi::kOffTpidr, kMemRam);
            break;

        case IROp::A64GetTPIDRRO:
            fb_.LocalGet(kParamCtx);
            fb_.I64Load(3, abi::kOffTpidrro, kMemRam);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // A64 Memory Accesses
        // =====================================================================
        case IROp::A64ClearExclusive:
            fb_.LocalGet(kParamCtx);
            fb_.Call(HostFn(HostImport::ExclClear));
            break;

        case IROp::A64ReadMemory8:   EmitMemRead(inst.GetArg(1), 1, GetOrAllocLocal(&inst), IsOrderedAccType(inst.GetArg(2).GetAccType())); break;
        case IROp::A64ReadMemory16:  EmitMemRead(inst.GetArg(1), 2, GetOrAllocLocal(&inst), IsOrderedAccType(inst.GetArg(2).GetAccType())); break;
        case IROp::A64ReadMemory32:  EmitMemRead(inst.GetArg(1), 4, GetOrAllocLocal(&inst), IsOrderedAccType(inst.GetArg(2).GetAccType())); break;
        case IROp::A64ReadMemory64:  EmitMemRead(inst.GetArg(1), 8, GetOrAllocLocal(&inst), IsOrderedAccType(inst.GetArg(2).GetAccType())); break;
        case IROp::A64ReadMemory128: EmitMemRead(inst.GetArg(1), 16, GetOrAllocLocal(&inst), IsOrderedAccType(inst.GetArg(2).GetAccType())); break;

        case IROp::A64WriteMemory8:   EmitMemWrite(inst.GetArg(1), inst.GetArg(2), 1, IsOrderedAccType(inst.GetArg(3).GetAccType())); break;
        case IROp::A64WriteMemory16:  EmitMemWrite(inst.GetArg(1), inst.GetArg(2), 2, IsOrderedAccType(inst.GetArg(3).GetAccType())); break;
        case IROp::A64WriteMemory32:  EmitMemWrite(inst.GetArg(1), inst.GetArg(2), 4, IsOrderedAccType(inst.GetArg(3).GetAccType())); break;
        case IROp::A64WriteMemory64:  EmitMemWrite(inst.GetArg(1), inst.GetArg(2), 8, IsOrderedAccType(inst.GetArg(3).GetAccType())); break;
        case IROp::A64WriteMemory128: EmitMemWrite(inst.GetArg(1), inst.GetArg(2), 16, IsOrderedAccType(inst.GetArg(3).GetAccType())); break;

        case IROp::A64ExclusiveReadMemory8:
        case IROp::A64ExclusiveReadMemory16:
        case IROp::A64ExclusiveReadMemory32:
        case IROp::A64ExclusiveReadMemory64: {
            const u32 sz = (op == IROp::A64ExclusiveReadMemory8)  ? 1
                         : (op == IROp::A64ExclusiveReadMemory16) ? 2
                         : (op == IROp::A64ExclusiveReadMemory32) ? 4 : 8;
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(1));
            fb_.I32ConstU(sz);
            fb_.Call(HostFn(HostImport::ExclRead));
            if (sz < 8) fb_.I32WrapI64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64ExclusiveReadMemory128:
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(1));
            fb_.Call(HostFn(HostImport::ExclRead128));
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::A64ExclusiveWriteMemory8:
        case IROp::A64ExclusiveWriteMemory16:
        case IROp::A64ExclusiveWriteMemory32:
        case IROp::A64ExclusiveWriteMemory64: {
            const u32 sz = (op == IROp::A64ExclusiveWriteMemory8)  ? 1
                         : (op == IROp::A64ExclusiveWriteMemory16) ? 2
                         : (op == IROp::A64ExclusiveWriteMemory32) ? 4 : 8;
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(1));
            EmitValI64(inst.GetArg(2));
            fb_.I32ConstU(sz);
            fb_.Call(HostFn(HostImport::ExclWrite));
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::A64ExclusiveWriteMemory128:
            EmitValV128(inst.GetArg(2));
            fb_.LocalSet(loc_tmpv128_a_);
            fb_.LocalGet(kParamCtx);
            EmitValI64(inst.GetArg(1));
            fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, 0);
            fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, 1);
            fb_.Call(HostFn(HostImport::ExclWrite128));
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // Flag Helpers & Packing / Extraction / Selection
        // =====================================================================
        case IROp::GetCFlagFromNZCV:
            EmitValI32(inst.GetArg(0));
            fb_.I32Const(29); fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::NZCVFromPackedFlags:
            EmitValI32(inst.GetArg(0));
            fb_.I32ConstU(0xF0000000u); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::Pack2x32To1x64:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32U();
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32U(); fb_.I64Const(32); fb_.I64Shl();
            fb_.I64Or();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::Pack2x64To1x128:
            fb_.V128ConstZero();
            EmitValI64(inst.GetArg(0)); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 0);
            EmitValI64(inst.GetArg(1)); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::LeastSignificantWord:
            EmitValI64(inst.GetArg(0));
            fb_.I32WrapI64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::LeastSignificantHalf:
            EmitValI32(inst.GetArg(0));
            fb_.I32ConstU(0xFFFFu); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::LeastSignificantByte:
            EmitValI32(inst.GetArg(0));
            fb_.I32ConstU(0xFFu); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::MostSignificantWord: {
            EmitValI64(inst.GetArg(0));
            fb_.LocalSet(loc_tmp64_a_);
            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            if (auto* carry_inst = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                fb_.LocalGet(loc_tmp64_a_); fb_.I32WrapI64();
                fb_.I32Const(31); fb_.I32ShrU();
                fb_.LocalSet(GetOrAllocLocal(carry_inst));
            }
            break;
        }

        case IROp::MostSignificantBit:
            EmitValI32(inst.GetArg(0));
            fb_.I32Const(31); fb_.I32ShrU();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::IsZero32:
            EmitValI32(inst.GetArg(0));
            fb_.I32Eqz();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::IsZero64:
            EmitValI64(inst.GetArg(0));
            fb_.I64Eqz();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::TestBit:
            EmitValI64(inst.GetArg(0));
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32U();
            fb_.I64ShrU();
            fb_.I32WrapI64();
            fb_.I32Const(1); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::ConditionalSelect32:
        case IROp::ConditionalSelectNZCV:
            EmitValI32(inst.GetArg(1));
            EmitValI32(inst.GetArg(2));
            EmitCondCheck(inst.GetArg(0).GetCond());
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::ConditionalSelect64:
            EmitValI64(inst.GetArg(1));
            EmitValI64(inst.GetArg(2));
            EmitCondCheck(inst.GetArg(0).GetCond());
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // Core ALU: Shifts & Rotates
        // =====================================================================
        case IROp::LogicalShiftLeftMasked32:
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32Shl();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::LogicalShiftLeftMasked64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64Shl();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::LogicalShiftRightMasked32:
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32ShrU();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::LogicalShiftRightMasked64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64ShrU();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::ArithmeticShiftRightMasked32:
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32ShrS();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::ArithmeticShiftRightMasked64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64ShrS();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::RotateRightMasked32:
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32Rotr();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::RotateRightMasked64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64Rotr();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::LogicalShiftLeft32: {
            const IRValue sh = inst.GetArg(1);
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            if (sh.IsImmediate()) {
                const u8 s = sh.GetU8();
                if (s == 0) {
                    fb_.LocalGet(loc_tmp32_a_);
                } else if (s >= 32) {
                    fb_.I32Const(0);
                } else {
                    fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(s); fb_.I32Shl();
                }
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    if (s == 0) {
                        EmitValI32(inst.GetArg(2));
                    } else if (s <= 32) {
                        fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(32 - s); fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                    } else {
                        fb_.I32Const(0);
                    }
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            } else {
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.I32Const(0);
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Shl();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32GeU();
                fb_.Select();
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
                    PushIf(BlockType::I32);
                        EmitValI32(inst.GetArg(2));
                    PushElse();
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32LeU();
                        PushIf(BlockType::I32);
                            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(32); fb_.LocalGet(loc_tmp32_b_); fb_.I32Sub();
                            fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                        PushElse();
                            fb_.I32Const(0);
                        PopEnd();
                    PopEnd();
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            }
            break;
        }

        case IROp::LogicalShiftLeft64: {
            const IRValue sh = inst.GetArg(1);
            EmitValI64(inst.GetArg(0));
            if (sh.IsImmediate()) {
                const u8 s = sh.GetU8();
                if (s >= 64) {
                    fb_.Drop(); fb_.I64Const(0);
                } else if (s > 0) {
                    fb_.I64ConstU(s); fb_.I64Shl();
                }
            } else {
                fb_.LocalSet(loc_tmp64_a_);
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.I64Const(0);
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64Shl();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(64); fb_.I32GeU();
                fb_.Select();
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::LogicalShiftRight32: {
            const IRValue sh = inst.GetArg(1);
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            if (sh.IsImmediate()) {
                const u8 s = sh.GetU8();
                if (s == 0) {
                    fb_.LocalGet(loc_tmp32_a_);
                } else if (s >= 32) {
                    fb_.I32Const(0);
                } else {
                    fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(s); fb_.I32ShrU();
                }
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    if (s == 0) {
                        EmitValI32(inst.GetArg(2));
                    } else if (s <= 32) {
                        fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(s - 1); fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                    } else {
                        fb_.I32Const(0);
                    }
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            } else {
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.I32Const(0);
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32ShrU();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32GeU();
                fb_.Select();
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
                    PushIf(BlockType::I32);
                        EmitValI32(inst.GetArg(2));
                    PushElse();
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32LeU();
                        PushIf(BlockType::I32);
                            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(1); fb_.I32Sub();
                            fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                        PushElse();
                            fb_.I32Const(0);
                        PopEnd();
                    PopEnd();
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            }
            break;
        }

        case IROp::LogicalShiftRight64: {
            const IRValue sh = inst.GetArg(1);
            EmitValI64(inst.GetArg(0));
            if (sh.IsImmediate()) {
                const u8 s = sh.GetU8();
                if (s >= 64) {
                    fb_.Drop(); fb_.I64Const(0);
                } else if (s > 0) {
                    fb_.I64ConstU(s); fb_.I64ShrU();
                }
            } else {
                fb_.LocalSet(loc_tmp64_a_);
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.I64Const(0);
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64ShrU();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(64); fb_.I32GeU();
                fb_.Select();
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::ArithmeticShiftRight32: {
            const IRValue sh = inst.GetArg(1);
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            if (sh.IsImmediate()) {
                const u8 s = sh.GetU8();
                const u8 clamped = std::min<u8>(s, 31);
                fb_.LocalGet(loc_tmp32_a_);
                if (clamped > 0) {
                    fb_.I32ConstU(clamped); fb_.I32ShrS();
                }
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    if (s == 0) {
                        EmitValI32(inst.GetArg(2));
                    } else {
                        const u8 bit = std::min<u8>(s - 1, 31);
                        fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(bit); fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                    }
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            } else {
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(31); fb_.I32ShrS();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32ShrS();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32GeU();
                fb_.Select();
                fb_.LocalSet(GetOrAllocLocal(&inst));
                if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
                    PushIf(BlockType::I32);
                        EmitValI32(inst.GetArg(2));
                    PushElse();
                        fb_.LocalGet(loc_tmp32_a_);
                        fb_.I32Const(31);
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(1); fb_.I32Sub();
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(32); fb_.I32GeU();
                        fb_.Select();
                        fb_.I32ShrU(); fb_.I32Const(1); fb_.I32And();
                    PopEnd();
                    fb_.LocalSet(GetOrAllocLocal(ci));
                }
            }
            break;
        }

        case IROp::ArithmeticShiftRight64: {
            const IRValue sh = inst.GetArg(1);
            EmitValI64(inst.GetArg(0));
            if (sh.IsImmediate()) {
                const u8 clamped = std::min<u8>(sh.GetU8(), 63);
                if (clamped > 0) {
                    fb_.I64ConstU(clamped); fb_.I64ShrS();
                }
            } else {
                fb_.LocalSet(loc_tmp64_a_);
                EmitValI32(sh); fb_.LocalSet(loc_tmp32_b_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(63); fb_.I64ShrS();
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64ShrS();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(64); fb_.I32GeU();
                fb_.Select();
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::RotateRight32: {
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Rotr();
            const u32 dst = GetOrAllocLocal(&inst);
            fb_.LocalSet(dst);
            if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
                PushIf(BlockType::I32);
                    EmitValI32(inst.GetArg(2));
                PushElse();
                    fb_.LocalGet(dst); fb_.I32Const(31); fb_.I32ShrU();
                PopEnd();
                fb_.LocalSet(GetOrAllocLocal(ci));
            }
            break;
        }

        case IROp::RotateRight64:
            EmitValI64(inst.GetArg(0));
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32U();
            fb_.I64Rotr();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::RotateRightExtended: {
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(1); fb_.I32ShrU();
            EmitValI32(inst.GetArg(1)); fb_.I32Const(31); fb_.I32Shl();
            fb_.I32Or();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            if (auto* ci = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp)) {
                fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(1); fb_.I32And();
                fb_.LocalSet(GetOrAllocLocal(ci));
            }
            break;
        }

        // =====================================================================
        // Core ALU: Add / Sub / Mul / Div + Exact NZCV / Carry / Overflow
        // =====================================================================
        case IROp::Add32: {
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            EmitValI32(inst.GetArg(2)); fb_.LocalSet(loc_tmp32_c_);

            const u32 dst = GetOrAllocLocal(&inst);
            // Compute exact 64-bit sum for result + carry
            fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U();
            fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64Add();
            fb_.LocalGet(loc_tmp32_c_); fb_.I64ExtendI32U(); fb_.I64Add();
            fb_.LocalTee(loc_tmp64_a_);
            fb_.I32WrapI64();
            fb_.LocalSet(dst);

            IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
            IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
            IRInst* c_inst    = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp);
            IRInst* v_inst    = inst.GetAssociatedPseudoOperation(IROp::GetOverflowFromOp);

            if (c_inst) {
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.LocalSet(GetOrAllocLocal(c_inst));
            }
            if (v_inst) {
                // V = ((~(a ^ b) & (a ^ res)) >> 31) & 1
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Xor(); fb_.I32Const(-1); fb_.I32Xor();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(dst); fb_.I32Xor();
                fb_.I32And(); fb_.I32Const(31); fb_.I32ShrU();
                fb_.LocalSet(GetOrAllocLocal(v_inst));
            }
            if (nzcv_inst) {
                // N (bit 31)
                fb_.LocalGet(dst); fb_.I32ConstU(0x80000000u); fb_.I32And();
                // Z (bit 30)
                fb_.LocalGet(dst); fb_.I32Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                // C (bit 29)
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.I32Const(29); fb_.I32Shl(); fb_.I32Or();
                // V (bit 28)
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Xor(); fb_.I32Const(-1); fb_.I32Xor();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(dst); fb_.I32Xor();
                fb_.I32And(); fb_.I32Const(31); fb_.I32ShrU();
                fb_.I32Const(28); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
            }
            if (nz_inst) {
                fb_.LocalGet(dst); fb_.I32ConstU(0x80000000u); fb_.I32And();
                fb_.LocalGet(dst); fb_.I32Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nz_inst));
            }
            break;
        }

        case IROp::Add64: {
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            EmitValI32(inst.GetArg(2)); fb_.I64ExtendI32U(); fb_.LocalSet(loc_tmp64_c_);

            const u32 dst = GetOrAllocLocal(&inst);
            // s1 = a + b; res = s1 + carry
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Add();
            fb_.LocalTee(loc_tmp64_d_);
            fb_.LocalGet(loc_tmp64_c_); fb_.I64Add();
            fb_.LocalSet(dst);

            IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
            IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
            IRInst* c_inst    = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp);
            IRInst* v_inst    = inst.GetAssociatedPseudoOperation(IROp::GetOverflowFromOp);

            auto emit_carry64 = [&]() {
                // (s1 <u a) | (res <u s1)
                fb_.LocalGet(loc_tmp64_d_); fb_.LocalGet(loc_tmp64_a_); fb_.I64LtU();
                fb_.LocalGet(dst); fb_.LocalGet(loc_tmp64_d_); fb_.I64LtU();
                fb_.I32Or();
            };
            auto emit_overflow64 = [&]() {
                // ((~(a ^ b) & (a ^ res)) >> 63) as i32
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Xor(); fb_.I64Const(-1); fb_.I64Xor();
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(dst); fb_.I64Xor();
                fb_.I64And(); fb_.I64Const(63); fb_.I64ShrU(); fb_.I32WrapI64();
            };

            if (c_inst) { emit_carry64(); fb_.LocalSet(GetOrAllocLocal(c_inst)); }
            if (v_inst) { emit_overflow64(); fb_.LocalSet(GetOrAllocLocal(v_inst)); }
            if (nzcv_inst) {
                fb_.LocalGet(dst); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.I32ConstU(0x80000000u); fb_.I32And();
                fb_.LocalGet(dst); fb_.I64Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                emit_carry64(); fb_.I32Const(29); fb_.I32Shl(); fb_.I32Or();
                emit_overflow64(); fb_.I32Const(28); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
            }
            if (nz_inst) {
                EmitLogicalFlags64(inst, dst);
            }
            break;
        }

        case IROp::Sub32: {
            // ARM SubWithCarry(a, b, c_in) = a + (~b) + c_in
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            EmitValI32(inst.GetArg(2)); fb_.LocalSet(loc_tmp32_c_);

            const u32 dst = GetOrAllocLocal(&inst);
            fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U();
            fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(-1); fb_.I32Xor(); fb_.I64ExtendI32U(); fb_.I64Add();
            fb_.LocalGet(loc_tmp32_c_); fb_.I64ExtendI32U(); fb_.I64Add();
            fb_.LocalTee(loc_tmp64_a_);
            fb_.I32WrapI64();
            fb_.LocalSet(dst);

            IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
            IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
            IRInst* c_inst    = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp);
            IRInst* v_inst    = inst.GetAssociatedPseudoOperation(IROp::GetOverflowFromOp);

            if (c_inst) {
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.LocalSet(GetOrAllocLocal(c_inst));
            }
            if (v_inst) {
                // V = (((a ^ b) & (a ^ res)) >> 31) & 1
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Xor();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(dst); fb_.I32Xor();
                fb_.I32And(); fb_.I32Const(31); fb_.I32ShrU();
                fb_.LocalSet(GetOrAllocLocal(v_inst));
            }
            if (nzcv_inst) {
                fb_.LocalGet(dst); fb_.I32ConstU(0x80000000u); fb_.I32And();
                fb_.LocalGet(dst); fb_.I32Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.I32Const(29); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Xor();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(dst); fb_.I32Xor();
                fb_.I32And(); fb_.I32Const(31); fb_.I32ShrU();
                fb_.I32Const(28); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
            }
            if (nz_inst) {
                fb_.LocalGet(dst); fb_.I32ConstU(0x80000000u); fb_.I32And();
                fb_.LocalGet(dst); fb_.I32Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nz_inst));
            }
            break;
        }

        case IROp::Sub64: {
            // ARM SubWithCarry64(a, b, c_in) = a + (~b) + c_in
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            EmitValI32(inst.GetArg(2)); fb_.I64ExtendI32U(); fb_.LocalSet(loc_tmp64_c_);

            const u32 dst = GetOrAllocLocal(&inst);
            // s1 = a + (~b); res = s1 + c_in
            fb_.LocalGet(loc_tmp64_a_);
            fb_.LocalGet(loc_tmp64_b_); fb_.I64Const(-1); fb_.I64Xor();
            fb_.I64Add();
            fb_.LocalTee(loc_tmp64_d_);
            fb_.LocalGet(loc_tmp64_c_);
            fb_.I64Add();
            fb_.LocalSet(dst);

            IRInst* nzcv_inst = inst.GetAssociatedPseudoOperation(IROp::GetNZCVFromOp);
            IRInst* nz_inst   = inst.GetAssociatedPseudoOperation(IROp::GetNZFromOp);
            IRInst* c_inst    = inst.GetAssociatedPseudoOperation(IROp::GetCarryFromOp);
            IRInst* v_inst    = inst.GetAssociatedPseudoOperation(IROp::GetOverflowFromOp);

            auto emit_carry64 = [&]() {
                fb_.LocalGet(loc_tmp64_d_); fb_.LocalGet(loc_tmp64_a_); fb_.I64LtU();
                fb_.LocalGet(dst); fb_.LocalGet(loc_tmp64_d_); fb_.I64LtU();
                fb_.I32Or();
            };
            auto emit_overflow64 = [&]() {
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Xor();
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(dst); fb_.I64Xor();
                fb_.I64And(); fb_.I64Const(63); fb_.I64ShrU(); fb_.I32WrapI64();
            };

            if (c_inst) { emit_carry64(); fb_.LocalSet(GetOrAllocLocal(c_inst)); }
            if (v_inst) { emit_overflow64(); fb_.LocalSet(GetOrAllocLocal(v_inst)); }
            if (nzcv_inst) {
                fb_.LocalGet(dst); fb_.I64Const(32); fb_.I64ShrU(); fb_.I32WrapI64();
                fb_.I32ConstU(0x80000000u); fb_.I32And();
                fb_.LocalGet(dst); fb_.I64Eqz(); fb_.I32Const(30); fb_.I32Shl(); fb_.I32Or();
                emit_carry64(); fb_.I32Const(29); fb_.I32Shl(); fb_.I32Or();
                emit_overflow64(); fb_.I32Const(28); fb_.I32Shl(); fb_.I32Or();
                fb_.LocalSet(GetOrAllocLocal(nzcv_inst));
            }
            if (nz_inst) {
                EmitLogicalFlags64(inst, dst);
            }
            break;
        }

        case IROp::Mul32:
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32Mul();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::Mul64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64Mul();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::UnsignedMultiplyHigh64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1));
            fb_.Call(helpers_.fn_mulhi_u64);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::SignedMultiplyHigh64:
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1));
            fb_.Call(helpers_.fn_mulhi_s64);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // AArch64 integer division NEVER traps: x/0 == 0, INT_MIN/-1 == INT_MIN
        case IROp::UnsignedDiv32:
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
            PushIf(BlockType::I32);
                fb_.I32Const(0);
            PushElse();
                fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32DivU();
            PopEnd();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::UnsignedDiv64:
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_b_); fb_.I64Eqz();
            PushIf(BlockType::I64);
                fb_.I64Const(0);
            PushElse();
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64DivU();
            PopEnd();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::SignedDiv32:
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmp32_b_); fb_.I32Eqz();
            PushIf(BlockType::I32);
                fb_.I32Const(0);
            PushElse();
                fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0x80000000u); fb_.I32Eq();
                fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(-1); fb_.I32Eq();
                fb_.I32And();
                PushIf(BlockType::I32);
                    fb_.I32ConstU(0x80000000u);
                PushElse();
                    fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32DivS();
                PopEnd();
            PopEnd();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::SignedDiv64:
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_b_); fb_.I64Eqz();
            PushIf(BlockType::I64);
                fb_.I64Const(0);
            PushElse();
                fb_.LocalGet(loc_tmp64_a_); fb_.I64ConstU(0x8000000000000000ULL); fb_.I64Eq();
                fb_.LocalGet(loc_tmp64_b_); fb_.I64Const(-1); fb_.I64Eq();
                fb_.I32And();
                PushIf(BlockType::I64);
                    fb_.I64ConstU(0x8000000000000000ULL);
                PushElse();
                    fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64DivS();
                PopEnd();
            PopEnd();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // Core ALU: Bitwise (+ optional NZCV flags)
        // =====================================================================
        case IROp::And32: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32And(); fb_.LocalSet(dst);
            EmitLogicalFlags32(inst, dst);
            break;
        }
        case IROp::And64: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64And(); fb_.LocalSet(dst);
            EmitLogicalFlags64(inst, dst);
            break;
        }
        case IROp::AndNot32: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI32(inst.GetArg(0));
            EmitValI32(inst.GetArg(1)); fb_.I32Const(-1); fb_.I32Xor();
            fb_.I32And(); fb_.LocalSet(dst);
            EmitLogicalFlags32(inst, dst);
            break;
        }
        case IROp::AndNot64: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI64(inst.GetArg(0));
            EmitValI64(inst.GetArg(1)); fb_.I64Const(-1); fb_.I64Xor();
            fb_.I64And(); fb_.LocalSet(dst);
            EmitLogicalFlags64(inst, dst);
            break;
        }
        case IROp::Eor32: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32Xor(); fb_.LocalSet(dst);
            EmitLogicalFlags32(inst, dst);
            break;
        }
        case IROp::Eor64: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64Xor(); fb_.LocalSet(dst);
            EmitLogicalFlags64(inst, dst);
            break;
        }
        case IROp::Or32: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI32(inst.GetArg(0)); EmitValI32(inst.GetArg(1)); fb_.I32Or(); fb_.LocalSet(dst);
            EmitLogicalFlags32(inst, dst);
            break;
        }
        case IROp::Or64: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI64(inst.GetArg(0)); EmitValI64(inst.GetArg(1)); fb_.I64Or(); fb_.LocalSet(dst);
            EmitLogicalFlags64(inst, dst);
            break;
        }
        case IROp::Not32: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI32(inst.GetArg(0)); fb_.I32Const(-1); fb_.I32Xor(); fb_.LocalSet(dst);
            EmitLogicalFlags32(inst, dst);
            break;
        }
        case IROp::Not64: {
            const u32 dst = GetOrAllocLocal(&inst);
            EmitValI64(inst.GetArg(0)); fb_.I64Const(-1); fb_.I64Xor(); fb_.LocalSet(dst);
            EmitLogicalFlags64(inst, dst);
            break;
        }

        // =====================================================================
        // Core ALU: Sign/Zero Extend, ByteReverse, CLZ, Extract, Replicate, Min/Max
        // =====================================================================
        case IROp::SignExtendByteToWord:
            EmitValI32(inst.GetArg(0)); fb_.I32Extend8S(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::SignExtendHalfToWord:
            EmitValI32(inst.GetArg(0)); fb_.I32Extend16S(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::SignExtendByteToLong:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32U(); fb_.I64Extend8S(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::SignExtendHalfToLong:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32U(); fb_.I64Extend16S(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::SignExtendWordToLong:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32S(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendByteToWord:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFu); fb_.I32And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendHalfToWord:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFFFu); fb_.I32And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendByteToLong:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFu); fb_.I32And(); fb_.I64ExtendI32U(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendHalfToLong:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFFFu); fb_.I32And(); fb_.I64ExtendI32U(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendWordToLong:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32U(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::ZeroExtendLongToQuad:
            fb_.V128ConstZero();
            EmitValI64(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I64x2ReplaceLane, 0);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::ByteReverseHalf:
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0xFFu); fb_.I32And(); fb_.I32Const(8); fb_.I32Shl();
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(8); fb_.I32ShrU(); fb_.I32ConstU(0xFFu); fb_.I32And();
            fb_.I32Or();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::ByteReverseWord:
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(24); fb_.I32Shl();
            fb_.LocalGet(loc_tmp32_a_); fb_.I32ConstU(0xFF00u); fb_.I32And(); fb_.I32Const(8); fb_.I32Shl(); fb_.I32Or();
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(8); fb_.I32ShrU(); fb_.I32ConstU(0xFF00u); fb_.I32And(); fb_.I32Or();
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(24); fb_.I32ShrU(); fb_.I32Or();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::ByteReverseDual:
            // Fast 1-instruction SIMD byte-swap on low 64 bits!
            fb_.V128ConstZero();
            EmitValI64(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I64x2ReplaceLane, 0);
            fb_.LocalTee(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle({7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15});
            fb_.SimdLane(SimdOp::I64x2ExtractLane, 0);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::CountLeadingZeros32:
            EmitValI32(inst.GetArg(0)); fb_.I32Clz(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::CountLeadingZeros64:
            EmitValI64(inst.GetArg(0)); fb_.I64Clz(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::ExtractRegister32: {
            // (m_lo, n_hi, lsb) -> (m >> lsb) | (n << (32 - lsb))
            const u8 lsb = inst.GetArg(2).GetU8() & 31u;
            if (lsb == 0) {
                EmitValI32(inst.GetArg(0));
            } else {
                EmitValI32(inst.GetArg(0)); fb_.I32ConstU(lsb); fb_.I32ShrU();
                EmitValI32(inst.GetArg(1)); fb_.I32ConstU(32 - lsb); fb_.I32Shl();
                fb_.I32Or();
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::ExtractRegister64: {
            const u8 lsb = inst.GetArg(2).GetU8() & 63u;
            if (lsb == 0) {
                EmitValI64(inst.GetArg(0));
            } else {
                EmitValI64(inst.GetArg(0)); fb_.I64ConstU(lsb); fb_.I64ShrU();
                EmitValI64(inst.GetArg(1)); fb_.I64ConstU(64 - lsb); fb_.I64Shl();
                fb_.I64Or();
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::ReplicateBit32: {
            const u8 bit = inst.GetArg(1).GetU8() & 31u;
            EmitValI32(inst.GetArg(0));
            if (bit < 31) {
                fb_.I32ConstU(31 - bit); fb_.I32Shl();
            }
            fb_.I32Const(31); fb_.I32ShrS();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::ReplicateBit64: {
            const u8 bit = inst.GetArg(1).GetU8() & 63u;
            EmitValI64(inst.GetArg(0));
            if (bit < 63) {
                fb_.I64ConstU(63 - bit); fb_.I64Shl();
            }
            fb_.I64Const(63); fb_.I64ShrS();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::MaxSigned32:
        case IROp::MaxUnsigned32:
        case IROp::MinSigned32:
        case IROp::MinUnsigned32:
            EmitValI32(inst.GetArg(0)); fb_.LocalSet(loc_tmp32_a_);
            EmitValI32(inst.GetArg(1)); fb_.LocalSet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_);
            if (op == IROp::MaxSigned32)        fb_.I32GtS();
            else if (op == IROp::MaxUnsigned32) fb_.I32GtU();
            else if (op == IROp::MinSigned32)   fb_.I32LtS();
            else                                fb_.I32LtU();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::MaxSigned64:
        case IROp::MaxUnsigned64:
        case IROp::MinSigned64:
        case IROp::MinUnsigned64:
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_);
            if (op == IROp::MaxSigned64)        fb_.I64GtS();
            else if (op == IROp::MaxUnsigned64) fb_.I64GtU();
            else if (op == IROp::MinSigned64)   fb_.I64LtS();
            else                                fb_.I64LtU();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // Scalar Saturated Arithmetic
        // =====================================================================
        case IROp::SignedSaturatedAdd8:
        case IROp::SignedSaturatedAdd16:
        case IROp::SignedSaturatedSub8:
        case IROp::SignedSaturatedSub16:
        case IROp::UnsignedSaturatedAdd8:
        case IROp::UnsignedSaturatedAdd16:
        case IROp::UnsignedSaturatedSub8:
        case IROp::UnsignedSaturatedSub16: {
            const bool is8 = (op == IROp::SignedSaturatedAdd8 || op == IROp::SignedSaturatedSub8 ||
                              op == IROp::UnsignedSaturatedAdd8 || op == IROp::UnsignedSaturatedSub8);
            const SimdOp sop =
                (op == IROp::SignedSaturatedAdd8)    ? SimdOp::I8x16AddSatS :
                (op == IROp::SignedSaturatedAdd16)   ? SimdOp::I16x8AddSatS :
                (op == IROp::SignedSaturatedSub8)    ? SimdOp::I8x16SubSatS :
                (op == IROp::SignedSaturatedSub16)   ? SimdOp::I16x8SubSatS :
                (op == IROp::UnsignedSaturatedAdd8)  ? SimdOp::I8x16AddSatU :
                (op == IROp::UnsignedSaturatedAdd16) ? SimdOp::I16x8AddSatU :
                (op == IROp::UnsignedSaturatedSub8)  ? SimdOp::I8x16SubSatU : SimdOp::I16x8SubSatU;
            EmitValI32(inst.GetArg(0)); fb_.Simd(is8 ? SimdOp::I8x16Splat : SimdOp::I16x8Splat);
            EmitValI32(inst.GetArg(1)); fb_.Simd(is8 ? SimdOp::I8x16Splat : SimdOp::I16x8Splat);
            fb_.Simd(sop);
            fb_.SimdLane(is8 ? SimdOp::I8x16ExtractLaneU : SimdOp::I16x8ExtractLaneU, 0);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::SignedSaturatedAdd32:
        case IROp::SignedSaturatedSub32: {
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32S();
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32S();
            if (op == IROp::SignedSaturatedAdd32) fb_.I64Add(); else fb_.I64Sub();
            fb_.LocalSet(loc_tmp64_a_);
            // clamp to [-2^31, 2^31-1]
            fb_.I64Const(0x7FFFFFFFLL);
            fb_.LocalGet(loc_tmp64_a_);
            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0x7FFFFFFFLL); fb_.I64GtS();
            fb_.Select();
            fb_.LocalSet(loc_tmp64_a_);
            fb_.I64Const(-0x80000000LL);
            fb_.LocalGet(loc_tmp64_a_);
            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(-0x80000000LL); fb_.I64LtS();
            fb_.Select();
            fb_.I32WrapI64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::UnsignedSaturatedAdd32:
        case IROp::UnsignedSaturatedSub32: {
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32U();
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32U();
            if (op == IROp::UnsignedSaturatedAdd32) {
                fb_.I64Add(); fb_.LocalSet(loc_tmp64_a_);
                fb_.I64ConstU(0xFFFFFFFFULL); fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64ConstU(0xFFFFFFFFULL); fb_.I64GtU();
                fb_.Select();
            } else {
                fb_.I64Sub(); fb_.LocalSet(loc_tmp64_a_);
                fb_.I64Const(0); fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                fb_.Select();
            }
            fb_.I32WrapI64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::SignedSaturatedAdd64:
        case IROp::SignedSaturatedSub64: {
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_);
            if (op == IROp::SignedSaturatedAdd64) fb_.I64Add(); else fb_.I64Sub();
            fb_.LocalSet(loc_tmp64_c_);
            // overflow = ((a ^ res) & ((add ? ~(a ^ b) : (a ^ b)))) <s 0
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_c_); fb_.I64Xor();
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Xor();
            if (op == IROp::SignedSaturatedAdd64) { fb_.I64Const(-1); fb_.I64Xor(); }
            fb_.I64And(); fb_.I64Const(0); fb_.I64LtS();
            PushIf(BlockType::I64);
                // If a <s 0 -> INT64_MIN, else INT64_MAX
                fb_.I64ConstU(0x8000000000000000ULL);
                fb_.I64ConstU(0x7FFFFFFFFFFFFFFFULL);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                fb_.Select();
            PushElse();
                fb_.LocalGet(loc_tmp64_c_);
            PopEnd();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::UnsignedSaturatedAdd64:
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Add(); fb_.LocalSet(loc_tmp64_c_);
            fb_.I64Const(-1);
            fb_.LocalGet(loc_tmp64_c_);
            fb_.LocalGet(loc_tmp64_c_); fb_.LocalGet(loc_tmp64_a_); fb_.I64LtU();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::UnsignedSaturatedSub64:
            EmitValI64(inst.GetArg(0)); fb_.LocalSet(loc_tmp64_a_);
            EmitValI64(inst.GetArg(1)); fb_.LocalSet(loc_tmp64_b_);
            fb_.I64Const(0);
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Sub();
            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64LtU();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // =====================================================================
        // CRC32 -> FpHelper
        // =====================================================================
        case IROp::CRC32ISO8:       EmitFpHelperCall(FpHelperOp::Crc32B,  0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32ISO16:      EmitFpHelperCall(FpHelperOp::Crc32H,  0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32ISO32:      EmitFpHelperCall(FpHelperOp::Crc32W,  0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32ISO64:      EmitFpHelperCall(FpHelperOp::Crc32X,  0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32Castagnoli8:  EmitFpHelperCall(FpHelperOp::Crc32CB, 0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32Castagnoli16: EmitFpHelperCall(FpHelperOp::Crc32CH, 0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32Castagnoli32: EmitFpHelperCall(FpHelperOp::Crc32CW, 0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;
        case IROp::CRC32Castagnoli64: EmitFpHelperCall(FpHelperOp::Crc32CX, 0, inst.GetArg(0), inst.GetArg(1), IRValue{}, GetOrAllocLocal(&inst), false); break;

        // =====================================================================
        // Scalar Floating Point (F32 / F64 native WASM + F16 helpers)
        // =====================================================================
        case IROp::FPAbs16:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0x7FFFu); fb_.I32And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPAbs32:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0x7FFFFFFFu); fb_.I32And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPAbs64:
            EmitValI64(inst.GetArg(0)); fb_.I64ConstU(0x7FFFFFFFFFFFFFFFULL); fb_.I64And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPNeg16:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0x8000u); fb_.I32Xor(); fb_.I32ConstU(0xFFFFu); fb_.I32And(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPNeg32:
            EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0x80000000u); fb_.I32Xor(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPNeg64:
            EmitValI64(inst.GetArg(0)); fb_.I64ConstU(0x8000000000000000ULL); fb_.I64Xor(); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::FPAdd32:
        case IROp::FPSub32:
        case IROp::FPMul32:
        case IROp::FPDiv32:
        case IROp::FPMax32:
        case IROp::FPMin32:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32();
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32();
            if (op == IROp::FPAdd32)      fb_.F32Add();
            else if (op == IROp::FPSub32) fb_.F32Sub();
            else if (op == IROp::FPMul32) fb_.F32Mul();
            else if (op == IROp::FPDiv32) fb_.F32Div();
            else if (op == IROp::FPMax32) fb_.F32Max();
            else                          fb_.F32Min();
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPAdd64:
        case IROp::FPSub64:
        case IROp::FPMul64:
        case IROp::FPDiv64:
        case IROp::FPMax64:
        case IROp::FPMin64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64();
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64();
            if (op == IROp::FPAdd64)      fb_.F64Add();
            else if (op == IROp::FPSub64) fb_.F64Sub();
            else if (op == IROp::FPMul64) fb_.F64Mul();
            else if (op == IROp::FPDiv64) fb_.F64Div();
            else if (op == IROp::FPMax64) fb_.F64Max();
            else                          fb_.F64Min();
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMaxNumeric32:
        case IROp::FPMinNumeric32:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_a_);
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_b_);
            // If b != b (NaN) -> a; else if a != a (NaN) -> b; else max/min(a, b)
            fb_.LocalGet(loc_tmpf32_a_);
            fb_.LocalGet(loc_tmpf32_b_);
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_b_);
            if (op == IROp::FPMaxNumeric32) fb_.F32Max(); else fb_.F32Min();
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_a_); fb_.F32Ne();
            fb_.Select();
            fb_.LocalGet(loc_tmpf32_b_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Ne();
            fb_.Select();
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMaxNumeric64:
        case IROp::FPMinNumeric64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.LocalSet(loc_tmpf64_a_);
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64(); fb_.LocalSet(loc_tmpf64_b_);
            fb_.LocalGet(loc_tmpf64_a_);
            fb_.LocalGet(loc_tmpf64_b_);
            fb_.LocalGet(loc_tmpf64_a_); fb_.LocalGet(loc_tmpf64_b_);
            if (op == IROp::FPMaxNumeric64) fb_.F64Max(); else fb_.F64Min();
            fb_.LocalGet(loc_tmpf64_a_); fb_.LocalGet(loc_tmpf64_a_); fb_.F64Ne();
            fb_.Select();
            fb_.LocalGet(loc_tmpf64_b_); fb_.LocalGet(loc_tmpf64_b_); fb_.F64Ne();
            fb_.Select();
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPSqrt32:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.F32Sqrt(); fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPSqrt64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.F64Sqrt(); fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMulAdd32:
        case IROp::FPMulSub32:
            // arg0 = addend, arg1 = op1, arg2 = op2; relaxed_madd(op1, op2, addend) = op1*op2 + addend
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(2)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(op == IROp::FPMulAdd32 ? SimdOp::F32x4RelaxedMadd : SimdOp::F32x4RelaxedNmadd);
            fb_.SimdLane(SimdOp::F32x4ExtractLane, 0);
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMulAdd64:
        case IROp::FPMulSub64:
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            EmitValI64(inst.GetArg(2)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(op == IROp::FPMulAdd64 ? SimdOp::F64x2RelaxedMadd : SimdOp::F64x2RelaxedNmadd);
            fb_.SimdLane(SimdOp::F64x2ExtractLane, 0);
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMulAdd16:
        case IROp::FPMulSub16:
            EmitValI32(inst.GetArg(1)); fb_.Call(helpers_.fn_f16_to_f32); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(2)); fb_.Call(helpers_.fn_f16_to_f32); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f16_to_f32); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(op == IROp::FPMulAdd16 ? SimdOp::F32x4RelaxedMadd : SimdOp::F32x4RelaxedNmadd);
            fb_.SimdLane(SimdOp::F32x4ExtractLane, 0);
            fb_.I32ReinterpretF32();
            fb_.Call(helpers_.fn_f32_to_f16);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMulX32:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_a_);
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_b_);
            // FMULX: 0 * Inf = +-2.0 (with XORed sign), else a * b
            // Check if neither input is NaN AND a * b is NaN (meaning 0 * Inf)
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_a_); fb_.F32Eq();
            fb_.LocalGet(loc_tmpf32_b_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Eq();
            fb_.I32And();
            fb_.LocalSet(loc_tmp32_a_);  // both_not_nan
            fb_.LocalGet(loc_tmpf32_a_); fb_.I32ReinterpretF32();
            fb_.LocalGet(loc_tmpf32_b_); fb_.I32ReinterpretF32();
            fb_.I32Xor(); fb_.I32ConstU(0x80000000u); fb_.I32And();
            fb_.I32ConstU(0x40000000u); fb_.I32Or();  // +-2.0f with XORed sign
            fb_.LocalSet(loc_tmp32_b_);
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Mul();
            fb_.LocalSet(loc_tmpf32_a_);
            fb_.LocalGet(loc_tmp32_b_); fb_.F32ReinterpretI32();
            fb_.LocalGet(loc_tmpf32_a_);
            fb_.LocalGet(loc_tmp32_a_);
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_a_); fb_.F32Ne();
            fb_.I32And();
            fb_.Select();
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPMulX64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64();
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64();
            fb_.F64Mul();
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPCompare32:
            // ARMv8 FCMP NZCV: eq=0x60000000, lt=0x80000000, gt=0x20000000, unordered=0x30000000
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_a_);
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_b_);
            fb_.I32ConstU(0x60000000u);
            fb_.I32ConstU(0x80000000u);
            fb_.I32ConstU(0x20000000u);
            fb_.I32ConstU(0x30000000u);
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Gt();
            fb_.Select();
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Lt();
            fb_.Select();
            fb_.LocalGet(loc_tmpf32_a_); fb_.LocalGet(loc_tmpf32_b_); fb_.F32Eq();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPCompare64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.LocalSet(loc_tmpf64_a_);
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64(); fb_.LocalSet(loc_tmpf64_b_);
            fb_.I32ConstU(0x60000000u);
            fb_.I32ConstU(0x80000000u);
            fb_.I32ConstU(0x20000000u);
            fb_.I32ConstU(0x30000000u);
            fb_.LocalGet(loc_tmpf64_a_); fb_.LocalGet(loc_tmpf64_b_); fb_.F64Gt();
            fb_.Select();
            fb_.LocalGet(loc_tmpf64_a_); fb_.LocalGet(loc_tmpf64_b_); fb_.F64Lt();
            fb_.Select();
            fb_.LocalGet(loc_tmpf64_a_); fb_.LocalGet(loc_tmpf64_b_); fb_.F64Eq();
            fb_.Select();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPRoundInt32:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_a_);
            EmitScalarFloatRound(false, inst.GetArg(1).GetU8(), loc_tmpf32_a_);
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPRoundInt64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.LocalSet(loc_tmpf64_a_);
            EmitScalarFloatRound(true, inst.GetArg(1).GetU8(), loc_tmpf64_a_);
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPRoundInt16:
            EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f16_to_f32);
            fb_.F32ReinterpretI32(); fb_.LocalSet(loc_tmpf32_a_);
            EmitScalarFloatRound(false, inst.GetArg(1).GetU8(), loc_tmpf32_a_);
            fb_.I32ReinterpretF32(); fb_.Call(helpers_.fn_f32_to_f16);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // Float <-> Float conversions
        case IROp::FPSingleToDouble:
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.F64PromoteF32(); fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPDoubleToSingle:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.F32DemoteF64(); fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPHalfToSingle:
            EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f16_to_f32);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPSingleToHalf:
            EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f32_to_f16);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPHalfToDouble:
            EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f16_to_f32);
            fb_.F32ReinterpretI32(); fb_.F64PromoteF32(); fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPDoubleToHalf:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.F32DemoteF64(); fb_.I32ReinterpretF32();
            fb_.Call(helpers_.fn_f32_to_f16);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // Float -> Fixed / Integer conversions (saturating, trap-free!)
        case IROp::FPSingleToFixedS16:
        case IROp::FPSingleToFixedS32:
        case IROp::FPSingleToFixedS64:
        case IROp::FPSingleToFixedU16:
        case IROp::FPSingleToFixedU32:
        case IROp::FPSingleToFixedU64:
        case IROp::FPDoubleToFixedS16:
        case IROp::FPDoubleToFixedS32:
        case IROp::FPDoubleToFixedS64:
        case IROp::FPDoubleToFixedU16:
        case IROp::FPDoubleToFixedU32:
        case IROp::FPDoubleToFixedU64:
        case IROp::FPHalfToFixedS16:
        case IROp::FPHalfToFixedS32:
        case IROp::FPHalfToFixedS64:
        case IROp::FPHalfToFixedU16:
        case IROp::FPHalfToFixedU32:
        case IROp::FPHalfToFixedU64: {
            const bool is_f64 = (op >= IROp::FPDoubleToFixedS16 && op <= IROp::FPDoubleToFixedU64);
            const bool is_f16 = (op >= IROp::FPHalfToFixedS16 && op <= IROp::FPHalfToFixedU64);
            const u8 fbits = inst.GetArg(1).GetU8();
            const u8 rmode = inst.GetArg(2).GetU8();

            if (is_f64) {
                EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64();
                if (fbits > 0) {
                    fb_.F64Const(std::ldexp(1.0, static_cast<int>(fbits)));
                    fb_.F64Mul();
                }
                fb_.LocalSet(loc_tmpf64_a_);
                EmitScalarFloatRound(true, rmode, loc_tmpf64_a_);
            } else {
                if (is_f16) {
                    EmitValI32(inst.GetArg(0)); fb_.Call(helpers_.fn_f16_to_f32); fb_.F32ReinterpretI32();
                } else {
                    EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32();
                }
                if (fbits > 0) {
                    fb_.F32Const(std::ldexp(1.0f, static_cast<int>(fbits)));
                    fb_.F32Mul();
                }
                fb_.LocalSet(loc_tmpf32_a_);
                EmitScalarFloatRound(false, rmode, loc_tmpf32_a_);
            }

            switch (op) {
            case IROp::FPSingleToFixedS16:
            case IROp::FPHalfToFixedS16:
            case IROp::FPSingleToFixedS32:
            case IROp::FPHalfToFixedS32:
                fb_.I32TruncSatF32S(); break;
            case IROp::FPSingleToFixedU16:
            case IROp::FPHalfToFixedU16:
            case IROp::FPSingleToFixedU32:
            case IROp::FPHalfToFixedU32:
                fb_.I32TruncSatF32U(); break;
            case IROp::FPSingleToFixedS64:
            case IROp::FPHalfToFixedS64:
                fb_.I64TruncSatF32S(); break;
            case IROp::FPSingleToFixedU64:
            case IROp::FPHalfToFixedU64:
                fb_.I64TruncSatF32U(); break;
            case IROp::FPDoubleToFixedS16:
            case IROp::FPDoubleToFixedS32:
                fb_.I32TruncSatF64S(); break;
            case IROp::FPDoubleToFixedU16:
            case IROp::FPDoubleToFixedU32:
                fb_.I32TruncSatF64U(); break;
            case IROp::FPDoubleToFixedS64:
                fb_.I64TruncSatF64S(); break;
            case IROp::FPDoubleToFixedU64:
                fb_.I64TruncSatF64U(); break;
            default: break;
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Fixed / Integer -> Float conversions
        case IROp::FPFixedS16ToSingle:
        case IROp::FPFixedU16ToSingle:
        case IROp::FPFixedS32ToSingle:
        case IROp::FPFixedU32ToSingle:
        case IROp::FPFixedS64ToSingle:
        case IROp::FPFixedU64ToSingle:
        case IROp::FPFixedS16ToDouble:
        case IROp::FPFixedU16ToDouble:
        case IROp::FPFixedS32ToDouble:
        case IROp::FPFixedU32ToDouble:
        case IROp::FPFixedS64ToDouble:
        case IROp::FPFixedU64ToDouble: {
            const u8 fbits = inst.GetArg(1).GetU8();
            const bool to_f64 = (op == IROp::FPFixedS16ToDouble || op == IROp::FPFixedU16ToDouble ||
                                 op == IROp::FPFixedS32ToDouble || op == IROp::FPFixedU32ToDouble ||
                                 op == IROp::FPFixedS64ToDouble || op == IROp::FPFixedU64ToDouble);
            switch (op) {
            case IROp::FPFixedS16ToSingle: EmitValI32(inst.GetArg(0)); fb_.I32Extend16S(); fb_.F32ConvertI32S(); break;
            case IROp::FPFixedU16ToSingle: EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFFFu); fb_.I32And(); fb_.F32ConvertI32U(); break;
            case IROp::FPFixedS32ToSingle: EmitValI32(inst.GetArg(0)); fb_.F32ConvertI32S(); break;
            case IROp::FPFixedU32ToSingle: EmitValI32(inst.GetArg(0)); fb_.F32ConvertI32U(); break;
            case IROp::FPFixedS64ToSingle: EmitValI64(inst.GetArg(0)); fb_.F32ConvertI64S(); break;
            case IROp::FPFixedU64ToSingle: EmitValI64(inst.GetArg(0)); fb_.F32ConvertI64U(); break;
            case IROp::FPFixedS16ToDouble: EmitValI32(inst.GetArg(0)); fb_.I32Extend16S(); fb_.F64ConvertI32S(); break;
            case IROp::FPFixedU16ToDouble: EmitValI32(inst.GetArg(0)); fb_.I32ConstU(0xFFFFu); fb_.I32And(); fb_.F64ConvertI32U(); break;
            case IROp::FPFixedS32ToDouble: EmitValI32(inst.GetArg(0)); fb_.F64ConvertI32S(); break;
            case IROp::FPFixedU32ToDouble: EmitValI32(inst.GetArg(0)); fb_.F64ConvertI32U(); break;
            case IROp::FPFixedS64ToDouble: EmitValI64(inst.GetArg(0)); fb_.F64ConvertI64S(); break;
            case IROp::FPFixedU64ToDouble: EmitValI64(inst.GetArg(0)); fb_.F64ConvertI64U(); break;
            default: break;
            }
            if (fbits > 0) {
                if (to_f64) {
                    fb_.F64Const(std::ldexp(1.0, -static_cast<int>(fbits)));
                    fb_.F64Mul();
                } else {
                    fb_.F32Const(std::ldexp(1.0f, -static_cast<int>(fbits)));
                    fb_.F32Mul();
                }
            }
            if (to_f64) fb_.I64ReinterpretF64(); else fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Recip / RSqrt scalar -> FpHelper (or fast inline for RecipStepFused / RSqrtStepFused!)
        case IROp::FPRecipEstimate32:
            EmitFpHelperCall(FpHelperOp::F32RecipEstimate, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), false);
            break;
        case IROp::FPRecipEstimate64:
            EmitFpHelperCall(FpHelperOp::F64RecipEstimate, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), true);
            break;
        case IROp::FPRecipStepFused32:
            // 2.0 - a * b
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            fb_.F32Const(2.0f); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(SimdOp::F32x4RelaxedNmadd);
            fb_.SimdLane(SimdOp::F32x4ExtractLane, 0);
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::FPRecipStepFused64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            fb_.F64Const(2.0); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(SimdOp::F64x2RelaxedNmadd);
            fb_.SimdLane(SimdOp::F64x2ExtractLane, 0);
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::FPRSqrtEstimate32:
            EmitFpHelperCall(FpHelperOp::F32RSqrtEstimate, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), false);
            break;
        case IROp::FPRSqrtEstimate64:
            EmitFpHelperCall(FpHelperOp::F64RSqrtEstimate, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), true);
            break;
        case IROp::FPRSqrtStepFused32:
            // (3.0 - a * b) * 0.5
            EmitValI32(inst.GetArg(0)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            EmitValI32(inst.GetArg(1)); fb_.F32ReinterpretI32(); fb_.Simd(SimdOp::F32x4Splat);
            fb_.F32Const(3.0f); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(SimdOp::F32x4RelaxedNmadd);
            fb_.SimdLane(SimdOp::F32x4ExtractLane, 0);
            fb_.F32Const(0.5f); fb_.F32Mul();
            fb_.I32ReinterpretF32();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::FPRSqrtStepFused64:
            EmitValI64(inst.GetArg(0)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            EmitValI64(inst.GetArg(1)); fb_.F64ReinterpretI64(); fb_.Simd(SimdOp::F64x2Splat);
            fb_.F64Const(3.0); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(SimdOp::F64x2RelaxedNmadd);
            fb_.SimdLane(SimdOp::F64x2ExtractLane, 0);
            fb_.F64Const(0.5); fb_.F64Mul();
            fb_.I64ReinterpretF64();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::FPRecipExponent32:
            EmitFpHelperCall(FpHelperOp::F32RecipExponent, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), false);
            break;
        case IROp::FPRecipExponent64:
            EmitFpHelperCall(FpHelperOp::F64RecipExponent, 0, inst.GetArg(0), IRValue{}, IRValue{}, GetOrAllocLocal(&inst), true);
            break;

        // =====================================================================
        // NEON SIMD128 Integer & Permute Operations (Native WASM v128!)
        // =====================================================================
        case IROp::ZeroVector:
            fb_.V128ConstZero();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorZeroUpper:
            EmitValV128(inst.GetArg(0));
            fb_.I64Const(0);
            fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorGetElement8:
            EmitValV128(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I8x16ExtractLaneU, inst.GetArg(1).GetU8() & 15u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorGetElement16:
            EmitValV128(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I16x8ExtractLaneU, inst.GetArg(1).GetU8() & 7u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorGetElement32:
            EmitValV128(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I32x4ExtractLane, inst.GetArg(1).GetU8() & 3u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorGetElement64:
            EmitValV128(inst.GetArg(0));
            fb_.SimdLane(SimdOp::I64x2ExtractLane, inst.GetArg(1).GetU8() & 1u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorSetElement8:
            EmitValV128(inst.GetArg(0)); EmitValI32(inst.GetArg(2));
            fb_.SimdLane(SimdOp::I8x16ReplaceLane, inst.GetArg(1).GetU8() & 15u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorSetElement16:
            EmitValV128(inst.GetArg(0)); EmitValI32(inst.GetArg(2));
            fb_.SimdLane(SimdOp::I16x8ReplaceLane, inst.GetArg(1).GetU8() & 7u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorSetElement32:
            EmitValV128(inst.GetArg(0)); EmitValI32(inst.GetArg(2));
            fb_.SimdLane(SimdOp::I32x4ReplaceLane, inst.GetArg(1).GetU8() & 3u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorSetElement64:
            EmitValV128(inst.GetArg(0)); EmitValI64(inst.GetArg(2));
            fb_.SimdLane(SimdOp::I64x2ReplaceLane, inst.GetArg(1).GetU8() & 1u);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorBroadcast8:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I8x16Splat); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorBroadcast16:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8Splat); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorBroadcast32:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4Splat); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorBroadcast64:
            EmitValI64(inst.GetArg(0)); fb_.Simd(SimdOp::I64x2Splat); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorBroadcastLower8:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I8x16Splat);
            fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorBroadcastLower16:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8Splat);
            fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorBroadcastLower32:
            EmitValI32(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4Splat);
            fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorBroadcastElement8:
        case IROp::VectorBroadcastElement16:
        case IROp::VectorBroadcastElement32:
        case IROp::VectorBroadcastElement64:
        case IROp::VectorBroadcastElementLower8:
        case IROp::VectorBroadcastElementLower16:
        case IROp::VectorBroadcastElementLower32: {
            const bool lower = (op == IROp::VectorBroadcastElementLower8 ||
                                op == IROp::VectorBroadcastElementLower16 ||
                                op == IROp::VectorBroadcastElementLower32);
            const u32 eb = (op == IROp::VectorBroadcastElement8 || op == IROp::VectorBroadcastElementLower8) ? 1
                         : (op == IROp::VectorBroadcastElement16 || op == IROp::VectorBroadcastElementLower16) ? 2
                         : (op == IROp::VectorBroadcastElement32 || op == IROp::VectorBroadcastElementLower32) ? 4 : 8;
            const u8 idx = inst.GetArg(1).GetU8();
            std::array<u8, 16> s{};
            for (u32 i = 0; i < 16; ++i) {
                s[i] = static_cast<u8>((idx * eb + (i % eb)) & 15u);
            }
            EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle(s);
            if (lower) {
                fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Bitwise
        case IROp::VectorAnd:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::V128And);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAndNot:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::V128AndNot);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorOr:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::V128Or);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorEor:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::V128Xor);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorNot:
            EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::V128Not);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        // Vector Integer Arithmetic (Add / Sub / Abs / Mul / Eq / Gt / Min / Max / Sat)
        case IROp::VectorAdd8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAdd16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAdd32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAdd64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorSub8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSub16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSub32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSub64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorAbs8:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I8x16Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAbs16: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAbs32: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorAbs64: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I64x2Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorMultiply8: {
            // Multiply 16x i8 via extmul_low + extmul_high + shuffle even bytes
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::I16x8ExtMulLowI8x16U);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::I16x8ExtMulHighI8x16U);
            fb_.I8x16Shuffle({0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorMultiply16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8Mul); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMultiply32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4Mul); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMultiply64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2Mul); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorEqual8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorEqual16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorEqual32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorEqual64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorEqual128:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2Eq);
            fb_.LocalTee(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle({8,9,10,11,12,13,14,15, 0,1,2,3,4,5,6,7});
            fb_.Simd(SimdOp::V128And);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorGreaterS8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16GtS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorGreaterS16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8GtS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorGreaterS32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4GtS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorGreaterS64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I64x2GtS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorMaxS8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16MaxS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMaxS16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8MaxS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMaxS32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4MaxS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMaxU8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16MaxU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMaxU16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8MaxU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMaxU32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4MaxU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinS8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16MinS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinS16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8MinS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinS32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4MinS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinU8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16MinU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinU16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8MinU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorMinU32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I32x4MinU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorMaxS64:
        case IROp::VectorMinS64:
        case IROp::VectorMaxU64:
        case IROp::VectorMinU64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            const bool is_max = (op == IROp::VectorMaxS64 || op == IROp::VectorMaxU64);
            const bool is_u = (op == IROp::VectorMaxU64 || op == IROp::VectorMinU64);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_b_);
            if (is_u) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.V128ConstU64(0x8000000000000000ULL, 0x8000000000000000ULL); fb_.Simd(SimdOp::V128Xor);
                fb_.LocalGet(loc_tmpv128_b_); fb_.V128ConstU64(0x8000000000000000ULL, 0x8000000000000000ULL); fb_.Simd(SimdOp::V128Xor);
            } else {
                fb_.LocalGet(loc_tmpv128_a_);
                fb_.LocalGet(loc_tmpv128_b_);
            }
            fb_.Simd(is_max ? SimdOp::I64x2GtS : SimdOp::I64x2LtS);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Immediate Shifts
        case IROp::VectorLogicalShiftLeft8:
        case IROp::VectorLogicalShiftLeft16:
        case IROp::VectorLogicalShiftLeft32:
        case IROp::VectorLogicalShiftLeft64:
        case IROp::VectorLogicalShiftRight8:
        case IROp::VectorLogicalShiftRight16:
        case IROp::VectorLogicalShiftRight32:
        case IROp::VectorLogicalShiftRight64:
        case IROp::VectorArithmeticShiftRight8:
        case IROp::VectorArithmeticShiftRight16:
        case IROp::VectorArithmeticShiftRight32:
        case IROp::VectorArithmeticShiftRight64: {
            const u32 width =
                (op == IROp::VectorLogicalShiftLeft8  || op == IROp::VectorLogicalShiftRight8  || op == IROp::VectorArithmeticShiftRight8)  ? 8 :
                (op == IROp::VectorLogicalShiftLeft16 || op == IROp::VectorLogicalShiftRight16 || op == IROp::VectorArithmeticShiftRight16) ? 16 :
                (op == IROp::VectorLogicalShiftLeft32 || op == IROp::VectorLogicalShiftRight32 || op == IROp::VectorArithmeticShiftRight32) ? 32 : 64;
            const bool is_asr = (op == IROp::VectorArithmeticShiftRight8 || op == IROp::VectorArithmeticShiftRight16 ||
                                 op == IROp::VectorArithmeticShiftRight32 || op == IROp::VectorArithmeticShiftRight64);
            const u8 s = inst.GetArg(1).GetU8();
            if (!is_asr && s >= width) {
                fb_.V128ConstZero();
            } else {
                const u8 eff_s = is_asr ? std::min<u8>(s, static_cast<u8>(width - 1)) : s;
                EmitValV128(inst.GetArg(0));
                if (eff_s > 0) {
                    fb_.I32ConstU(eff_s);
                    SimdOp sop = SimdOp::I32x4Shl;
                    switch (op) {
                    case IROp::VectorLogicalShiftLeft8:   sop = SimdOp::I8x16Shl; break;
                    case IROp::VectorLogicalShiftLeft16:  sop = SimdOp::I16x8Shl; break;
                    case IROp::VectorLogicalShiftLeft32:  sop = SimdOp::I32x4Shl; break;
                    case IROp::VectorLogicalShiftLeft64:  sop = SimdOp::I64x2Shl; break;
                    case IROp::VectorLogicalShiftRight8:  sop = SimdOp::I8x16ShrU; break;
                    case IROp::VectorLogicalShiftRight16: sop = SimdOp::I16x8ShrU; break;
                    case IROp::VectorLogicalShiftRight32: sop = SimdOp::I32x4ShrU; break;
                    case IROp::VectorLogicalShiftRight64: sop = SimdOp::I64x2ShrU; break;
                    case IROp::VectorArithmeticShiftRight8:  sop = SimdOp::I8x16ShrS; break;
                    case IROp::VectorArithmeticShiftRight16: sop = SimdOp::I16x8ShrS; break;
                    case IROp::VectorArithmeticShiftRight32: sop = SimdOp::I32x4ShrS; break;
                    case IROp::VectorArithmeticShiftRight64: sop = SimdOp::I64x2ShrS; break;
                    default: break;
                    }
                    fb_.Simd(sop);
                }
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Variable Per-Lane Shifts (USHL / SSHL)
        case IROp::VectorLogicalVShift8:
        case IROp::VectorLogicalVShift16:
        case IROp::VectorLogicalVShift32:
        case IROp::VectorLogicalVShift64:
        case IROp::VectorArithmeticVShift8:
        case IROp::VectorArithmeticVShift16:
        case IROp::VectorArithmeticVShift32:
        case IROp::VectorArithmeticVShift64: {
            const bool is_arith = (op >= IROp::VectorArithmeticVShift8 && op <= IROp::VectorArithmeticVShift64);
            const u32 width =
                (op == IROp::VectorLogicalVShift8  || op == IROp::VectorArithmeticVShift8)  ? 8 :
                (op == IROp::VectorLogicalVShift16 || op == IROp::VectorArithmeticVShift16) ? 16 :
                (op == IROp::VectorLogicalVShift32 || op == IROp::VectorArithmeticVShift32) ? 32 : 64;
            const u32 lanes = 128 / width;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.V128ConstZero(); fb_.LocalSet(loc_tmpv128_c_);

            for (u32 l = 0; l < lanes; ++l) {
                // shift amount is signed 8-bit integer in lowest byte of lane l
                fb_.LocalGet(loc_tmpv128_b_);
                fb_.SimdLane(SimdOp::I8x16ExtractLaneS, static_cast<u8>(l * (width / 8)));
                fb_.LocalSet(loc_tmp32_b_);  // signed shift in [-128, 127]

                fb_.LocalGet(loc_tmpv128_c_);
                if (width == 64) {
                    fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, static_cast<u8>(l));
                    fb_.LocalSet(loc_tmp64_a_);
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(0); fb_.I32GeS();
                    PushIf(BlockType::I64);
                        fb_.I64Const(0);
                        fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64Shl();
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(64); fb_.I32GeS();
                        fb_.Select();
                    PushElse();
                        fb_.I32Const(0); fb_.LocalGet(loc_tmp32_b_); fb_.I32Sub(); fb_.LocalSet(loc_tmp32_c_);
                        if (is_arith) {
                            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(63); fb_.I64ShrS();
                            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_c_); fb_.I64ExtendI32U(); fb_.I64ShrS();
                            fb_.LocalGet(loc_tmp32_c_); fb_.I32Const(64); fb_.I32GeS();
                            fb_.Select();
                        } else {
                            fb_.I64Const(0);
                            fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_c_); fb_.I64ExtendI32U(); fb_.I64ShrU();
                            fb_.LocalGet(loc_tmp32_c_); fb_.I32Const(64); fb_.I32GeS();
                            fb_.Select();
                        }
                    PopEnd();
                    fb_.SimdLane(SimdOp::I64x2ReplaceLane, static_cast<u8>(l));
                } else {
                    const SimdOp ext_op = (width == 8)  ? (is_arith ? SimdOp::I8x16ExtractLaneS : SimdOp::I8x16ExtractLaneU)
                                        : (width == 16) ? (is_arith ? SimdOp::I16x8ExtractLaneS : SimdOp::I16x8ExtractLaneU)
                                                        : SimdOp::I32x4ExtractLane;
                    const SimdOp rep_op = (width == 8)  ? SimdOp::I8x16ReplaceLane
                                        : (width == 16) ? SimdOp::I16x8ReplaceLane
                                                        : SimdOp::I32x4ReplaceLane;
                    fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(ext_op, static_cast<u8>(l));
                    fb_.LocalSet(loc_tmp32_a_);
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(0); fb_.I32GeS();
                    PushIf(BlockType::I32);
                        fb_.I32Const(0);
                        fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I32Shl();
                        fb_.LocalGet(loc_tmp32_b_); fb_.I32ConstU(width); fb_.I32GeS();
                        fb_.Select();
                    PushElse();
                        fb_.I32Const(0); fb_.LocalGet(loc_tmp32_b_); fb_.I32Sub(); fb_.LocalSet(loc_tmp32_c_);
                        if (is_arith) {
                            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(31); fb_.I32ShrS();
                            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_c_); fb_.I32ShrS();
                            fb_.LocalGet(loc_tmp32_c_); fb_.I32ConstU(width); fb_.I32GeS();
                            fb_.Select();
                        } else {
                            fb_.I32Const(0);
                            fb_.LocalGet(loc_tmp32_a_); fb_.LocalGet(loc_tmp32_c_); fb_.I32ShrU();
                            fb_.LocalGet(loc_tmp32_c_); fb_.I32ConstU(width); fb_.I32GeS();
                            fb_.Select();
                        }
                    PopEnd();
                    fb_.SimdLane(rep_op, static_cast<u8>(l));
                }
                fb_.LocalSet(loc_tmpv128_c_);
            }
            fb_.LocalGet(loc_tmpv128_c_);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Sign / Zero Extend & Narrow
        case IROp::VectorSignExtend8:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8ExtendLowI8x16S); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignExtend16: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4ExtendLowI16x8S); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignExtend32: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I64x2ExtendLowI32x4S); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignExtend64: EmitValV128(inst.GetArg(0)); fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorZeroExtend8:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8ExtendLowI8x16U); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorZeroExtend16: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4ExtendLowI16x8U); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorZeroExtend32: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I64x2ExtendLowI32x4U); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorZeroExtend64: EmitValV128(inst.GetArg(0)); fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorNarrow16:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero();
            fb_.I8x16Shuffle({0, 2, 4, 6, 8, 10, 12, 14, 16, 16, 16, 16, 16, 16, 16, 16});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorNarrow32:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero();
            fb_.I8x16Shuffle({0, 1, 4, 5, 8, 9, 12, 13, 16, 16, 16, 16, 16, 16, 16, 16});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorNarrow64:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero();
            fb_.I8x16Shuffle({0, 1, 2, 3, 8, 9, 10, 11, 16, 16, 16, 16, 16, 16, 16, 16});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // Vector Saturated Add/Sub/Narrow/Abs/Neg/DoublingMulHigh/ShiftLeft
        case IROp::VectorSignedSaturatedAdd8:    EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16AddSatS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedAdd16:   EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8AddSatS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedSub8:    EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16SubSatS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedSub16:   EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8SubSatS); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorUnsignedSaturatedAdd8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16AddSatU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorUnsignedSaturatedAdd16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8AddSatU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorUnsignedSaturatedSub8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16SubSatU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorUnsignedSaturatedSub16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8SubSatU); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorSignedSaturatedAdd32:
        case IROp::VectorSignedSaturatedSub32: {
            const bool is_sub = (op == IROp::VectorSignedSaturatedSub32);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(is_sub ? SimdOp::I32x4Sub : SimdOp::I32x4Add);
            fb_.LocalSet(loc_tmpv128_c_);
            // sat = (a >>s 31) ^ 0x7FFFFFFF (0x7FFFFFFF if a >= 0, 0x80000000 if a < 0)
            fb_.LocalGet(loc_tmpv128_a_); fb_.I32Const(31); fb_.Simd(SimdOp::I32x4ShrS);
            fb_.I32Const(0x7FFFFFFF); fb_.Simd(SimdOp::I32x4Splat);
            fb_.Simd(SimdOp::V128Xor);
            // res_nosat = sum/diff
            fb_.LocalGet(loc_tmpv128_c_);
            // ovf_mask = ((is_sub ? (a ^ b) : ~(a ^ b)) & (a ^ res)) >>s 31
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::V128Xor);
            if (!is_sub) fb_.Simd(SimdOp::V128Not);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_c_); fb_.Simd(SimdOp::V128Xor);
            fb_.Simd(SimdOp::V128And);
            fb_.I32Const(31); fb_.Simd(SimdOp::I32x4ShrS);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorUnsignedSaturatedAdd32: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::I32x4Add);
            fb_.LocalTee(loc_tmpv128_c_);
            fb_.LocalGet(loc_tmpv128_c_); fb_.LocalGet(loc_tmpv128_a_); fb_.Simd(SimdOp::I32x4LtU);
            fb_.Simd(SimdOp::V128Or);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorUnsignedSaturatedSub32: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::I32x4Sub);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::I32x4GeU);
            fb_.Simd(SimdOp::V128And);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorSignedSaturatedAdd64:
        case IROp::VectorSignedSaturatedSub64: {
            const bool is_sub = (op == IROp::VectorSignedSaturatedSub64);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmpv128_b_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_b_);
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_);
                if (is_sub) fb_.I64Sub(); else fb_.I64Add();
                fb_.LocalSet(loc_tmp64_c_);
                // sat = (a >>s 63) ^ 0x7FFFFFFFFFFFFFFF
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(63); fb_.I64ShrS();
                fb_.I64ConstU(0x7FFFFFFFFFFFFFFFULL); fb_.I64Xor();
                fb_.LocalGet(loc_tmp64_c_);
                // ovf = ((is_sub ? (a ^ b) : ~(a ^ b)) & (a ^ res)) <s 0
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Xor();
                if (!is_sub) { fb_.I64Const(-1); fb_.I64Xor(); }
                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_c_); fb_.I64Xor();
                fb_.I64And(); fb_.I64Const(0); fb_.I64LtS();
                fb_.Select();
                fb_.SimdLane(SimdOp::I64x2ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorUnsignedSaturatedAdd64:
        case IROp::VectorUnsignedSaturatedSub64: {
            const bool is_sub = (op == IROp::VectorUnsignedSaturatedSub64);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmpv128_b_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_b_);
                if (is_sub) {
                    fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Sub();
                    fb_.I64Const(0);
                    fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64GeU();
                    fb_.Select();
                } else {
                    fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp64_b_); fb_.I64Add(); fb_.LocalSet(loc_tmp64_c_);
                    fb_.I64Const(-1);
                    fb_.LocalGet(loc_tmp64_c_);
                    fb_.LocalGet(loc_tmp64_c_); fb_.LocalGet(loc_tmp64_a_); fb_.I64LtU();
                    fb_.Select();
                }
                fb_.SimdLane(SimdOp::I64x2ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedSaturatedNarrowToSigned16:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero(); fb_.Simd(SimdOp::I8x16NarrowI16x8S);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNarrowToSigned32:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero(); fb_.Simd(SimdOp::I16x8NarrowI32x4S);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNarrowToSigned64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_a_);
                fb_.I64Const(0x7FFFFFFFLL);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0x7FFFFFFFLL); fb_.I64GtS();
                fb_.Select();
                fb_.LocalSet(loc_tmp64_a_);
                fb_.I64Const(-0x80000000LL);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(-0x80000000LL); fb_.I64LtS();
                fb_.Select();
                fb_.I32WrapI64();
                fb_.SimdLane(SimdOp::I32x4ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorSignedSaturatedNarrowToUnsigned16:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero(); fb_.Simd(SimdOp::I8x16NarrowI16x8U);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNarrowToUnsigned32:
            EmitValV128(inst.GetArg(0)); fb_.V128ConstZero(); fb_.Simd(SimdOp::I16x8NarrowI32x4U);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNarrowToUnsigned64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_a_);
                fb_.I64Const(0);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                fb_.Select();
                fb_.LocalSet(loc_tmp64_a_);
                fb_.I64ConstU(0xFFFFFFFFULL);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64ConstU(0xFFFFFFFFULL); fb_.I64GtS();
                fb_.Select();
                fb_.I32WrapI64();
                fb_.SimdLane(SimdOp::I32x4ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorUnsignedSaturatedNarrow16:
            EmitValV128(inst.GetArg(0));
            fb_.I32Const(0xFF); fb_.Simd(SimdOp::I16x8Splat);
            fb_.Simd(SimdOp::I16x8MinU);
            fb_.V128ConstZero();
            fb_.I8x16Shuffle({0, 2, 4, 6, 8, 10, 12, 14, 16, 16, 16, 16, 16, 16, 16, 16});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorUnsignedSaturatedNarrow32:
            EmitValV128(inst.GetArg(0));
            fb_.I32Const(0xFFFF); fb_.Simd(SimdOp::I32x4Splat);
            fb_.Simd(SimdOp::I32x4MinU);
            fb_.V128ConstZero();
            fb_.I8x16Shuffle({0, 1, 4, 5, 8, 9, 12, 13, 16, 16, 16, 16, 16, 16, 16, 16});
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorUnsignedSaturatedNarrow64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l); fb_.LocalSet(loc_tmp64_a_);
                fb_.I64ConstU(0xFFFFFFFFULL);
                fb_.LocalGet(loc_tmp64_a_);
                fb_.LocalGet(loc_tmp64_a_); fb_.I64ConstU(0xFFFFFFFFULL); fb_.I64GtU();
                fb_.Select();
                fb_.I32WrapI64();
                fb_.SimdLane(SimdOp::I32x4ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedSaturatedDoublingMultiplyHighRounding16:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1));
            fb_.Simd(SimdOp::I16x8Q15MulrSatS);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        case IROp::VectorSignedSaturatedDoublingMultiplyHigh16: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(SimdOp::I32x4ExtMulLowI16x8S);
            fb_.I32Const(15); fb_.Simd(SimdOp::I32x4ShrS);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(SimdOp::I32x4ExtMulHighI16x8S);
            fb_.I32Const(15); fb_.Simd(SimdOp::I32x4ShrS);
            fb_.Simd(SimdOp::I16x8NarrowI32x4S);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::VectorSignedSaturatedDoublingMultiplyHigh32:
        case IROp::VectorSignedSaturatedDoublingMultiplyHighRounding32: {
            const bool rounding = (op == IROp::VectorSignedSaturatedDoublingMultiplyHighRounding32);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            // hi = ((i64)a_hi * (i64)b_hi + (rounding ? 2^30 : 0)) >>s 31
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(SimdOp::I64x2ExtMulHighI32x4S);
            if (rounding) { fb_.I64Const(0x40000000LL); fb_.Simd(SimdOp::I64x2Splat); fb_.Simd(SimdOp::I64x2Add); }
            fb_.I32Const(31); fb_.Simd(SimdOp::I64x2ShrS);
            fb_.LocalSet(loc_tmpv128_c_);
            // bitselect(INT32_MAX, pack(lo, hi), a == INT32_MIN && b == INT32_MIN)
            fb_.I32Const(0x7FFFFFFF); fb_.Simd(SimdOp::I32x4Splat);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(SimdOp::I64x2ExtMulLowI32x4S);
            if (rounding) { fb_.I64Const(0x40000000LL); fb_.Simd(SimdOp::I64x2Splat); fb_.Simd(SimdOp::I64x2Add); }
            fb_.I32Const(31); fb_.Simd(SimdOp::I64x2ShrS);
            fb_.LocalGet(loc_tmpv128_c_);
            fb_.I8x16Shuffle({0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27});
            fb_.LocalGet(loc_tmpv128_a_); fb_.I32ConstU(0x80000000u); fb_.Simd(SimdOp::I32x4Splat); fb_.Simd(SimdOp::I32x4Eq);
            fb_.LocalGet(loc_tmpv128_b_); fb_.I32ConstU(0x80000000u); fb_.Simd(SimdOp::I32x4Splat); fb_.Simd(SimdOp::I32x4Eq);
            fb_.Simd(SimdOp::V128And);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedSaturatedShiftLeft8:
        case IROp::VectorSignedSaturatedShiftLeft16:
        case IROp::VectorSignedSaturatedShiftLeft32:
        case IROp::VectorSignedSaturatedShiftLeft64: {
            const u32 esize = (op == IROp::VectorSignedSaturatedShiftLeft8) ? 8
                            : (op == IROp::VectorSignedSaturatedShiftLeft16) ? 16
                            : (op == IROp::VectorSignedSaturatedShiftLeft32) ? 32 : 64;
            const u32 lanes = 128 / esize;
            const i64 min_e = (esize == 64) ? INT64_MIN : -(1LL << (esize - 1));
            const i64 max_e = (esize == 64) ? INT64_MAX : ((1LL << (esize - 1)) - 1);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < lanes; ++l) {
                fb_.LocalGet(loc_tmpv128_a_);
                if (esize == 8)       { fb_.SimdLane(SimdOp::I8x16ExtractLaneS, l); fb_.I64ExtendI32S(); }
                else if (esize == 16) { fb_.SimdLane(SimdOp::I16x8ExtractLaneS, l); fb_.I64ExtendI32S(); }
                else if (esize == 32) { fb_.SimdLane(SimdOp::I32x4ExtractLane, l);  fb_.I64ExtendI32S(); }
                else                  { fb_.SimdLane(SimdOp::I64x2ExtractLane, l); }
                fb_.LocalSet(loc_tmp64_a_);

                // Extract signed 8-bit shift count from low byte of lane l of b
                fb_.LocalGet(loc_tmpv128_b_);
                fb_.SimdLane(SimdOp::I8x16ExtractLaneS, static_cast<u8>(l * (esize / 8)));
                fb_.LocalSet(loc_tmp32_a_);

                fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(0); fb_.I32LtS();
                PushIf(BlockType::I64);
                    // Right arithmetic shift by (-shift)
                    fb_.I32Const(0); fb_.LocalGet(loc_tmp32_a_); fb_.I32Sub(); fb_.LocalSet(loc_tmp32_b_);
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(static_cast<i32>(esize)); fb_.I32GeS();
                    PushIf(BlockType::I64);
                        fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(63); fb_.I64ShrS();
                    PushElse();
                        fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64ShrS();
                    PopEnd();
                PushElse();
                    // Left saturating shift by shift >= 0
                    fb_.LocalGet(loc_tmp64_a_); fb_.I64Eqz();
                    PushIf(BlockType::I64);
                        fb_.I64Const(0);
                    PushElse();
                        fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(static_cast<i32>(esize)); fb_.I32GeS();
                        PushIf(BlockType::I64);
                            fb_.I64Const(min_e); fb_.I64Const(max_e);
                            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                            fb_.Select();
                        PushElse();
                            if (esize < 64) {
                                // Fits in i64 with zero overflow: clamp (v << shift) to [min_e, max_e]
                                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64Shl();
                                fb_.LocalSet(loc_tmp64_b_);
                                fb_.I64Const(max_e); fb_.LocalGet(loc_tmp64_b_);
                                fb_.LocalGet(loc_tmp64_b_); fb_.I64Const(max_e); fb_.I64GtS();
                                fb_.Select();
                                fb_.LocalSet(loc_tmp64_b_);
                                fb_.I64Const(min_e); fb_.LocalGet(loc_tmp64_b_);
                                fb_.LocalGet(loc_tmp64_b_); fb_.I64Const(min_e); fb_.I64LtS();
                                fb_.Select();
                            } else {
                                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64Shl();
                                fb_.LocalSet(loc_tmp64_b_);
                                // Saturated iff (shifted >>s shift) != v
                                fb_.I64Const(min_e); fb_.I64Const(max_e);
                                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                                fb_.Select();
                                fb_.LocalGet(loc_tmp64_b_);
                                fb_.LocalGet(loc_tmp64_b_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64ShrS();
                                fb_.LocalGet(loc_tmp64_a_); fb_.I64Ne();
                                fb_.Select();
                            }
                        PopEnd();
                    PopEnd();
                PopEnd();

                if (esize == 8)       { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I8x16ReplaceLane, l); }
                else if (esize == 16) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I16x8ReplaceLane, l); }
                else if (esize == 32) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I32x4ReplaceLane, l); }
                else                  { fb_.SimdLane(SimdOp::I64x2ReplaceLane, l); }
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorUnsignedSaturatedShiftLeft8:
        case IROp::VectorUnsignedSaturatedShiftLeft16:
        case IROp::VectorUnsignedSaturatedShiftLeft32:
        case IROp::VectorUnsignedSaturatedShiftLeft64: {
            const u32 esize = (op == IROp::VectorUnsignedSaturatedShiftLeft8) ? 8
                            : (op == IROp::VectorUnsignedSaturatedShiftLeft16) ? 16
                            : (op == IROp::VectorUnsignedSaturatedShiftLeft32) ? 32 : 64;
            const u32 lanes = 128 / esize;
            const u64 umax_e = (esize == 64) ? UINT64_MAX : ((1ULL << esize) - 1ULL);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < lanes; ++l) {
                fb_.LocalGet(loc_tmpv128_a_);
                if (esize == 8)       { fb_.SimdLane(SimdOp::I8x16ExtractLaneU, l); fb_.I64ExtendI32U(); }
                else if (esize == 16) { fb_.SimdLane(SimdOp::I16x8ExtractLaneU, l); fb_.I64ExtendI32U(); }
                else if (esize == 32) { fb_.SimdLane(SimdOp::I32x4ExtractLane, l);  fb_.I64ExtendI32U(); }
                else                  { fb_.SimdLane(SimdOp::I64x2ExtractLane, l); }
                fb_.LocalSet(loc_tmp64_a_);

                fb_.LocalGet(loc_tmpv128_b_);
                fb_.SimdLane(SimdOp::I8x16ExtractLaneS, static_cast<u8>(l * (esize / 8)));
                fb_.LocalSet(loc_tmp32_a_);

                fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(0); fb_.I32LtS();
                PushIf(BlockType::I64);
                    fb_.I32Const(0); fb_.LocalGet(loc_tmp32_a_); fb_.I32Sub(); fb_.LocalSet(loc_tmp32_b_);
                    fb_.LocalGet(loc_tmp32_b_); fb_.I32Const(static_cast<i32>(esize)); fb_.I32GeS();
                    PushIf(BlockType::I64);
                        fb_.I64Const(0);
                    PushElse();
                        fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_b_); fb_.I64ExtendI32U(); fb_.I64ShrU();
                    PopEnd();
                PushElse();
                    fb_.LocalGet(loc_tmp64_a_); fb_.I64Eqz();
                    PushIf(BlockType::I64);
                        fb_.I64Const(0);
                    PushElse();
                        fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(static_cast<i32>(esize)); fb_.I32GeS();
                        PushIf(BlockType::I64);
                            fb_.I64ConstU(umax_e);
                        PushElse();
                            if (esize < 64) {
                                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64Shl();
                                fb_.LocalSet(loc_tmp64_b_);
                                fb_.I64ConstU(umax_e); fb_.LocalGet(loc_tmp64_b_);
                                fb_.LocalGet(loc_tmp64_b_); fb_.I64ConstU(umax_e); fb_.I64GtU();
                                fb_.Select();
                            } else {
                                fb_.LocalGet(loc_tmp64_a_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64Shl();
                                fb_.LocalSet(loc_tmp64_b_);
                                fb_.I64ConstU(umax_e); fb_.LocalGet(loc_tmp64_b_);
                                fb_.LocalGet(loc_tmp64_b_); fb_.LocalGet(loc_tmp32_a_); fb_.I64ExtendI32U(); fb_.I64ShrU();
                                fb_.LocalGet(loc_tmp64_a_); fb_.I64Ne();
                                fb_.Select();
                            }
                        PopEnd();
                    PopEnd();
                PopEnd();

                if (esize == 8)       { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I8x16ReplaceLane, l); }
                else if (esize == 16) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I16x8ReplaceLane, l); }
                else if (esize == 32) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I32x4ReplaceLane, l); }
                else                  { fb_.SimdLane(SimdOp::I64x2ReplaceLane, l); }
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedSaturatedShiftLeftUnsigned8:
        case IROp::VectorSignedSaturatedShiftLeftUnsigned16:
        case IROp::VectorSignedSaturatedShiftLeftUnsigned32:
        case IROp::VectorSignedSaturatedShiftLeftUnsigned64: {
            const u32 esize = (op == IROp::VectorSignedSaturatedShiftLeftUnsigned8) ? 8
                            : (op == IROp::VectorSignedSaturatedShiftLeftUnsigned16) ? 16
                            : (op == IROp::VectorSignedSaturatedShiftLeftUnsigned32) ? 32 : 64;
            const u32 lanes = 128 / esize;
            const u64 umax_e = (esize == 64) ? UINT64_MAX : ((1ULL << esize) - 1ULL);
            const u8 shift = inst.GetArg(1).GetU8();
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < lanes; ++l) {
                fb_.LocalGet(loc_tmpv128_a_);
                if (esize == 8)       { fb_.SimdLane(SimdOp::I8x16ExtractLaneS, l); fb_.I64ExtendI32S(); }
                else if (esize == 16) { fb_.SimdLane(SimdOp::I16x8ExtractLaneS, l); fb_.I64ExtendI32S(); }
                else if (esize == 32) { fb_.SimdLane(SimdOp::I32x4ExtractLane, l);  fb_.I64ExtendI32S(); }
                else                  { fb_.SimdLane(SimdOp::I64x2ExtractLane, l); }
                fb_.LocalSet(loc_tmp64_a_);

                fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0); fb_.I64LtS();
                PushIf(BlockType::I64);
                    fb_.I64Const(0);
                PushElse();
                    if (shift == 0) {
                        fb_.LocalGet(loc_tmp64_a_);
                    } else if (shift >= esize) {
                        fb_.I64Const(0); fb_.I64ConstU(umax_e);
                        fb_.LocalGet(loc_tmp64_a_); fb_.I64Eqz();
                        fb_.Select();
                    } else if (esize < 64) {
                        fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(shift); fb_.I64Shl();
                        fb_.LocalSet(loc_tmp64_b_);
                        fb_.I64ConstU(umax_e); fb_.LocalGet(loc_tmp64_b_);
                        fb_.LocalGet(loc_tmp64_b_); fb_.I64ConstU(umax_e); fb_.I64GtU();
                        fb_.Select();
                    } else {
                        fb_.I64ConstU(umax_e);
                        fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(shift); fb_.I64Shl();
                        fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(64 - shift); fb_.I64ShrU();
                        fb_.I64Const(0); fb_.I64Ne();
                        fb_.Select();
                    }
                PopEnd();

                if (esize == 8)       { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I8x16ReplaceLane, l); }
                else if (esize == 16) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I16x8ReplaceLane, l); }
                else if (esize == 32) { fb_.I32WrapI64(); fb_.SimdLane(SimdOp::I32x4ReplaceLane, l); }
                else                  { fb_.SimdLane(SimdOp::I64x2ReplaceLane, l); }
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedSaturatedAbs8:
            // max_s(x, 0x81) then abs -> clamps -128 to +127!
            EmitValV128(inst.GetArg(0)); fb_.I32Const(-127); fb_.Simd(SimdOp::I8x16Splat); fb_.Simd(SimdOp::I8x16MaxS);
            fb_.Simd(SimdOp::I8x16Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedAbs16:
            EmitValV128(inst.GetArg(0)); fb_.I32Const(-32767); fb_.Simd(SimdOp::I16x8Splat); fb_.Simd(SimdOp::I16x8MaxS);
            fb_.Simd(SimdOp::I16x8Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedAbs32:
            EmitValV128(inst.GetArg(0)); fb_.I32Const(-0x7FFFFFFF); fb_.Simd(SimdOp::I32x4Splat); fb_.Simd(SimdOp::I32x4MaxS);
            fb_.Simd(SimdOp::I32x4Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorSignedSaturatedNeg8:
            fb_.V128ConstZero(); EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I8x16SubSatS);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNeg16:
            fb_.V128ConstZero(); EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8SubSatS);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorSignedSaturatedNeg32:
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.I32Const(0x7FFFFFFF); fb_.Simd(SimdOp::I32x4Splat);
            fb_.LocalGet(loc_tmpv128_a_); fb_.Simd(SimdOp::I32x4Neg);
            fb_.LocalGet(loc_tmpv128_a_); fb_.I32ConstU(0x80000000u); fb_.Simd(SimdOp::I32x4Splat); fb_.Simd(SimdOp::I32x4Eq);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        // Vector Permutes (Interleave / Deinterleave / Transpose / Extract / Rotate / Reverse)
        case IROp::VectorInterleaveLower8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(1, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveLower16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(2, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveLower32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(4, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveLower64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(8, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorInterleaveUpper8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(1, true)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveUpper16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(2, true)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveUpper32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(4, true)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorInterleaveUpper64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeInterleaveShuffle(8, true)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorDeinterleaveEven8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(1, false, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveEven16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(2, false, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveEven32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(4, false, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveEven64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(8, false, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorDeinterleaveOdd8:   EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(1, true, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveOdd16:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(2, true, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveOdd32:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(4, true, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorDeinterleaveOdd64:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(8, true, false)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorDeinterleaveEvenLower8:
        case IROp::VectorDeinterleaveEvenLower16:
        case IROp::VectorDeinterleaveEvenLower32:
        case IROp::VectorDeinterleaveOddLower8:
        case IROp::VectorDeinterleaveOddLower16:
        case IROp::VectorDeinterleaveOddLower32: {
            const bool odd = (op == IROp::VectorDeinterleaveOddLower8 || op == IROp::VectorDeinterleaveOddLower16 || op == IROp::VectorDeinterleaveOddLower32);
            const u32 eb = (op == IROp::VectorDeinterleaveEvenLower8 || op == IROp::VectorDeinterleaveOddLower8) ? 1
                         : (op == IROp::VectorDeinterleaveEvenLower16 || op == IROp::VectorDeinterleaveOddLower16) ? 2 : 4;
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1));
            fb_.I8x16Shuffle(MakeDeinterleaveShuffle(eb, odd, true));
            fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorTranspose8:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeTransposeShuffle(1, inst.GetArg(2).GetU1())); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorTranspose16: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeTransposeShuffle(2, inst.GetArg(2).GetU1())); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorTranspose32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeTransposeShuffle(4, inst.GetArg(2).GetU1())); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorTranspose64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.I8x16Shuffle(MakeTransposeShuffle(8, inst.GetArg(2).GetU1())); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorExtract: {
            const u8 byte_off = (inst.GetArg(2).GetU8() >> 3) & 15u;
            std::array<u8, 16> s{};
            for (u32 i = 0; i < 16; ++i) s[i] = static_cast<u8>(byte_off + i);
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1));
            fb_.I8x16Shuffle(s);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorExtractLower: {
            const u8 byte_off = (inst.GetArg(2).GetU8() >> 3) & 7u;
            std::array<u8, 16> s{};
            for (u32 i = 0; i < 8; ++i) {
                const u32 p = byte_off + i;
                s[i] = static_cast<u8>(p < 8 ? p : (16 + p - 8));
            }
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1));
            fb_.I8x16Shuffle(s);
            fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorRotateWholeVectorRight: {
            const u8 byte_off = (inst.GetArg(1).GetU8() >> 3) & 15u;
            std::array<u8, 16> s{};
            for (u32 i = 0; i < 16; ++i) s[i] = static_cast<u8>((byte_off + i) & 15u);
            EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle(s);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorReverseElementsInHalfGroups8:  EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(2, 1)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorReverseElementsInWordGroups8:  EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(4, 1)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorReverseElementsInWordGroups16: EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(4, 2)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorReverseElementsInLongGroups8:  EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(8, 1)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorReverseElementsInLongGroups16: EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(8, 2)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorReverseElementsInLongGroups32: EmitValV128(inst.GetArg(0)); fb_.LocalTee(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.I8x16Shuffle(MakeReverseGroupShuffle(8, 4)); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        // Vector Popcnt, BitReverse, CLZ
        case IROp::VectorPopulationCount:
            EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I8x16Popcnt);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorReverseBits: {
            // 2-table nibble lookup using i8x16.swizzle!
            static constexpr std::array<u8, 16> kRevNib = {
                0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE,
                0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF
            };
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            // hi_nib_rev = swizzle(kRevNib, a >> 4)
            fb_.V128Const(kRevNib);
            fb_.LocalGet(loc_tmpv128_a_); fb_.I32Const(4); fb_.Simd(SimdOp::I8x16ShrU);
            fb_.Simd(SimdOp::I8x16Swizzle);
            // lo_nib_rev = swizzle(kRevNib, a & 0xF) << 4
            fb_.V128Const(kRevNib);
            fb_.LocalGet(loc_tmpv128_a_); fb_.I32Const(0x0F); fb_.Simd(SimdOp::I8x16Splat); fb_.Simd(SimdOp::V128And);
            fb_.Simd(SimdOp::I8x16Swizzle);
            fb_.I32Const(4); fb_.Simd(SimdOp::I8x16Shl);
            fb_.Simd(SimdOp::V128Or);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorCountLeadingZeros8:
        case IROp::VectorCountLeadingZeros16:
        case IROp::VectorCountLeadingZeros32: {
            const u32 width = (op == IROp::VectorCountLeadingZeros8) ? 8
                            : (op == IROp::VectorCountLeadingZeros16) ? 16 : 32;
            const u32 lanes = 128 / width;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero(); fb_.LocalSet(loc_tmpv128_b_);
            for (u32 l = 0; l < lanes; ++l) {
                fb_.LocalGet(loc_tmpv128_b_);
                fb_.LocalGet(loc_tmpv128_a_);
                if (width == 8) {
                    fb_.SimdLane(SimdOp::I8x16ExtractLaneU, static_cast<u8>(l));
                    fb_.I32Clz(); fb_.I32Const(24); fb_.I32Sub();
                    fb_.SimdLane(SimdOp::I8x16ReplaceLane, static_cast<u8>(l));
                } else if (width == 16) {
                    fb_.SimdLane(SimdOp::I16x8ExtractLaneU, static_cast<u8>(l));
                    fb_.I32Clz(); fb_.I32Const(16); fb_.I32Sub();
                    fb_.SimdLane(SimdOp::I16x8ReplaceLane, static_cast<u8>(l));
                } else {
                    fb_.SimdLane(SimdOp::I32x4ExtractLane, static_cast<u8>(l));
                    fb_.I32Clz();
                    fb_.SimdLane(SimdOp::I32x4ReplaceLane, static_cast<u8>(l));
                }
                fb_.LocalSet(loc_tmpv128_b_);
            }
            fb_.LocalGet(loc_tmpv128_b_);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Pairwise Add / Min / Max / Widening Pairwise / ReduceAdd / AbsDiff / Halving
        case IROp::VectorPairedAddSignedWiden8:    EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8ExtAddPairwiseI8x16S); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorPairedAddUnsignedWiden8:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I16x8ExtAddPairwiseI8x16U); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorPairedAddSignedWiden16:   EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4ExtAddPairwiseI16x8S); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorPairedAddUnsignedWiden16: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::I32x4ExtAddPairwiseI16x8U); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorPairedAddSignedWiden32:
        case IROp::VectorPairedAddUnsignedWiden32: {
            const bool is_s = (op == IROp::VectorPairedAddSignedWiden32);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle({0,1,2,3, 8,9,10,11, 0,0,0,0, 0,0,0,0});
            fb_.Simd(is_s ? SimdOp::I64x2ExtendLowI32x4S : SimdOp::I64x2ExtendLowI32x4U);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_);
            fb_.I8x16Shuffle({4,5,6,7, 12,13,14,15, 0,0,0,0, 0,0,0,0});
            fb_.Simd(is_s ? SimdOp::I64x2ExtendLowI32x4S : SimdOp::I64x2ExtendLowI32x4U);
            fb_.Simd(SimdOp::I64x2Add);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorPairedAdd8:
        case IROp::VectorPairedAdd16:
        case IROp::VectorPairedAdd32:
        case IROp::VectorPairedAdd64:
        case IROp::VectorPairedAddLower8:
        case IROp::VectorPairedAddLower16:
        case IROp::VectorPairedAddLower32: {
            const bool lower = (op == IROp::VectorPairedAddLower8 || op == IROp::VectorPairedAddLower16 || op == IROp::VectorPairedAddLower32);
            const u32 eb = (op == IROp::VectorPairedAdd8 || op == IROp::VectorPairedAddLower8) ? 1
                         : (op == IROp::VectorPairedAdd16 || op == IROp::VectorPairedAddLower16) ? 2
                         : (op == IROp::VectorPairedAdd32 || op == IROp::VectorPairedAddLower32) ? 4 : 8;
            const SimdOp add_op = (eb == 1) ? SimdOp::I8x16Add : (eb == 2) ? SimdOp::I16x8Add
                                : (eb == 4) ? SimdOp::I32x4Add : SimdOp::I64x2Add;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(eb, false, lower));
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(eb, true, lower));
            fb_.Simd(add_op);
            if (lower) { fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorReduceAdd8:
        case IROp::VectorReduceAdd16:
        case IROp::VectorReduceAdd32:
        case IROp::VectorReduceAdd64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            if (op == IROp::VectorReduceAdd64) {
                fb_.V128ConstZero();
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, 0);
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, 1);
                fb_.I64Add();
                fb_.SimdLane(SimdOp::I64x2ReplaceLane, 0);
            } else {
                const u32 width = (op == IROp::VectorReduceAdd8) ? 8 : (op == IROp::VectorReduceAdd16) ? 16 : 32;
                const u32 lanes = 128 / width;
                const SimdOp ext = (width == 8) ? SimdOp::I8x16ExtractLaneU
                                 : (width == 16) ? SimdOp::I16x8ExtractLaneU : SimdOp::I32x4ExtractLane;
                const SimdOp rep = (width == 8) ? SimdOp::I8x16ReplaceLane
                                 : (width == 16) ? SimdOp::I16x8ReplaceLane : SimdOp::I32x4ReplaceLane;
                fb_.V128ConstZero();
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(ext, 0);
                for (u32 l = 1; l < lanes; ++l) {
                    fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(ext, static_cast<u8>(l));
                    fb_.I32Add();
                }
                fb_.SimdLane(rep, 0);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorSignedAbsoluteDifference8:
        case IROp::VectorSignedAbsoluteDifference16:
        case IROp::VectorSignedAbsoluteDifference32:
        case IROp::VectorUnsignedAbsoluteDifference8:
        case IROp::VectorUnsignedAbsoluteDifference16:
        case IROp::VectorUnsignedAbsoluteDifference32: {
            const bool is_s = (op <= IROp::VectorSignedAbsoluteDifference32);
            const u32 w = (op == IROp::VectorSignedAbsoluteDifference8 || op == IROp::VectorUnsignedAbsoluteDifference8) ? 8
                        : (op == IROp::VectorSignedAbsoluteDifference16 || op == IROp::VectorUnsignedAbsoluteDifference16) ? 16 : 32;
            const SimdOp max_op = (w == 8) ? (is_s ? SimdOp::I8x16MaxS : SimdOp::I8x16MaxU)
                                : (w == 16) ? (is_s ? SimdOp::I16x8MaxS : SimdOp::I16x8MaxU)
                                            : (is_s ? SimdOp::I32x4MaxS : SimdOp::I32x4MaxU);
            const SimdOp min_op = (w == 8) ? (is_s ? SimdOp::I8x16MinS : SimdOp::I8x16MinU)
                                : (w == 16) ? (is_s ? SimdOp::I16x8MinS : SimdOp::I16x8MinU)
                                            : (is_s ? SimdOp::I32x4MinS : SimdOp::I32x4MinU);
            const SimdOp sub_op = (w == 8) ? SimdOp::I8x16Sub : (w == 16) ? SimdOp::I16x8Sub : SimdOp::I32x4Sub;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(max_op);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(min_op);
            fb_.Simd(sub_op);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::VectorRoundingHalvingAddU8:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I8x16AvgrU);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::VectorRoundingHalvingAddU16:
            EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::I16x8AvgrU);
            fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::VectorHalvingAddS8:
        case IROp::VectorHalvingAddS16:
        case IROp::VectorHalvingAddS32:
        case IROp::VectorHalvingAddU8:
        case IROp::VectorHalvingAddU16:
        case IROp::VectorHalvingAddU32:
        case IROp::VectorRoundingHalvingAddS8:
        case IROp::VectorRoundingHalvingAddS16:
        case IROp::VectorRoundingHalvingAddS32:
        case IROp::VectorRoundingHalvingAddU32: {
            const bool rounding = (op >= IROp::VectorRoundingHalvingAddS8);
            const bool is_s = (op == IROp::VectorHalvingAddS8 || op == IROp::VectorHalvingAddS16 ||
                               op == IROp::VectorHalvingAddS32 || op == IROp::VectorRoundingHalvingAddS8 ||
                               op == IROp::VectorRoundingHalvingAddS16 || op == IROp::VectorRoundingHalvingAddS32);
            const u32 w = (op == IROp::VectorHalvingAddS8 || op == IROp::VectorHalvingAddU8 || op == IROp::VectorRoundingHalvingAddS8) ? 8
                        : (op == IROp::VectorHalvingAddS16 || op == IROp::VectorHalvingAddU16 || op == IROp::VectorRoundingHalvingAddS16) ? 16 : 32;
            const SimdOp shr_op = (w == 8) ? (is_s ? SimdOp::I8x16ShrS : SimdOp::I8x16ShrU)
                                : (w == 16) ? (is_s ? SimdOp::I16x8ShrS : SimdOp::I16x8ShrU)
                                            : (is_s ? SimdOp::I32x4ShrS : SimdOp::I32x4ShrU);
            const SimdOp add_op = (w == 8) ? SimdOp::I8x16Add : (w == 16) ? SimdOp::I16x8Add : SimdOp::I32x4Add;
            const SimdOp sub_op = (w == 8) ? SimdOp::I8x16Sub : (w == 16) ? SimdOp::I16x8Sub : SimdOp::I32x4Sub;

            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            if (rounding) {
                // (a | b) - ((a ^ b) >> 1)
                fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::V128Or);
                fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::V128Xor);
                fb_.I32Const(1); fb_.Simd(shr_op);
                fb_.Simd(sub_op);
            } else {
                // (a & b) + ((a ^ b) >> 1)
                fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::V128And);
                fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::V128Xor);
                fb_.I32Const(1); fb_.Simd(shr_op);
                fb_.Simd(add_op);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // Vector Table Lookup (TBL / TBX) -> native i8x16.swizzle!
        case IROp::VectorTable: {
            std::vector<IRValue> elems;
            for (size_t i = 0; i < inst.NumArgs(); ++i) {
                const IRValue v = inst.GetArg(i);
                if (!v.IsEmpty() && v.GetType() == IRType::U128) {
                    elems.push_back(v);
                }
            }
            vector_tables_[&inst] = std::move(elems);
            break;
        }

        case IROp::VectorTableLookup128: {
            // arg0 = defaults, arg1 = Table, arg2 = indices
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_c_);  // res = defaults
            EmitValV128(inst.GetArg(2)); fb_.LocalSet(loc_tmpv128_a_);  // indices
            const IRInst* tbl_inst = inst.GetArg(1).GetInstRecursive();
            auto it = vector_tables_.find(tbl_inst);
            if (it != vector_tables_.end()) {
                for (size_t k = 0; k < it->second.size(); ++k) {
                    // adj = indices - (16 * k)
                    fb_.LocalGet(loc_tmpv128_a_);
                    if (k > 0) {
                        fb_.I32ConstU(static_cast<u32>(k * 16));
                        fb_.Simd(SimdOp::I8x16Splat);
                        fb_.Simd(SimdOp::I8x16Sub);
                    }
                    fb_.LocalSet(loc_tmpv128_b_);  // adj

                    EmitValV128(it->second[k]);
                    fb_.LocalGet(loc_tmpv128_b_);
                    fb_.Simd(SimdOp::I8x16Swizzle);

                    fb_.LocalGet(loc_tmpv128_c_);

                    fb_.LocalGet(loc_tmpv128_b_);
                    fb_.I32Const(16); fb_.Simd(SimdOp::I8x16Splat);
                    fb_.Simd(SimdOp::I8x16LtU);

                    fb_.Simd(SimdOp::V128Bitselect);
                    fb_.LocalSet(loc_tmpv128_c_);
                }
            }
            fb_.LocalGet(loc_tmpv128_c_);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        // =====================================================================
        // NEON Floating-Point Vector Ops (Native WASM SIMD128 + Relaxed SIMD!)
        // =====================================================================
        case IROp::FPVectorAbs32:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F32x4Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorAbs64:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F64x2Abs); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorNeg32:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F32x4Neg); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorNeg64:  EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F64x2Neg); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorSqrt32: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F32x4Sqrt); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorSqrt64: EmitValV128(inst.GetArg(0)); fb_.Simd(SimdOp::F64x2Sqrt); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::FPVectorAdd32:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorAdd64:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Add); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorSub32:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorSub64:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Sub); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorMul32:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Mul); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorMul64:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Mul); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorDiv32:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Div); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorDiv64:  EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Div); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::FPVectorEqual32:        EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorEqual64:        EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Eq); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorGreater32:      EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Gt); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorGreater64:      EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Gt); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorGreaterEqual32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Ge); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorGreaterEqual64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Ge); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::FPVectorMax32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Max); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorMax64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Max); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorMin32: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F32x4Min); fb_.LocalSet(GetOrAllocLocal(&inst)); break;
        case IROp::FPVectorMin64: EmitValV128(inst.GetArg(0)); EmitValV128(inst.GetArg(1)); fb_.Simd(SimdOp::F64x2Min); fb_.LocalSet(GetOrAllocLocal(&inst)); break;

        case IROp::FPVectorMaxNumeric32:
        case IROp::FPVectorMinNumeric32: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            // bitselect(a, bitselect(b, max/min(a,b), a != a), b != b)
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(op == IROp::FPVectorMaxNumeric32 ? SimdOp::F32x4Max : SimdOp::F32x4Min);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.Simd(SimdOp::F32x4Ne);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalGet(loc_tmpv128_b_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::F32x4Ne);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }
        case IROp::FPVectorMaxNumeric64:
        case IROp::FPVectorMinNumeric64: {
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_);
            fb_.LocalGet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_);
            fb_.Simd(op == IROp::FPVectorMaxNumeric64 ? SimdOp::F64x2Max : SimdOp::F64x2Min);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_a_); fb_.Simd(SimdOp::F64x2Ne);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalGet(loc_tmpv128_b_); fb_.LocalGet(loc_tmpv128_b_); fb_.Simd(SimdOp::F64x2Ne);
            fb_.Simd(SimdOp::V128Bitselect);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorMulAdd32:
            // arg0 = addend, arg1 = op1, arg2 = op2 -> f32x4.relaxed_madd(op1, op2, addend)
            EmitValV128(inst.GetArg(1));
            EmitValV128(inst.GetArg(2));
            EmitValV128(inst.GetArg(0));
            fb_.Simd(SimdOp::F32x4RelaxedMadd);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorMulAdd64:
            EmitValV128(inst.GetArg(1));
            EmitValV128(inst.GetArg(2));
            EmitValV128(inst.GetArg(0));
            fb_.Simd(SimdOp::F64x2RelaxedMadd);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorPairedAdd32:
        case IROp::FPVectorPairedAddLower32: {
            const bool lower = (op == IROp::FPVectorPairedAddLower32);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(4, false, lower));
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(4, true, lower));
            fb_.Simd(SimdOp::F32x4Add);
            if (lower) { fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorPairedAdd64:
        case IROp::FPVectorPairedAddLower64: {
            const bool lower = (op == IROp::FPVectorPairedAddLower64);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            EmitValV128(inst.GetArg(1)); fb_.LocalSet(loc_tmpv128_b_);
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(8, false, false));
            fb_.LocalGet(loc_tmpv128_a_); fb_.LocalGet(loc_tmpv128_b_); fb_.I8x16Shuffle(MakeDeinterleaveShuffle(8, true, false));
            fb_.Simd(SimdOp::F64x2Add);
            if (lower) { fb_.I64Const(0); fb_.SimdLane(SimdOp::I64x2ReplaceLane, 1); }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorFromSignedFixed32:
        case IROp::FPVectorFromUnsignedFixed32: {
            const u8 fbits = inst.GetArg(1).GetU8();
            EmitValV128(inst.GetArg(0));
            fb_.Simd(op == IROp::FPVectorFromSignedFixed32 ? SimdOp::F32x4ConvertI32x4S : SimdOp::F32x4ConvertI32x4U);
            if (fbits > 0) {
                fb_.F32Const(std::ldexp(1.0f, -static_cast<int>(fbits)));
                fb_.Simd(SimdOp::F32x4Splat);
                fb_.Simd(SimdOp::F32x4Mul);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorFromSignedFixed64:
        case IROp::FPVectorFromUnsignedFixed64: {
            const u8 fbits = inst.GetArg(1).GetU8();
            const bool is_s = (op == IROp::FPVectorFromSignedFixed64);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l);
                if (is_s) fb_.F64ConvertI64S(); else fb_.F64ConvertI64U();
                if (fbits > 0) {
                    fb_.F64Const(std::ldexp(1.0, -static_cast<int>(fbits)));
                    fb_.F64Mul();
                }
                fb_.SimdLane(SimdOp::F64x2ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorToSignedFixed32:
        case IROp::FPVectorToUnsignedFixed32: {
            const u8 fbits = inst.GetArg(1).GetU8();
            const auto rmode = static_cast<Dynarmic::FP::RoundingMode>(inst.GetArg(2).GetU8());
            EmitValV128(inst.GetArg(0));
            if (fbits > 0) {
                fb_.F32Const(std::ldexp(1.0f, static_cast<int>(fbits)));
                fb_.Simd(SimdOp::F32x4Splat);
                fb_.Simd(SimdOp::F32x4Mul);
            }
            switch (rmode) {
            case Dynarmic::FP::RoundingMode::ToNearest_TieEven:    fb_.Simd(SimdOp::F32x4Nearest); break;
            case Dynarmic::FP::RoundingMode::TowardsPlusInfinity:  fb_.Simd(SimdOp::F32x4Ceil); break;
            case Dynarmic::FP::RoundingMode::TowardsMinusInfinity: fb_.Simd(SimdOp::F32x4Floor); break;
            case Dynarmic::FP::RoundingMode::TowardsZero:          fb_.Simd(SimdOp::F32x4Trunc); break;
            default:                                               fb_.Simd(SimdOp::F32x4Nearest); break;
            }
            fb_.Simd(op == IROp::FPVectorToSignedFixed32 ? SimdOp::I32x4TruncSatF32x4S : SimdOp::I32x4TruncSatF32x4U);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorToSignedFixed64:
        case IROp::FPVectorToUnsignedFixed64: {
            const u8 fbits = inst.GetArg(1).GetU8();
            const u8 rmode = inst.GetArg(2).GetU8();
            const bool is_s = (op == IROp::FPVectorToSignedFixed64);
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::F64x2ExtractLane, l);
                if (fbits > 0) {
                    fb_.F64Const(std::ldexp(1.0, static_cast<int>(fbits)));
                    fb_.F64Mul();
                }
                fb_.LocalSet(loc_tmpf64_a_);
                EmitScalarFloatRound(true, rmode, loc_tmpf64_a_);
                if (is_s) fb_.I64TruncSatF64S(); else fb_.I64TruncSatF64U();
                fb_.SimdLane(SimdOp::I64x2ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorRoundInt32: {
            const auto rmode = static_cast<Dynarmic::FP::RoundingMode>(inst.GetArg(1).GetU8());
            EmitValV128(inst.GetArg(0));
            switch (rmode) {
            case Dynarmic::FP::RoundingMode::ToNearest_TieEven:    fb_.Simd(SimdOp::F32x4Nearest); break;
            case Dynarmic::FP::RoundingMode::TowardsPlusInfinity:  fb_.Simd(SimdOp::F32x4Ceil); break;
            case Dynarmic::FP::RoundingMode::TowardsMinusInfinity: fb_.Simd(SimdOp::F32x4Floor); break;
            case Dynarmic::FP::RoundingMode::TowardsZero:          fb_.Simd(SimdOp::F32x4Trunc); break;
            default:                                               fb_.Simd(SimdOp::F32x4Nearest); break;
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorRoundInt64: {
            const auto rmode = static_cast<Dynarmic::FP::RoundingMode>(inst.GetArg(1).GetU8());
            EmitValV128(inst.GetArg(0));
            switch (rmode) {
            case Dynarmic::FP::RoundingMode::ToNearest_TieEven:    fb_.Simd(SimdOp::F64x2Nearest); break;
            case Dynarmic::FP::RoundingMode::TowardsPlusInfinity:  fb_.Simd(SimdOp::F64x2Ceil); break;
            case Dynarmic::FP::RoundingMode::TowardsMinusInfinity: fb_.Simd(SimdOp::F64x2Floor); break;
            case Dynarmic::FP::RoundingMode::TowardsZero:          fb_.Simd(SimdOp::F64x2Trunc); break;
            default:                                               fb_.Simd(SimdOp::F64x2Nearest); break;
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorRecipEstimate32:
        case IROp::FPVectorRSqrtEstimate32: {
            const auto fp_op = (op == IROp::FPVectorRecipEstimate32)
                ? FpHelperOp::F32RecipEstimate
                : FpHelperOp::F32RSqrtEstimate;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 4; ++l) {
                fb_.LocalGet(kParamCtx);
                fb_.I32ConstU(static_cast<u32>(fp_op));
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I32x4ExtractLane, l); fb_.I64ExtendI32U();
                fb_.I64Const(0);
                fb_.I64Const(0);
                fb_.Call(HostFn(HostImport::FpHelper));
                fb_.I32WrapI64();
                fb_.SimdLane(SimdOp::I32x4ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorRecipEstimate64:
        case IROp::FPVectorRSqrtEstimate64: {
            const auto fp_op = (op == IROp::FPVectorRecipEstimate64)
                ? FpHelperOp::F64RecipEstimate
                : FpHelperOp::F64RSqrtEstimate;
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 2; ++l) {
                fb_.LocalGet(kParamCtx);
                fb_.I32ConstU(static_cast<u32>(fp_op));
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I64x2ExtractLane, l);
                fb_.I64Const(0);
                fb_.I64Const(0);
                fb_.Call(HostFn(HostImport::FpHelper));
                fb_.SimdLane(SimdOp::I64x2ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;
        }

        case IROp::FPVectorRecipStepFused32:
            EmitValV128(inst.GetArg(0));
            EmitValV128(inst.GetArg(1));
            fb_.F32Const(2.0f); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(SimdOp::F32x4RelaxedNmadd);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorRecipStepFused64:
            EmitValV128(inst.GetArg(0));
            EmitValV128(inst.GetArg(1));
            fb_.F64Const(2.0); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(SimdOp::F64x2RelaxedNmadd);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorRSqrtStepFused32:
            EmitValV128(inst.GetArg(0));
            EmitValV128(inst.GetArg(1));
            fb_.F32Const(3.0f); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(SimdOp::F32x4RelaxedNmadd);
            fb_.F32Const(0.5f); fb_.Simd(SimdOp::F32x4Splat);
            fb_.Simd(SimdOp::F32x4Mul);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorRSqrtStepFused64:
            EmitValV128(inst.GetArg(0));
            EmitValV128(inst.GetArg(1));
            fb_.F64Const(3.0); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(SimdOp::F64x2RelaxedNmadd);
            fb_.F64Const(0.5); fb_.Simd(SimdOp::F64x2Splat);
            fb_.Simd(SimdOp::F64x2Mul);
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorFromHalf32:
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 4; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I16x8ExtractLaneU, l);
                fb_.Call(helpers_.fn_f16_to_f32);
                fb_.SimdLane(SimdOp::I32x4ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::FPVectorToHalf32:
            EmitValV128(inst.GetArg(0)); fb_.LocalSet(loc_tmpv128_a_);
            fb_.V128ConstZero();
            for (u8 l = 0; l < 4; ++l) {
                fb_.LocalGet(loc_tmpv128_a_); fb_.SimdLane(SimdOp::I32x4ExtractLane, l);
                fb_.Call(helpers_.fn_f32_to_f16);
                fb_.SimdLane(SimdOp::I16x8ReplaceLane, l);
            }
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::VectorPairedMaxS8: EmitPaired(inst, 1, SimdOp::I8x16MaxS, false); break;
        case IROp::VectorPairedMaxLowerS8: EmitPaired(inst, 1, SimdOp::I8x16MaxS, true); break;
        case IROp::VectorPairedMaxS16: EmitPaired(inst, 2, SimdOp::I16x8MaxS, false); break;
        case IROp::VectorPairedMaxLowerS16: EmitPaired(inst, 2, SimdOp::I16x8MaxS, true); break;
        case IROp::VectorPairedMaxS32: EmitPaired(inst, 4, SimdOp::I32x4MaxS, false); break;
        case IROp::VectorPairedMaxLowerS32: EmitPaired(inst, 4, SimdOp::I32x4MaxS, true); break;
        case IROp::VectorPairedMaxU8: EmitPaired(inst, 1, SimdOp::I8x16MaxU, false); break;
        case IROp::VectorPairedMaxLowerU8: EmitPaired(inst, 1, SimdOp::I8x16MaxU, true); break;
        case IROp::VectorPairedMaxU16: EmitPaired(inst, 2, SimdOp::I16x8MaxU, false); break;
        case IROp::VectorPairedMaxLowerU16: EmitPaired(inst, 2, SimdOp::I16x8MaxU, true); break;
        case IROp::VectorPairedMaxU32: EmitPaired(inst, 4, SimdOp::I32x4MaxU, false); break;
        case IROp::VectorPairedMaxLowerU32: EmitPaired(inst, 4, SimdOp::I32x4MaxU, true); break;
        case IROp::VectorPairedMinS8: EmitPaired(inst, 1, SimdOp::I8x16MinS, false); break;
        case IROp::VectorPairedMinLowerS8: EmitPaired(inst, 1, SimdOp::I8x16MinS, true); break;
        case IROp::VectorPairedMinS16: EmitPaired(inst, 2, SimdOp::I16x8MinS, false); break;
        case IROp::VectorPairedMinLowerS16: EmitPaired(inst, 2, SimdOp::I16x8MinS, true); break;
        case IROp::VectorPairedMinS32: EmitPaired(inst, 4, SimdOp::I32x4MinS, false); break;
        case IROp::VectorPairedMinLowerS32: EmitPaired(inst, 4, SimdOp::I32x4MinS, true); break;
        case IROp::VectorPairedMinU8: EmitPaired(inst, 1, SimdOp::I8x16MinU, false); break;
        case IROp::VectorPairedMinLowerU8: EmitPaired(inst, 1, SimdOp::I8x16MinU, true); break;
        case IROp::VectorPairedMinU16: EmitPaired(inst, 2, SimdOp::I16x8MinU, false); break;
        case IROp::VectorPairedMinLowerU16: EmitPaired(inst, 2, SimdOp::I16x8MinU, true); break;
        case IROp::VectorPairedMinU32: EmitPaired(inst, 4, SimdOp::I32x4MinU, false); break;
        case IROp::VectorPairedMinLowerU32: EmitPaired(inst, 4, SimdOp::I32x4MinU, true); break;

        case IROp::VectorHalvingSubS8: EmitHalvingSub(inst, 8, SimdOp::I8x16ShrS, SimdOp::I8x16Shl, SimdOp::I8x16ShrU, SimdOp::I8x16Sub); break;
        case IROp::VectorHalvingSubS16: EmitHalvingSub(inst, 16, SimdOp::I16x8ShrS, SimdOp::I16x8Shl, SimdOp::I16x8ShrU, SimdOp::I16x8Sub); break;
        case IROp::VectorHalvingSubS32: EmitHalvingSub(inst, 32, SimdOp::I32x4ShrS, SimdOp::I32x4Shl, SimdOp::I32x4ShrU, SimdOp::I32x4Sub); break;
        case IROp::VectorHalvingSubU8: EmitHalvingSub(inst, 8, SimdOp::I8x16ShrU, SimdOp::I8x16Shl, SimdOp::I8x16ShrU, SimdOp::I8x16Sub); break;
        case IROp::VectorHalvingSubU16: EmitHalvingSub(inst, 16, SimdOp::I16x8ShrU, SimdOp::I16x8Shl, SimdOp::I16x8ShrU, SimdOp::I16x8Sub); break;
        case IROp::VectorHalvingSubU32: EmitHalvingSub(inst, 32, SimdOp::I32x4ShrU, SimdOp::I32x4Shl, SimdOp::I32x4ShrU, SimdOp::I32x4Sub); break;

        case IROp::SignedSaturatedDoublingMultiplyReturnHigh16:
            // Only -1 * -1 overflows, to exactly 0x8000
            EmitValI32(inst.GetArg(0)); fb_.I32Extend16S();
            EmitValI32(inst.GetArg(1)); fb_.I32Extend16S();
            fb_.I32Mul(); fb_.I32Const(15); fb_.I32ShrS(); fb_.LocalTee(loc_tmp32_a_);
            fb_.LocalGet(loc_tmp32_a_); fb_.I32Const(0x8000); fb_.I32Eq();
            fb_.I32Sub(); fb_.I32Const(0xFFFF); fb_.I32And();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        case IROp::SignedSaturatedDoublingMultiplyReturnHigh32:
            EmitValI32(inst.GetArg(0)); fb_.I64ExtendI32S();
            EmitValI32(inst.GetArg(1)); fb_.I64ExtendI32S();
            fb_.I64Mul(); fb_.I64Const(31); fb_.I64ShrS(); fb_.LocalTee(loc_tmp64_a_);
            fb_.I32WrapI64();
            fb_.LocalGet(loc_tmp64_a_); fb_.I64Const(0x80000000LL); fb_.I64Eq();
            fb_.I32Sub();
            fb_.LocalSet(GetOrAllocLocal(&inst));
            break;

        default:
            EmitVecHelperCall(inst);
            break;
        }
    }

    // Binary search over sorted_blocks_[lo..hi) matching loc_tmp64_a_ (ctx->pc)
    void EmitBrIntraDispatch(size_t lo, size_t hi) {
        if (lo >= hi) {
            return;
        }
        if (hi - lo == 1) {
            fb_.LocalGet(loc_tmp64_a_);
            fb_.I64ConstU(sorted_blocks_[lo].first);
            fb_.I64Eq();
            PushIf();
                JumpToBlock(sorted_blocks_[lo].second);
            PopEnd();
            return;
        }
        const size_t mid = lo + (hi - lo) / 2;
        fb_.LocalGet(loc_tmp64_a_);
        fb_.I64ConstU(sorted_blocks_[mid].first);
        fb_.I64LtU();
        PushIf();
            EmitBrIntraDispatch(lo, mid);
        PushElse();
            EmitBrIntraDispatch(mid, hi);
        PopEnd();
    }

    void EmitContinueAfterCallOrSvc(VAddr expected_ret_pc) {
        // Check halt_reason == 0 atomically so cross-core stop requests take effect immediately
        fb_.LocalGet(kParamCtx);
        fb_.AtomicMem(AtomicOp::I32AtomicLoad, 2, abi::kOffHaltReason, kMemRam);
        PushIf();
            EmitReturnHotRegs();
        PopEnd();

        auto it = fn_.pc_to_block.find(expected_ret_pc);
        if (it != fn_.pc_to_block.end()) {
            // If ctx->pc == expected_ret_pc, resume directly at the continuation block!
            fb_.LocalGet(kParamCtx);
            fb_.I64Load(3, abi::kOffPc, kMemRam);
            fb_.I64ConstU(expected_ret_pc);
            fb_.I64Eq();
            PushIf();
                JumpToBlock(it->second);
            PopEnd();
        }
        if (fn_.catch_begin != 0) {
            // The callee threw and this function catches it: continue at the landing pad
            fb_.LocalGet(kParamCtx);
            fb_.I64Load(3, abi::kOffPc, kMemRam);
            fb_.I64ConstU(fn_.catch_begin);
            fb_.I64Sub();
            fb_.I64ConstU(fn_.catch_end - fn_.catch_begin);
            fb_.I64LtU();
            PushIf();
                EmitPushCallArgs();
                fb_.ReturnCall(helpers_.fn_landing_pad);
            PopEnd();
        }
        // Otherwise unwind back to caller / host dispatcher
        EmitReturnHotRegs();
    }

    void EmitBlockTerminal(const LiftedBlock& lb) {
        if (lb.is_svc) {
            EmitContinueAfterCallOrSvc(lb.has_push_rsb ? lb.rsb_return_pc : lb.end_pc);
            return;
        }
        if (lb.is_isb_or_fpcr) {
            auto it = fn_.pc_to_block.find(lb.end_pc);
            if (it != fn_.pc_to_block.end()) {
                JumpToBlock(it->second);
            } else {
                EmitReturnHotRegs();
            }
            return;
        }
        EmitTerminal(lb.ir_block->GetTerminal(), lb);
    }

    void EmitTerminal(const Dynarmic::IR::Terminal& term, const LiftedBlock& lb) {
        std::visit(
            [&](const auto& t) {
                using T = std::decay_t<decltype(t)>;

                if constexpr (std::is_same_v<T, Dynarmic::IR::Term::LinkBlock> ||
                              std::is_same_v<T, Dynarmic::IR::Term::LinkBlockFast>) {
                    const VAddr target = Dynarmic::A64::LocationDescriptor{t.next}.PC();

                    if (lb.has_push_rsb) {
                        // BL target -> direct multi-value WASM call within shard, else env.dispatch
                        auto fn_it = mod_.vaddr_to_func.find(target);
                        if (fn_it != mod_.vaddr_to_func.end() &&
                            fn_it->second >= helpers_.shard_begin &&
                            fn_it->second < helpers_.shard_end) {
                            EmitPushCallArgs();
                            fb_.Call(static_cast<u32>(HostImport::Count) +
                                     (fn_it->second - helpers_.shard_begin));
                        } else {
                            EmitPushCallArgs();
                            fb_.I64ConstU(target);
                            fb_.Call(HostFn(HostImport::ResolvePc));
                            fb_.CallIndirect(helpers_.ty_guest_func, 0);
                        }
                        EmitPopCallResults();
                        EmitContinueAfterCallOrSvc(lb.rsb_return_pc);
                    } else {
                        // Intra-function branch or inter-function multi-value tail call
                        auto blk_it = fn_.pc_to_block.find(target);
                        if (blk_it != fn_.pc_to_block.end()) {
                            JumpToBlock(blk_it->second);
                        } else {
                            if (target <= lb.pc) {
                                EmitCooperativeYieldCheck();
                            }
                            auto fn_it = mod_.vaddr_to_func.find(target);
                            if (fn_it != mod_.vaddr_to_func.end() &&
                                fn_it->second >= helpers_.shard_begin &&
                                fn_it->second < helpers_.shard_end) {
                                EmitPushCallArgs();
                                fb_.ReturnCall(static_cast<u32>(HostImport::Count) +
                                               (fn_it->second - helpers_.shard_begin));
                            } else {
                                fb_.LocalGet(kParamCtx);
                                fb_.I64ConstU(target);
                                fb_.I64Store(3, abi::kOffPc, kMemRam);
                                EmitPushCallArgs();
                                fb_.I64ConstU(target);
                                fb_.Call(HostFn(HostImport::ResolvePc));
                                fb_.ReturnCallIndirect(helpers_.ty_guest_func, 0);
                            }
                        }
                    }
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::FastDispatchHint>) {
                    if (lb.has_push_rsb) {
                        // BLR reg -> indirect multi-value call via resolve_pc + post-call check
                        EmitPushCallArgs();
                        fb_.LocalGet(kParamCtx);
                        fb_.I64Load(3, abi::kOffPc, kMemRam);
                        fb_.Call(HostFn(HostImport::ResolvePc));
                        fb_.CallIndirect(helpers_.ty_guest_func, 0);
                        EmitPopCallResults();
                        EmitContinueAfterCallOrSvc(lb.rsb_return_pc);
                    } else {
                        // BR reg -> check intra-function blocks first (switch jump tables!),
                        // then fall back to inter-function multi-value tail call via resolve_pc
                        if (chunk_ctx_) {
                            if (chunk_ctx_->has_br_dispatch) {
                                EmitPushCallArgs();
                                fb_.ReturnCall(chunk_ctx_->br_dispatch_wasm_idx);
                            } else {
                                EmitPushCallArgs();
                                fb_.LocalGet(kParamCtx);
                                fb_.I64Load(3, abi::kOffPc, kMemRam);
                                fb_.Call(HostFn(HostImport::ResolvePc));
                                fb_.ReturnCallIndirect(helpers_.ty_guest_func, 0);
                            }
                        } else if (use_shared_br_block_) {
                            fb_.I32ConstU(shared_br_slot_);
                            fb_.LocalSet(loc_blk_idx_);
                            fb_.Br(CurDispatchDepth());
                        } else {
                            EmitInlineBrDispatch();
                        }
                    }
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::PopRSBHint>) {
                    // RET: ctx->pc is already set to X30 (or Rn); return hot regs to caller!
                    EmitReturnHotRegs();
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::ReturnToDispatch>) {
                    EmitReturnHotRegs();
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::Interpret>) {
                    const VAddr next_pc = Dynarmic::A64::LocationDescriptor{t.next}.PC();
                    EmitSpillHotRegs();
                    fb_.LocalGet(kParamCtx);
                    fb_.I64ConstU(next_pc);
                    fb_.Call(HostFn(HostImport::FallbackBlock));
                    EmitReloadHotRegs();
                    EmitReturnHotRegs();
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::If>>) {
                    EmitCondCheck(t->if_);
                    PushIf();
                        EmitTerminal(t->then_, lb);
                    PushElse();
                        EmitTerminal(t->else_, lb);
                    PopEnd();
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckBit>>) {
                    fb_.LocalGet(loc_check_bit_);
                    PushIf();
                        EmitTerminal(t->then_, lb);
                    PushElse();
                        EmitTerminal(t->else_, lb);
                    PopEnd();
                } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckHalt>>) {
                    fb_.LocalGet(kParamCtx);
                    fb_.AtomicMem(AtomicOp::I32AtomicLoad, 2, abi::kOffHaltReason, kMemRam);
                    fb_.I32Eqz();
                    PushIf();
                        EmitTerminal(t->else_, lb);
                    PushElse();
                        EmitReturnHotRegs();
                    PopEnd();
                } else {
                    // Invalid terminal
                    EmitReturnHotRegs();
                }
            },
            term);
    }
};

}  // namespace

namespace {

// Recursively builds a tree of small ty_mv_guest functions (<= 512 leaves each, < 20 KiB each)
// that binary-search ctx->pc across all blocks of a split function and tail-call the owning chunk
// (or fall back to resolve_pc + return_call_indirect).
u32 BuildSplitBrDispatchNode(const std::vector<std::pair<VAddr, u32>>& sorted_blocks,
                             const SplitChunkContext& chunk_ctx,
                             size_t lo, size_t hi,
                             bool is_root,
                             abi::MemoryMode memory_mode,
                             u32 ty_mv_guest,
                             u32& next_extra_func_idx,
                             std::vector<ExtraWasmFunc>& out_funcs) {
    constexpr size_t kMaxLeavesPerDispatchFn = 512;

    auto emit_yield_check = [&](FuncBuilder& fb) {
        if (memory_mode != abi::MemoryMode::PageTable) return;
        const u32 loc_fuel = fb.AddLocal(ValType::I32);
        fb.LocalGet(kParamCtx);
        fb.LocalGet(kParamCtx);
        fb.I32Load(2, abi::kOffYieldFuel, kMemRam);
        fb.I32Const(1);
        fb.I32Sub();
        fb.LocalTee(loc_fuel);
        fb.I32Store(2, abi::kOffYieldFuel, kMemRam);
        fb.LocalGet(loc_fuel);
        fb.I32Const(0);
        fb.I32LeS();
        fb.If(BlockType::Empty);
            fb.LocalGet(kParamCtx);
            fb.I32ConstU(kMaxYieldFuel);
            fb.I32Store(2, abi::kOffYieldFuel, kMemRam);
            for (u32 r = 0; r < 4; ++r) {
                fb.LocalGet(kParamCtx);
                fb.LocalGet(kParamX0 + r);
                fb.I64Store(3, abi::kOffX + r * 8, kMemRam);
            }
            fb.LocalGet(kParamCtx);
            fb.LocalGet(kParamSp);
            fb.I64Store(3, abi::kOffSp, kMemRam);
            fb.LocalGet(kParamCtx);
            fb.I32ConstU(interpose::kCooperativeYieldHookId);
            fb.Call(static_cast<u32>(HostImport::Interpose));
            fb.LocalGet(kParamCtx);
            fb.AtomicMem(AtomicOp::I32AtomicLoad, 2, abi::kOffHaltReason, kMemRam);
            fb.If(BlockType::Empty);
                fb.LocalGet(kParamX0);
                fb.LocalGet(kParamX1);
                fb.LocalGet(kParamX2);
                fb.LocalGet(kParamX3);
                fb.LocalGet(kParamSp);
                fb.Return();
            fb.End();
        fb.End();
    };

    auto emit_fallback = [&](FuncBuilder& fb, u32 loc_pc) {
        for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
        fb.LocalGet(loc_pc);
        fb.Call(static_cast<u32>(HostImport::ResolvePc));
        fb.ReturnCallIndirect(ty_mv_guest, 0);
    };

    if (hi - lo > kMaxLeavesPerDispatchFn) {
        const size_t mid = lo + (hi - lo) / 2;
        const u32 left_fn = BuildSplitBrDispatchNode(
            sorted_blocks, chunk_ctx, lo, mid, false, memory_mode, ty_mv_guest, next_extra_func_idx, out_funcs);
        const u32 right_fn = BuildSplitBrDispatchNode(
            sorted_blocks, chunk_ctx, mid, hi, false, memory_mode, ty_mv_guest, next_extra_func_idx, out_funcs);

        FuncBuilder fb(kNumMvParams);
        const u32 loc_pc = fb.AddLocal(ValType::I64);
        fb.LocalGet(kParamCtx);
        fb.I64Load(3, abi::kOffPc, kMemRam);
        fb.LocalSet(loc_pc);

        if (is_root) {
            emit_yield_check(fb);
            fb.LocalGet(loc_pc);
            fb.I64ConstU(sorted_blocks.front().first);
            fb.I64LtU();
            fb.LocalGet(loc_pc);
            fb.I64ConstU(sorted_blocks.back().first);
            fb.I64GtU();
            fb.I32Or();
            fb.If(BlockType::Empty);
                emit_fallback(fb, loc_pc);
            fb.End();
        }

        fb.LocalGet(loc_pc);
        fb.I64ConstU(sorted_blocks[mid].first);
        fb.I64LtU();
        fb.If(BlockType::Empty);
            for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
            fb.ReturnCall(left_fn);
        fb.Else();
            for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
            fb.ReturnCall(right_fn);
        fb.End();
        fb.Unreachable();

        const u32 my_idx = next_extra_func_idx++;
        out_funcs.push_back(ExtraWasmFunc{ty_mv_guest, fb.Finish()});
        return my_idx;
    }

    FuncBuilder fb(kNumMvParams);
    const u32 loc_pc = fb.AddLocal(ValType::I64);
    fb.LocalGet(kParamCtx);
    fb.I64Load(3, abi::kOffPc, kMemRam);
    fb.LocalSet(loc_pc);

    if (is_root) {
        emit_yield_check(fb);
        fb.LocalGet(loc_pc);
        fb.I64ConstU(sorted_blocks.front().first);
        fb.I64LtU();
        fb.LocalGet(loc_pc);
        fb.I64ConstU(sorted_blocks.back().first);
        fb.I64GtU();
        fb.I32Or();
        fb.If(BlockType::Empty);
            emit_fallback(fb, loc_pc);
        fb.End();
    }

    std::function<void(size_t, size_t)> emit_tree = [&](size_t a, size_t b) {
        if (a >= b) return;
        if (b - a == 1) {
            const u32 global_blk = sorted_blocks[a].second;
            const auto& loc = chunk_ctx.block_loc[global_blk];
            fb.LocalGet(loc_pc);
            fb.I64ConstU(sorted_blocks[a].first);
            fb.I64Eq();
            fb.If(BlockType::Empty);
                for (u32 p = 0; p < kNumMvParams; ++p) fb.LocalGet(p);
                fb.I32ConstU(loc.local_idx);
                fb.ReturnCall(chunk_ctx.chunk_wasm_idx[loc.chunk_idx]);
            fb.End();
            return;
        }
        const size_t m = a + (b - a) / 2;
        fb.LocalGet(loc_pc);
        fb.I64ConstU(sorted_blocks[m].first);
        fb.I64LtU();
        fb.If(BlockType::Empty);
            emit_tree(a, m);
        fb.Else();
            emit_tree(m, b);
        fb.End();
    };
    emit_tree(lo, hi);
    emit_fallback(fb, loc_pc);

    const u32 my_idx = next_extra_func_idx++;
    out_funcs.push_back(ExtraWasmFunc{ty_mv_guest, fb.Finish()});
    return my_idx;
}

std::vector<u8> EmitSplitFunction(const LiftedModule& lifted,
                                  const LiftedFunction& fn,
                                  const EmitOptions& options,
                                  const ModuleHelpers& helpers,
                                  u32 ty_mv_guest,
                                  u32 ty_mv_chunk,
                                  u32& next_extra_func_idx,
                                  std::vector<ExtraWasmFunc>& extra_funcs,
                                  EmitStats* stats,
                                  bool inline_pt_fastpath) {
    // Keep well below V8's hard 7,654,321-byte per-function limit (kV8MaxWasmFunctionSize)
    constexpr size_t kHardMaxWasmFuncBytes = 4u * 1024u * 1024u;
    u32 target_max_blocks = 384;
    u32 target_max_ir = 6000;

    // Preserve block 0 (function entry) first, then order remaining blocks by PC for loop locality
    const u32 num_blocks = static_cast<u32>(fn.blocks.size());
    std::vector<u32> ordered_blocks;
    ordered_blocks.reserve(num_blocks);
    ordered_blocks.push_back(0);
    std::vector<std::pair<VAddr, u32>> tail_sorted;
    tail_sorted.reserve(num_blocks > 0 ? num_blocks - 1 : 0);
    for (u32 i = 1; i < num_blocks; ++i) {
        tail_sorted.emplace_back(fn.blocks[i].pc, i);
    }
    std::sort(tail_sorted.begin(), tail_sorted.end());
    for (const auto& [pc, idx] : tail_sorted) {
        ordered_blocks.push_back(idx);
    }

    bool has_br = false;
    std::vector<std::pair<VAddr, u32>> sorted_all;
    sorted_all.reserve(num_blocks);
    for (u32 i = 0; i < num_blocks; ++i) {
        sorted_all.emplace_back(fn.blocks[i].pc, i);
        if (fn.blocks[i].is_br) has_br = true;
    }
    std::sort(sorted_all.begin(), sorted_all.end());

    const u32 saved_next_idx = next_extra_func_idx;
    const EmitStats saved_stats = stats ? *stats : EmitStats{};

    while (true) {
        if (stats) *stats = saved_stats;
        u32 local_next_idx = saved_next_idx;

        SplitChunkContext ctx;
        ctx.block_loc.resize(num_blocks);

        std::vector<u32> cur_chunk;
        u32 cur_ir = 0;
        for (u32 gidx : ordered_blocks) {
            const u32 blk_ir = fn.blocks[gidx].ir_block
                                   ? static_cast<u32>(fn.blocks[gidx].ir_block->size())
                                   : 0u;
            if (!cur_chunk.empty() &&
                (cur_chunk.size() >= target_max_blocks || cur_ir + blk_ir > target_max_ir)) {
                ctx.chunks.push_back(std::move(cur_chunk));
                cur_chunk.clear();
                cur_ir = 0;
            }
            const u32 cidx = static_cast<u32>(ctx.chunks.size());
            const u32 lidx = static_cast<u32>(cur_chunk.size());
            ctx.block_loc[gidx] = SplitBlockLoc{cidx, lidx};
            cur_chunk.push_back(gidx);
            cur_ir += blk_ir;
        }
        if (!cur_chunk.empty()) {
            ctx.chunks.push_back(std::move(cur_chunk));
        }

        const u32 num_chunks = static_cast<u32>(ctx.chunks.size());
        ctx.chunk_wasm_idx.resize(num_chunks);
        for (u32 c = 0; c < num_chunks; ++c) {
            ctx.chunk_wasm_idx[c] = local_next_idx++;
        }

        std::vector<ExtraWasmFunc> br_funcs;
        if (has_br && num_blocks > 1) {
            ctx.has_br_dispatch = true;
            ctx.br_dispatch_wasm_idx = BuildSplitBrDispatchNode(
                sorted_all, ctx, 0, sorted_all.size(), true, options.memory_mode, ty_mv_guest, local_next_idx, br_funcs);
        }

        std::vector<ExtraWasmFunc> chunk_funcs;
        chunk_funcs.reserve(num_chunks);
        size_t max_chunk_bytes = 0;
        for (u32 c = 0; c < num_chunks; ++c) {
            FunctionEmitter emitter(lifted, fn, options, helpers, stats, &ctx, c, inline_pt_fastpath);
            std::vector<u8> chunk_body = emitter.Emit();
            max_chunk_bytes = std::max(max_chunk_bytes, chunk_body.size());
            chunk_funcs.push_back(ExtraWasmFunc{ty_mv_chunk, std::move(chunk_body)});
        }

        if (max_chunk_bytes > kHardMaxWasmFuncBytes && (target_max_blocks > 1 || target_max_ir > 256)) {
            target_max_blocks = std::max<u32>(1, target_max_blocks / 2);
            target_max_ir = std::max<u32>(256, target_max_ir / 2);
            continue;
        }

        // Commit chunks (indices saved_next_idx .. saved_next_idx + num_chunks - 1),
        // then BR dispatch helpers (indices saved_next_idx + num_chunks .. local_next_idx - 1).
        for (auto& cf : chunk_funcs) extra_funcs.push_back(std::move(cf));
        for (auto& bf : br_funcs) extra_funcs.push_back(std::move(bf));
        next_extra_func_idx = local_next_idx;

        // Emit thin ty_mv_guest entry trampoline tail-calling chunk 0 at local block 0
        FuncBuilder entry_fb(kNumMvParams);
        for (u32 p = 0; p < kNumMvParams; ++p) entry_fb.LocalGet(p);
        entry_fb.I32ConstU(0);
        entry_fb.ReturnCall(ctx.chunk_wasm_idx[0]);
        return entry_fb.Finish();
    }
}

wasm::ModuleWriter EmitWasmModuleWriterImpl(LiftedModule& lifted,
                                            const EmitOptions& options,
                                            const std::function<void(LiftedFunction&)>& lift_one,
                                            EmitStats* stats) {
    wasm::ModuleWriter mod;

    // 1. Declare canonical function types
    // Thin external entry signature: (ctx: i64) -> ()
    const u32 ty_ctx_void    = mod.AddType({{ValType::I64}, {}});
    // Multi-value guest & dispatch table signature:
    //   (ctx: i64, x0: i64, x1: i64, x2: i64, x3: i64, sp: i64) -> (x0: i64, x1: i64, x2: i64, x3: i64, sp: i64)
    const u32 ty_mv_guest    = mod.AddType({
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64},
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64},
    });
    // Multi-value split-chunk signature with entry local block index:
    //   (ctx, x0, x1, x2, x3, sp, entry_blk: i32) -> (x0, x1, x2, x3, sp)
    const u32 ty_mv_chunk    = mod.AddType({
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I32},
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64},
    });
    const u32 ty_i64_i32_v   = mod.AddType({{ValType::I64, ValType::I32}, {}});
    const u32 ty_i64_i32     = mod.AddType({{ValType::I64}, {ValType::I32}});
    const u32 ty_i64_i64_i32_r64 = mod.AddType({{ValType::I64, ValType::I64, ValType::I32}, {ValType::I64}});
    const u32 ty_i64_i64_i64_i32_v = mod.AddType({{ValType::I64, ValType::I64, ValType::I64, ValType::I32}, {}});
    const u32 ty_i64_i64_rv128 = mod.AddType({{ValType::I64, ValType::I64}, {ValType::V128}});
    const u32 ty_i64_i64_v128_v = mod.AddType({{ValType::I64, ValType::I64, ValType::V128}, {}});
    const u32 ty_i64_i64_i64_i32_r32 = mod.AddType({{ValType::I64, ValType::I64, ValType::I64, ValType::I32}, {ValType::I32}});
    const u32 ty_i64_i64_i64_i64_r32 = mod.AddType({{ValType::I64, ValType::I64, ValType::I64, ValType::I64}, {ValType::I32}});
    const u32 ty_i64_r64     = mod.AddType({{ValType::I64}, {ValType::I64}});
    const u32 ty_i64_i64_i32_v = mod.AddType({{ValType::I64, ValType::I64, ValType::I32}, {}});
    const u32 ty_i64_i64_v   = mod.AddType({{ValType::I64, ValType::I64}, {}});
    const u32 ty_fp_helper   = mod.AddType({{ValType::I64, ValType::I32, ValType::I64, ValType::I64, ValType::I64}, {ValType::I64}});
    const u32 ty_vec_helper  = mod.AddType({{ValType::I64, ValType::I32, ValType::I32, ValType::I32, ValType::I32, ValType::I32}, {}});

    // Internal helper types
    const u32 ty_i64_i64_r64 = mod.AddType({{ValType::I64, ValType::I64}, {ValType::I64}});
    const u32 ty_i64_i64_r32 = mod.AddType({{ValType::I64, ValType::I64}, {ValType::I32}});
    const u32 ty_i64_i64_i64_v = mod.AddType({{ValType::I64, ValType::I64, ValType::I64}, {}});
    const u32 ty_i32_r32     = mod.AddType({{ValType::I32}, {ValType::I32}});

    // 2. Import all 18 HostImport functions in EXACT abi::HostImport order (0..17)
    const u32 import_types[static_cast<size_t>(HostImport::Count)] = {
        ty_i64_i32_v,           // 0: Svc
        ty_i64_i32,             // 1: ResolvePc
        ty_i64_i32_v,           // 2: Interpose
        ty_i64_i64_i32_r64,     // 3: MemReadSlow
        ty_i64_i64_i64_i32_v,   // 4: MemWriteSlow
        ty_i64_i64_rv128,       // 5: MemRead128
        ty_i64_i64_v128_v,      // 6: MemWrite128
        ty_i64_i64_i32_r64,     // 7: ExclRead
        ty_i64_i64_i64_i32_r32, // 8: ExclWrite
        ty_i64_i64_rv128,       // 9: ExclRead128
        ty_i64_i64_i64_i64_r32, // 10: ExclWrite128
        ty_ctx_void,            // 11: ExclClear
        ty_i64_r64,             // 12: GetCntpct
        ty_i64_i64_i32_v,       // 13: DataCacheOp
        ty_i64_i64_i32_v,       // 14: Exception
        ty_i64_i64_v,           // 15: FallbackBlock
        ty_fp_helper,           // 16: FpHelper
        ty_vec_helper,          // 17: VecHelper
    };
    for (size_t i = 0; i < static_cast<size_t>(HostImport::Count); ++i) {
        mod.ImportFunc(abi::kImportModule, kHostImportNames[i], import_types[i]);
    }

    // 3. Import Memory 0 ("ram", shared memory64), Memory 1 ("pt", shared memory64), Table 0 ("dispatch", funcref)
    mod.ImportMemory64(abi::kImportModule, abi::kImportRam, 1, true, 262144, true);
    mod.ImportMemory64(abi::kImportModule, abi::kImportPt,  1, true, 2048,   true);
    mod.ImportTable(abi::kImportModule, abi::kImportTable, ValType::FuncRef, 0, false, 0);

    // Precompute internal helper function indices (placed right after this shard's guest functions)
    const u32 total_funcs = static_cast<u32>(lifted.functions.size());
    u32 shard_begin = 0;
    u32 shard_end = total_funcs;
    ComputeShardFuncRange(total_funcs, options.shard_index, options.shard_count,
                          shard_begin, shard_end);
    const u32 num_guest_funcs = shard_end - shard_begin;
    const u32 helper_base = static_cast<u32>(HostImport::Count) + num_guest_funcs;
    ModuleHelpers helpers;
    helpers.ty_guest_func = ty_mv_guest;
    helpers.fn_mulhi_u64  = helper_base + 0;
    helpers.fn_mulhi_s64  = helper_base + 1;
    helpers.fn_f16_to_f32 = helper_base + 2;
    helpers.fn_f32_to_f16 = helper_base + 3;
    helpers.fn_pt_ld8     = helper_base + 4;
    helpers.fn_pt_ld16    = helper_base + 5;
    helpers.fn_pt_ld32    = helper_base + 6;
    helpers.fn_pt_ld64    = helper_base + 7;
    helpers.fn_pt_ld128   = helper_base + 8;
    helpers.fn_pt_st8     = helper_base + 9;
    helpers.fn_pt_st16    = helper_base + 10;
    helpers.fn_pt_st32    = helper_base + 11;
    helpers.fn_pt_st64    = helper_base + 12;
    helpers.fn_pt_st128   = helper_base + 13;
    helpers.fn_landing_pad = helper_base + 14;
    helpers.shard_begin   = shard_begin;
    helpers.shard_end     = shard_end;

    // 4. Emit every guest multi-value function in [shard_begin, shard_end)
    // Oversized functions (> kSplitBlockThreshold blocks, > kSplitIrThreshold IR insts, or > 4 MiB WASM)
    // are split into tail-called chunk functions placed immediately after the 15 internal helpers so
    // every single WASM function stays well under V8's 7,654,321-byte limit without shifting indices.
    constexpr u32 kNumInternalHelpers = 15;
    constexpr u32 kSplitBlockThreshold = 1024;
    constexpr u32 kSplitIrThreshold = 12000;
    constexpr size_t kHardMaxWasmFuncBytes = 4u * 1024u * 1024u;

    u32 next_extra_func_idx = helper_base + kNumInternalHelpers;
    std::vector<ExtraWasmFunc> extra_funcs;

    std::unordered_set<std::string> used_export_names;
    used_export_names.insert("run");
    used_export_names.insert("call_fn");

    std::vector<u32> guest_mv_wasm_indices;
    guest_mv_wasm_indices.reserve(num_guest_funcs);

    for (u32 fn_idx = shard_begin; fn_idx < shard_end; ++fn_idx) {
        auto& fn = lifted.functions[fn_idx];
        if (stats) stats->total_functions++;
        std::vector<u8> body;
        if (fn.is_interposed) {
            if (stats) stats->interposed_functions++;
            body = BuildInterposeFunction(fn.hook_id);
        } else {
            if (lift_one) {
                lift_one(fn);
            }
            u32 total_ir_insts = 0;
            for (const auto& blk : fn.blocks) {
                if (blk.ir_block) total_ir_insts += static_cast<u32>(blk.ir_block->size());
            }
            const bool inline_pt =
                options.memory_mode == abi::MemoryMode::PageTable &&
                (total_funcs <= 20000 ||
                 (total_funcs <= 60000 && fn.blocks.size() <= 16 && total_ir_insts <= 200) ||
                 (fn.has_loop && total_ir_insts <= 600));
            const bool eager_split = (fn.blocks.size() > kSplitBlockThreshold ||
                                      total_ir_insts > kSplitIrThreshold) &&
                                     fn.blocks.size() > 1;
            if (eager_split) {
                body = EmitSplitFunction(lifted, fn, options, helpers, ty_mv_guest, ty_mv_chunk,
                                         next_extra_func_idx, extra_funcs, stats, inline_pt);
            } else {
                const EmitStats pre_stats = stats ? *stats : EmitStats{};
                FunctionEmitter emitter(lifted, fn, options, helpers, stats, nullptr, 0, inline_pt);
                body = emitter.Emit();
                if (body.size() > kHardMaxWasmFuncBytes && fn.blocks.size() > 1) {
                    if (stats) *stats = pre_stats;
                    body = EmitSplitFunction(lifted, fn, options, helpers, ty_mv_guest, ty_mv_chunk,
                                             next_extra_func_idx, extra_funcs, stats, inline_pt);
                }
            }
            fn.lifted_block_count = static_cast<u32>(fn.blocks.size());
            if (lift_one) {
                fn.blocks.clear();
                fn.blocks.shrink_to_fit();
                fn.pc_to_block.clear();
            }
        }
        const u32 wasm_idx = mod.AddFunction(ty_mv_guest, std::move(body));
        guest_mv_wasm_indices.push_back(wasm_idx);

        // Export direct multi-value function for env.dispatch table population ("mv_<hex_offset>")
        if (used_export_names.insert(fn.dispatch_export).second) {
            mod.AddExport(fn.dispatch_export, ExportKind::Func, wasm_idx);
        }
    }

    // 5. Emit internal pure-WASM helper functions (indices helper_base + 0 .. helper_base + 14)
    mod.AddFunction(ty_i64_i64_r64, BuildMulHiU64Helper());
    mod.AddFunction(ty_i64_i64_r64, BuildMulHiS64Helper(helpers.fn_mulhi_u64));
    mod.AddFunction(ty_i32_r32,     BuildF16ToF32Helper());
    mod.AddFunction(ty_i32_r32,     BuildF32ToF16Helper());
    mod.AddFunction(ty_i64_i64_r32,    BuildPtReadHelper(1));
    mod.AddFunction(ty_i64_i64_r32,    BuildPtReadHelper(2));
    mod.AddFunction(ty_i64_i64_r32,    BuildPtReadHelper(4));
    mod.AddFunction(ty_i64_i64_r64,    BuildPtReadHelper(8));
    mod.AddFunction(ty_i64_i64_rv128,  BuildPtReadHelper(16));
    mod.AddFunction(ty_i64_i64_i32_v,  BuildPtWriteHelper(1));
    mod.AddFunction(ty_i64_i64_i32_v,  BuildPtWriteHelper(2));
    mod.AddFunction(ty_i64_i64_i32_v,  BuildPtWriteHelper(4));
    mod.AddFunction(ty_i64_i64_i64_v,  BuildPtWriteHelper(8));
    mod.AddFunction(ty_i64_i64_v128_v, BuildPtWriteHelper(16));
    mod.AddFunction(ty_mv_guest, BuildLandingPadHelper(ty_mv_guest));

    // 5b. Emit internal split-chunk and BR-dispatch helper functions at exact pre-assigned indices
    for (auto& ef : extra_funcs) {
        mod.AddFunction(ef.type_idx, std::move(ef.body));
    }

    // 6. Emit universal thin (ctx) -> () / (ctx, slot) -> () entry trampolines
    const u32 fn_run = mod.AddFunction(ty_ctx_void, BuildRunTrampoline(ty_mv_guest));
    mod.AddExport("run", ExportKind::Func, fn_run);

    const u32 fn_call_fn = mod.AddFunction(ty_i64_i32_v, BuildCallFnTrampoline(ty_mv_guest));
    mod.AddExport("call_fn", ExportKind::Func, fn_call_fn);

    // 7. Optional thin (ctx: i64) -> () entry wrappers for each guest function ("f_<hex>" + symbol name)
    if (options.emit_thin_entry_wrappers) {
        for (u32 i = 0; i < num_guest_funcs; ++i) {
            const auto& fn = lifted.functions[shard_begin + i];
            const u32 mv_idx = guest_mv_wasm_indices[i];
            const u32 wrap_idx = mod.AddFunction(ty_ctx_void, BuildThinDirectEntryWrapper(mv_idx));
            if (used_export_names.insert(fn.export_name).second) {
                mod.AddExport(fn.export_name, ExportKind::Func, wrap_idx);
            }
            if (options.export_symbol_names && !fn.symbol_name.empty()) {
                if (used_export_names.insert(fn.symbol_name).second) {
                    mod.AddExport(fn.symbol_name, ExportKind::Func, wrap_idx);
                }
            }
        }
    }

    // 8. Optional active element segment placing direct multi-value functions into dispatch table
    if (options.dispatch_base_slot >= 0 && !guest_mv_wasm_indices.empty()) {
        mod.AddActiveElemSegment(0, static_cast<u32>(options.dispatch_base_slot), std::move(guest_mv_wasm_indices));
    }

    return mod;
}

}  // namespace

wasm::ModuleWriter EmitWasmModuleWriter(const LiftedModule& lifted,
                                        const EmitOptions& options,
                                        EmitStats* stats) {
    return EmitWasmModuleWriterImpl(const_cast<LiftedModule&>(lifted), options, nullptr, stats);
}

wasm::ModuleWriter EmitWasmModuleWriterStreaming(LiftedModule& lifted,
                                                 const EmitOptions& options,
                                                 const std::function<void(LiftedFunction&)>& lift_one,
                                                 EmitStats* stats) {
    return EmitWasmModuleWriterImpl(lifted, options, lift_one, stats);
}

}  // namespace wasmnx::recompiler
