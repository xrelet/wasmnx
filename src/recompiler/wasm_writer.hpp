#pragma once

#include <array>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::wasm {

enum class ValType : u8 {
    I32       = 0x7F,
    I64       = 0x7E,
    F32       = 0x7D,
    F64       = 0x7C,
    V128      = 0x7B,
    FuncRef   = 0x70,
    ExternRef = 0x6F,
};

enum class BlockType : u8 {
    Empty = 0x40,
    I32   = 0x7F,
    I64   = 0x7E,
    F32   = 0x7D,
    F64   = 0x7C,
    V128  = 0x7B,
};

enum class ExportKind : u8 {
    Func   = 0x00,
    Table  = 0x01,
    Memory = 0x02,
    Global = 0x03,
};

// Memory limits flags (WASM 2.0 + Threads + Memory64)
inline constexpr u8 kMemFlagHasMax   = 0x01;
inline constexpr u8 kMemFlagShared   = 0x02;
inline constexpr u8 kMemFlagMemory64 = 0x04;

// Multi-memory memarg flag bit
inline constexpr u32 kMemArgHasMemIdx = 0x40;

struct FuncType {
    std::vector<ValType> params;
    std::vector<ValType> results;

    bool operator==(const FuncType&) const = default;
};

// Raw LEB128 & byte buffer builder
class ByteBuf {
public:
    void Reserve(size_t n) { buf_.reserve(n); }
    void Clear() { buf_.clear(); }
    size_t Size() const { return buf_.size(); }
    bool Empty() const { return buf_.empty(); }
    const std::vector<u8>& Data() const { return buf_; }
    std::vector<u8> Take() { return std::move(buf_); }

    void EmitByte(u8 b) { buf_.push_back(b); }
    void SetByte(size_t pos, u8 b) { buf_[pos] = b; }
    void PopByte() { buf_.pop_back(); }
    void EmitBytes(std::span<const u8> bytes) { buf_.insert(buf_.end(), bytes.begin(), bytes.end()); }
    void EmitBytes(const u8* ptr, size_t n) { buf_.insert(buf_.end(), ptr, ptr + n); }

    void EmitU32Leb(u32 v);
    void EmitU64Leb(u64 v);
    void EmitS32Leb(i32 v);
    void EmitS64Leb(i64 v);
    void EmitF32(f32 v);
    void EmitF64(f64 v);
    void EmitStr(std::string_view s);

private:
    std::vector<u8> buf_;
};

// SIMD128 & Relaxed SIMD 0xFD sub-opcodes (encoded as u32 LEB128 after 0xFD)
enum class SimdOp : u32 {
    // Load / store
    V128Load              = 0x00,
    V128Load8x8S          = 0x01,
    V128Load8x8U          = 0x02,
    V128Load16x4S         = 0x03,
    V128Load16x4U         = 0x04,
    V128Load32x2S         = 0x05,
    V128Load32x2U         = 0x06,
    V128Load8Splat        = 0x07,
    V128Load16Splat       = 0x08,
    V128Load32Splat       = 0x09,
    V128Load64Splat       = 0x0A,
    V128Store             = 0x0B,
    V128Load32Zero        = 0x5C,
    V128Load64Zero        = 0x5D,

    // Const / shuffle / swizzle / splat
    V128Const             = 0x0C,
    I8x16Shuffle          = 0x0D,
    I8x16Swizzle          = 0x0E,
    I8x16Splat            = 0x0F,
    I16x8Splat            = 0x10,
    I32x4Splat            = 0x11,
    I64x2Splat            = 0x12,
    F32x4Splat            = 0x13,
    F64x2Splat            = 0x14,

    // Extract / replace lane
    I8x16ExtractLaneS     = 0x15,
    I8x16ExtractLaneU     = 0x16,
    I8x16ReplaceLane      = 0x17,
    I16x8ExtractLaneS     = 0x18,
    I16x8ExtractLaneU     = 0x19,
    I16x8ReplaceLane      = 0x1A,
    I32x4ExtractLane      = 0x1B,
    I32x4ReplaceLane      = 0x1C,
    I64x2ExtractLane      = 0x1D,
    I64x2ReplaceLane      = 0x1E,
    F32x4ExtractLane      = 0x1F,
    F32x4ReplaceLane      = 0x20,
    F64x2ExtractLane      = 0x21,
    F64x2ReplaceLane      = 0x22,

    // Comparisons
    I8x16Eq               = 0x23,
    I8x16Ne               = 0x24,
    I8x16LtS              = 0x25,
    I8x16LtU              = 0x26,
    I8x16GtS              = 0x27,
    I8x16GtU              = 0x28,
    I8x16LeS              = 0x29,
    I8x16LeU              = 0x2A,
    I8x16GeS              = 0x2B,
    I8x16GeU              = 0x2C,

    I16x8Eq               = 0x2D,
    I16x8Ne               = 0x2E,
    I16x8LtS              = 0x2F,
    I16x8LtU              = 0x30,
    I16x8GtS              = 0x31,
    I16x8GtU              = 0x32,
    I16x8LeS              = 0x33,
    I16x8LeU              = 0x34,
    I16x8GeS              = 0x35,
    I16x8GeU              = 0x36,

    I32x4Eq               = 0x37,
    I32x4Ne               = 0x38,
    I32x4LtS              = 0x39,
    I32x4LtU              = 0x3A,
    I32x4GtS              = 0x3B,
    I32x4GtU              = 0x3C,
    I32x4LeS              = 0x3D,
    I32x4LeU              = 0x3E,
    I32x4GeS              = 0x3F,
    I32x4GeU              = 0x40,

    F32x4Eq               = 0x41,
    F32x4Ne               = 0x42,
    F32x4Lt               = 0x43,
    F32x4Gt               = 0x44,
    F32x4Le               = 0x45,
    F32x4Ge               = 0x46,

    F64x2Eq               = 0x47,
    F64x2Ne               = 0x48,
    F64x2Lt               = 0x49,
    F64x2Gt               = 0x4A,
    F64x2Le               = 0x4B,
    F64x2Ge               = 0x4C,

    // Bitwise
    V128Not               = 0x4D,
    V128And               = 0x4E,
    V128AndNot            = 0x4F,
    V128Or                = 0x50,
    V128Xor               = 0x51,
    V128Bitselect         = 0x52,
    V128AnyTrue           = 0x53,

    // Float narrow/widen
    F32x4DemoteF64x2Zero  = 0x5E,
    F64x2PromoteLowF32x4  = 0x5F,

    // i8x16 ops
    I8x16Abs              = 0x60,
    I8x16Neg              = 0x61,
    I8x16Popcnt           = 0x62,
    I8x16AllTrue          = 0x63,
    I8x16Bitmask          = 0x64,
    I8x16NarrowI16x8S     = 0x65,
    I8x16NarrowI16x8U     = 0x66,
    F32x4Ceil             = 0x67,
    F32x4Floor            = 0x68,
    F32x4Trunc            = 0x69,
    F32x4Nearest          = 0x6A,
    I8x16Shl              = 0x6B,
    I8x16ShrS             = 0x6C,
    I8x16ShrU             = 0x6D,
    I8x16Add              = 0x6E,
    I8x16AddSatS          = 0x6F,
    I8x16AddSatU          = 0x70,
    I8x16Sub              = 0x71,
    I8x16SubSatS          = 0x72,
    I8x16SubSatU          = 0x73,
    F64x2Ceil             = 0x74,
    F64x2Floor            = 0x75,
    I8x16MinS             = 0x76,
    I8x16MinU             = 0x77,
    I8x16MaxS             = 0x78,
    I8x16MaxU             = 0x79,
    F64x2Trunc            = 0x7A,
    I8x16AvgrU            = 0x7B,

    // Pairwise extadd
    I16x8ExtAddPairwiseI8x16S = 0x7C,
    I16x8ExtAddPairwiseI8x16U = 0x7D,
    I32x4ExtAddPairwiseI16x8S = 0x7E,
    I32x4ExtAddPairwiseI16x8U = 0x7F,

    // i16x8 ops
    I16x8Abs              = 0x80,
    I16x8Neg              = 0x81,
    I16x8Q15MulrSatS      = 0x82,
    I16x8AllTrue          = 0x83,
    I16x8Bitmask          = 0x84,
    I16x8NarrowI32x4S     = 0x85,
    I16x8NarrowI32x4U     = 0x86,
    I16x8ExtendLowI8x16S  = 0x87,
    I16x8ExtendHighI8x16S = 0x88,
    I16x8ExtendLowI8x16U  = 0x89,
    I16x8ExtendHighI8x16U = 0x8A,
    I16x8Shl              = 0x8B,
    I16x8ShrS             = 0x8C,
    I16x8ShrU             = 0x8D,
    I16x8Add              = 0x8E,
    I16x8AddSatS          = 0x8F,
    I16x8AddSatU          = 0x90,
    I16x8Sub              = 0x91,
    I16x8SubSatS          = 0x92,
    I16x8SubSatU          = 0x93,
    F64x2Nearest          = 0x94,
    I16x8Mul              = 0x95,
    I16x8MinS             = 0x96,
    I16x8MinU             = 0x97,
    I16x8MaxS             = 0x98,
    I16x8MaxU             = 0x99,
    I16x8AvgrU            = 0x9B,
    I16x8ExtMulLowI8x16S  = 0x9C,
    I16x8ExtMulHighI8x16S = 0x9D,
    I16x8ExtMulLowI8x16U  = 0x9E,
    I16x8ExtMulHighI8x16U = 0x9F,

    // i32x4 ops
    I32x4Abs              = 0xA0,
    I32x4Neg              = 0xA1,
    I32x4AllTrue          = 0xA3,
    I32x4Bitmask          = 0xA4,
    I32x4ExtendLowI16x8S  = 0xA7,
    I32x4ExtendHighI16x8S = 0xA8,
    I32x4ExtendLowI16x8U  = 0xA9,
    I32x4ExtendHighI16x8U = 0xAA,
    I32x4Shl              = 0xAB,
    I32x4ShrS             = 0xAC,
    I32x4ShrU             = 0xAD,
    I32x4Add              = 0xAE,
    I32x4Sub              = 0xB1,
    I32x4Mul              = 0xB5,
    I32x4MinS             = 0xB6,
    I32x4MinU             = 0xB7,
    I32x4MaxS             = 0xB8,
    I32x4MaxU             = 0xB9,
    I32x4DotI16x8S        = 0xBA,
    I32x4ExtMulLowI16x8S  = 0xBC,
    I32x4ExtMulHighI16x8S = 0xBD,
    I32x4ExtMulLowI16x8U  = 0xBE,
    I32x4ExtMulHighI16x8U = 0xBF,

    // i64x2 ops
    I64x2Abs              = 0xC0,
    I64x2Neg              = 0xC1,
    I64x2AllTrue          = 0xC3,
    I64x2Bitmask          = 0xC4,
    I64x2ExtendLowI32x4S  = 0xC7,
    I64x2ExtendHighI32x4S = 0xC8,
    I64x2ExtendLowI32x4U  = 0xC9,
    I64x2ExtendHighI32x4U = 0xCA,
    I64x2Shl              = 0xCB,
    I64x2ShrS             = 0xCC,
    I64x2ShrU             = 0xCD,
    I64x2Add              = 0xCE,
    I64x2Sub              = 0xD1,
    I64x2Mul              = 0xD5,
    I64x2Eq               = 0xD6,
    I64x2Ne               = 0xD7,
    I64x2LtS              = 0xD8,
    I64x2GtS              = 0xD9,
    I64x2LeS              = 0xDA,
    I64x2GeS              = 0xDB,
    I64x2ExtMulLowI32x4S  = 0xDC,
    I64x2ExtMulHighI32x4S = 0xDD,
    I64x2ExtMulLowI32x4U  = 0xDE,
    I64x2ExtMulHighI32x4U = 0xDF,

    // f32x4 ops
    F32x4Abs              = 0xE0,
    F32x4Neg              = 0xE1,
    F32x4Sqrt             = 0xE3,
    F32x4Add              = 0xE4,
    F32x4Sub              = 0xE5,
    F32x4Mul              = 0xE6,
    F32x4Div              = 0xE7,
    F32x4Min              = 0xE8,
    F32x4Max              = 0xE9,
    F32x4PMin             = 0xEA,
    F32x4PMax             = 0xEB,

    // f64x2 ops
    F64x2Abs              = 0xEC,
    F64x2Neg              = 0xED,
    F64x2Sqrt             = 0xEF,
    F64x2Add              = 0xF0,
    F64x2Sub              = 0xF1,
    F64x2Mul              = 0xF2,
    F64x2Div              = 0xF3,
    F64x2Min              = 0xF4,
    F64x2Max              = 0xF5,
    F64x2PMin             = 0xF6,
    F64x2PMax             = 0xF7,

    // Conversions
    I32x4TruncSatF32x4S      = 0xF8,
    I32x4TruncSatF32x4U      = 0xF9,
    F32x4ConvertI32x4S       = 0xFA,
    F32x4ConvertI32x4U       = 0xFB,
    I32x4TruncSatF64x2SZero  = 0xFC,
    I32x4TruncSatF64x2UZero  = 0xFD,
    F64x2ConvertLowI32x4S    = 0xFE,
    F64x2ConvertLowI32x4U    = 0xFF,

    // Relaxed SIMD (0x100..0x113)
    I8x16RelaxedSwizzle             = 0x100,
    I32x4RelaxedTruncF32x4S         = 0x101,
    I32x4RelaxedTruncF32x4U         = 0x102,
    I32x4RelaxedTruncF64x2SZero     = 0x103,
    I32x4RelaxedTruncF64x2UZero     = 0x104,
    F32x4RelaxedMadd                = 0x105,
    F32x4RelaxedNmadd               = 0x106,
    F64x2RelaxedMadd                = 0x107,
    F64x2RelaxedNmadd               = 0x108,
    I8x16RelaxedLaneselect          = 0x109,
    I16x8RelaxedLaneselect          = 0x10A,
    I32x4RelaxedLaneselect          = 0x10B,
    I64x2RelaxedLaneselect          = 0x10C,
    F32x4RelaxedMin                 = 0x10D,
    F32x4RelaxedMax                 = 0x10E,
    F64x2RelaxedMin                 = 0x10F,
    F64x2RelaxedMax                 = 0x110,
    I16x8RelaxedQ15MulrS            = 0x111,
    I16x8RelaxedDotI8x16I7x16S      = 0x112,
    I32x4RelaxedDotI8x16I7x16AddS   = 0x113,
};

// Atomic 0xFE sub-opcodes
enum class AtomicOp : u32 {
    MemoryAtomicNotify     = 0x00,
    MemoryAtomicWait32     = 0x01,
    MemoryAtomicWait64     = 0x02,
    AtomicFence            = 0x03,
    I32AtomicLoad          = 0x10,
    I64AtomicLoad          = 0x11,
    I32AtomicLoad8U        = 0x12,
    I32AtomicLoad16U       = 0x13,
    I64AtomicLoad8U        = 0x14,
    I64AtomicLoad16U       = 0x15,
    I64AtomicLoad32U       = 0x16,
    I32AtomicStore         = 0x17,
    I64AtomicStore         = 0x18,
    I32AtomicStore8        = 0x19,
    I32AtomicStore16       = 0x1A,
    I64AtomicStore8        = 0x1B,
    I64AtomicStore16       = 0x1C,
    I64AtomicStore32       = 0x1D,
    I32AtomicRmwAdd        = 0x1E,
    I64AtomicRmwAdd        = 0x1F,
    I32AtomicRmwCmpxchg    = 0x48,
    I64AtomicRmwCmpxchg    = 0x49,
};

// Function body instruction emitter
class FuncBuilder {
public:
    explicit FuncBuilder(u32 num_params) : next_local_(num_params) {}

    // Declare a new local variable and return its index
    u32 AddLocal(ValType type);

    // Finalize into complete WASM function body (locals header + instructions + 0x0B end)
    std::vector<u8> Finish() const;

    // Control flow
    void Unreachable() { code_.EmitByte(0x00); }
    void Nop() { code_.EmitByte(0x01); }
    void Block(BlockType bt = BlockType::Empty) { code_.EmitByte(0x02); code_.EmitByte(static_cast<u8>(bt)); }
    void Loop(BlockType bt = BlockType::Empty) { code_.EmitByte(0x03); code_.EmitByte(static_cast<u8>(bt)); }
    void If(BlockType bt = BlockType::Empty) { code_.EmitByte(0x04); code_.EmitByte(static_cast<u8>(bt)); }
    void Else() { code_.EmitByte(0x05); }
    void End() { code_.EmitByte(0x0B); }
    void Br(u32 depth) { code_.EmitByte(0x0C); code_.EmitU32Leb(depth); }
    void BrIf(u32 depth) { code_.EmitByte(0x0D); code_.EmitU32Leb(depth); }
    void BrTable(std::span<const u32> targets, u32 default_target);
    void Return() { code_.EmitByte(0x0F); }
    void Call(u32 func_idx) { code_.EmitByte(0x10); code_.EmitU32Leb(func_idx); }
    void CallIndirect(u32 type_idx, u32 table_idx = 0) {
        code_.EmitByte(0x11);
        code_.EmitU32Leb(type_idx);
        code_.EmitU32Leb(table_idx);
    }
    void ReturnCall(u32 func_idx) { code_.EmitByte(0x12); code_.EmitU32Leb(func_idx); }
    void ReturnCallIndirect(u32 type_idx, u32 table_idx = 0) {
        code_.EmitByte(0x13);
        code_.EmitU32Leb(type_idx);
        code_.EmitU32Leb(table_idx);
    }

    // Parametric
    void Drop() { code_.EmitByte(0x1A); }
    void Select() { code_.EmitByte(0x1B); }
    void SelectTyped(ValType t) {
        code_.EmitByte(0x1C);
        code_.EmitU32Leb(1);
        code_.EmitByte(static_cast<u8>(t));
    }

    // Locals & Globals
    // LocalSet(kOnStack) leaves the value on the stack for the instruction that comes next
    static constexpr u32 kOnStack = ~0u;
    void LocalGet(u32 idx) {
        if (idx == last_set_local_ && code_.Size() == last_set_end_) {
            code_.SetByte(last_set_begin_, 0x22);  // set, get -> tee
            last_set_local_ = kOnStack;
            return;
        }
        code_.EmitByte(0x20); code_.EmitU32Leb(idx);
    }
    void LocalSet(u32 idx) {
        if (idx == kOnStack) return;
        last_set_begin_ = code_.Size();
        last_set_local_ = idx;
        code_.EmitByte(0x21); code_.EmitU32Leb(idx);
        last_set_end_ = code_.Size();
    }
    void LocalTee(u32 idx) { code_.EmitByte(0x22); code_.EmitU32Leb(idx); }
    void GlobalGet(u32 idx) { code_.EmitByte(0x23); code_.EmitU32Leb(idx); }
    void GlobalSet(u32 idx) { code_.EmitByte(0x24); code_.EmitU32Leb(idx); }

    // Memory64 + Multi-memory loads/stores (offset is u64 for memory64)
    void EmitMemArg(u32 align_log2, u64 offset, u32 mem_idx = 0);

    void I32Load(u32 align, u64 offset, u32 mem_idx = 0)    { code_.EmitByte(0x28); EmitMemArg(align, offset, mem_idx); }
    void I64Load(u32 align, u64 offset, u32 mem_idx = 0)    { code_.EmitByte(0x29); EmitMemArg(align, offset, mem_idx); }
    void F32Load(u32 align, u64 offset, u32 mem_idx = 0)    { code_.EmitByte(0x2A); EmitMemArg(align, offset, mem_idx); }
    void F64Load(u32 align, u64 offset, u32 mem_idx = 0)    { code_.EmitByte(0x2B); EmitMemArg(align, offset, mem_idx); }
    void I32Load8S(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x2C); EmitMemArg(align, offset, mem_idx); }
    void I32Load8U(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x2D); EmitMemArg(align, offset, mem_idx); }
    void I32Load16S(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x2E); EmitMemArg(align, offset, mem_idx); }
    void I32Load16U(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x2F); EmitMemArg(align, offset, mem_idx); }
    void I64Load8S(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x30); EmitMemArg(align, offset, mem_idx); }
    void I64Load8U(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x31); EmitMemArg(align, offset, mem_idx); }
    void I64Load16S(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x32); EmitMemArg(align, offset, mem_idx); }
    void I64Load16U(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x33); EmitMemArg(align, offset, mem_idx); }
    void I64Load32S(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x34); EmitMemArg(align, offset, mem_idx); }
    void I64Load32U(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x35); EmitMemArg(align, offset, mem_idx); }

    void I32Store(u32 align, u64 offset, u32 mem_idx = 0)   { code_.EmitByte(0x36); EmitMemArg(align, offset, mem_idx); }
    void I64Store(u32 align, u64 offset, u32 mem_idx = 0)   { code_.EmitByte(0x37); EmitMemArg(align, offset, mem_idx); }
    void F32Store(u32 align, u64 offset, u32 mem_idx = 0)   { code_.EmitByte(0x38); EmitMemArg(align, offset, mem_idx); }
    void F64Store(u32 align, u64 offset, u32 mem_idx = 0)   { code_.EmitByte(0x39); EmitMemArg(align, offset, mem_idx); }
    void I32Store8(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x3A); EmitMemArg(align, offset, mem_idx); }
    void I32Store16(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x3B); EmitMemArg(align, offset, mem_idx); }
    void I64Store8(u32 align, u64 offset, u32 mem_idx = 0)  { code_.EmitByte(0x3C); EmitMemArg(align, offset, mem_idx); }
    void I64Store16(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x3D); EmitMemArg(align, offset, mem_idx); }
    void I64Store32(u32 align, u64 offset, u32 mem_idx = 0) { code_.EmitByte(0x3E); EmitMemArg(align, offset, mem_idx); }

    void MemorySize(u32 mem_idx = 0) { code_.EmitByte(0x3F); code_.EmitU32Leb(mem_idx); }
    void MemoryGrow(u32 mem_idx = 0) { code_.EmitByte(0x40); code_.EmitU32Leb(mem_idx); }
    void MemoryCopy(u32 dst_mem = 0, u32 src_mem = 0) {
        code_.EmitByte(0xFC); code_.EmitU32Leb(10); code_.EmitU32Leb(dst_mem); code_.EmitU32Leb(src_mem);
    }
    void MemoryFill(u32 mem_idx = 0) {
        code_.EmitByte(0xFC); code_.EmitU32Leb(11); code_.EmitU32Leb(mem_idx);
    }

    // Constants
    void I32Const(i32 v) { code_.EmitByte(0x41); code_.EmitS32Leb(v); }
    void I32ConstU(u32 v) { I32Const(static_cast<i32>(v)); }
    void I64Const(i64 v) { code_.EmitByte(0x42); code_.EmitS64Leb(v); }
    void I64ConstU(u64 v) { I64Const(static_cast<i64>(v)); }
    void F32Const(f32 v) { code_.EmitByte(0x43); code_.EmitF32(v); }
    void F64Const(f64 v) { code_.EmitByte(0x44); code_.EmitF64(v); }

    // i32 comparisons
    void I32Eqz()  { code_.EmitByte(0x45); }
    void I32Eq()   { code_.EmitByte(0x46); }
    void I32Ne()   { code_.EmitByte(0x47); }
    void I32LtS()  { code_.EmitByte(0x48); }
    void I32LtU()  { code_.EmitByte(0x49); }
    void I32GtS()  { code_.EmitByte(0x4A); }
    void I32GtU()  { code_.EmitByte(0x4B); }
    void I32LeS()  { code_.EmitByte(0x4C); }
    void I32LeU()  { code_.EmitByte(0x4D); }
    void I32GeS()  { code_.EmitByte(0x4E); }
    void I32GeU()  { code_.EmitByte(0x4F); }

    // i64 comparisons
    void I64Eqz()  { code_.EmitByte(0x50); }
    void I64Eq()   { code_.EmitByte(0x51); }
    void I64Ne()   { code_.EmitByte(0x52); }
    void I64LtS()  { code_.EmitByte(0x53); }
    void I64LtU()  { code_.EmitByte(0x54); }
    void I64GtS()  { code_.EmitByte(0x55); }
    void I64GtU()  { code_.EmitByte(0x56); }
    void I64LeS()  { code_.EmitByte(0x57); }
    void I64LeU()  { code_.EmitByte(0x58); }
    void I64GeS()  { code_.EmitByte(0x59); }
    void I64GeU()  { code_.EmitByte(0x5A); }

    // f32 comparisons
    void F32Eq()   { code_.EmitByte(0x5B); }
    void F32Ne()   { code_.EmitByte(0x5C); }
    void F32Lt()   { code_.EmitByte(0x5D); }
    void F32Gt()   { code_.EmitByte(0x5E); }
    void F32Le()   { code_.EmitByte(0x5F); }
    void F32Ge()   { code_.EmitByte(0x60); }

    // f64 comparisons
    void F64Eq()   { code_.EmitByte(0x61); }
    void F64Ne()   { code_.EmitByte(0x62); }
    void F64Lt()   { code_.EmitByte(0x63); }
    void F64Gt()   { code_.EmitByte(0x64); }
    void F64Le()   { code_.EmitByte(0x65); }
    void F64Ge()   { code_.EmitByte(0x66); }

    // i32 arithmetic & bitwise
    void I32Clz()    { code_.EmitByte(0x67); }
    void I32Ctz()    { code_.EmitByte(0x68); }
    void I32Popcnt() { code_.EmitByte(0x69); }
    void I32Add()    { code_.EmitByte(0x6A); }
    void I32Sub()    { code_.EmitByte(0x6B); }
    void I32Mul()    { code_.EmitByte(0x6C); }
    void I32DivS()   { code_.EmitByte(0x6D); }
    void I32DivU()   { code_.EmitByte(0x6E); }
    void I32RemS()   { code_.EmitByte(0x6F); }
    void I32RemU()   { code_.EmitByte(0x70); }
    void I32And()    { code_.EmitByte(0x71); }
    void I32Or()     { code_.EmitByte(0x72); }
    void I32Xor()    { code_.EmitByte(0x73); }
    void I32Shl()    { code_.EmitByte(0x74); }
    void I32ShrS()   { code_.EmitByte(0x75); }
    void I32ShrU()   { code_.EmitByte(0x76); }
    void I32Rotl()   { code_.EmitByte(0x77); }
    void I32Rotr()   { code_.EmitByte(0x78); }

    // i64 arithmetic & bitwise
    void I64Clz()    { code_.EmitByte(0x79); }
    void I64Ctz()    { code_.EmitByte(0x7A); }
    void I64Popcnt() { code_.EmitByte(0x7B); }
    void I64Add()    { code_.EmitByte(0x7C); }
    void I64Sub()    { code_.EmitByte(0x7D); }
    void I64Mul()    { code_.EmitByte(0x7E); }
    void I64DivS()   { code_.EmitByte(0x7F); }
    void I64DivU()   { code_.EmitByte(0x80); }
    void I64RemS()   { code_.EmitByte(0x81); }
    void I64RemU()   { code_.EmitByte(0x82); }
    void I64And()    { code_.EmitByte(0x83); }
    void I64Or()     { code_.EmitByte(0x84); }
    void I64Xor()    { code_.EmitByte(0x85); }
    void I64Shl()    { code_.EmitByte(0x86); }
    void I64ShrS()   { code_.EmitByte(0x87); }
    void I64ShrU()   { code_.EmitByte(0x88); }
    void I64Rotl()   { code_.EmitByte(0x89); }
    void I64Rotr()   { code_.EmitByte(0x8A); }

    // f32 arithmetic
    void F32Abs()      { code_.EmitByte(0x8B); }
    void F32Neg()      { code_.EmitByte(0x8C); }
    void F32Ceil()     { code_.EmitByte(0x8D); }
    void F32Floor()    { code_.EmitByte(0x8E); }
    void F32Trunc()    { code_.EmitByte(0x8F); }
    void F32Nearest()  { code_.EmitByte(0x90); }
    void F32Sqrt()     { code_.EmitByte(0x91); }
    void F32Add()      { code_.EmitByte(0x92); }
    void F32Sub()      { code_.EmitByte(0x93); }
    void F32Mul()      { code_.EmitByte(0x94); }
    void F32Div()      { code_.EmitByte(0x95); }
    void F32Min()      { code_.EmitByte(0x96); }
    void F32Max()      { code_.EmitByte(0x97); }
    void F32Copysign() { code_.EmitByte(0x98); }

    // f64 arithmetic
    void F64Abs()      { code_.EmitByte(0x99); }
    void F64Neg()      { code_.EmitByte(0x9A); }
    void F64Ceil()     { code_.EmitByte(0x9B); }
    void F64Floor()    { code_.EmitByte(0x9C); }
    void F64Trunc()    { code_.EmitByte(0x9D); }
    void F64Nearest()  { code_.EmitByte(0x9E); }
    void F64Sqrt()     { code_.EmitByte(0x9F); }
    void F64Add()      { code_.EmitByte(0xA0); }
    void F64Sub()      { code_.EmitByte(0xA1); }
    void F64Mul()      { code_.EmitByte(0xA2); }
    void F64Div()      { code_.EmitByte(0xA3); }
    void F64Min()      { code_.EmitByte(0xA4); }
    void F64Max()      { code_.EmitByte(0xA5); }
    void F64Copysign() { code_.EmitByte(0xA6); }

    // Conversions & reinterpretations
    void I32WrapI64()        { EmitConversion(0xA7, 0xAD); }  // Undoes an extension right before it
    void I32TruncF32S()      { code_.EmitByte(0xA8); }
    void I32TruncF32U()      { code_.EmitByte(0xA9); }
    void I32TruncF64S()      { code_.EmitByte(0xAA); }
    void I32TruncF64U()      { code_.EmitByte(0xAB); }
    void I64ExtendI32S()     { code_.EmitByte(0xAC); }
    void I64ExtendI32U()     { EmitConversion(0xAD, 0); }
    void I64TruncF32S()      { code_.EmitByte(0xAE); }
    void I64TruncF32U()      { code_.EmitByte(0xAF); }
    void I64TruncF64S()      { code_.EmitByte(0xB0); }
    void I64TruncF64U()      { code_.EmitByte(0xB1); }
    void F32ConvertI32S()    { code_.EmitByte(0xB2); }
    void F32ConvertI32U()    { code_.EmitByte(0xB3); }
    void F32ConvertI64S()    { code_.EmitByte(0xB4); }
    void F32ConvertI64U()    { code_.EmitByte(0xB5); }
    void F32DemoteF64()      { code_.EmitByte(0xB6); }
    void F64ConvertI32S()    { code_.EmitByte(0xB7); }
    void F64ConvertI32U()    { code_.EmitByte(0xB8); }
    void F64ConvertI64S()    { code_.EmitByte(0xB9); }
    void F64ConvertI64U()    { code_.EmitByte(0xBA); }
    void F64PromoteF32()     { code_.EmitByte(0xBB); }
    // A reinterpretation right after its inverse cancels both
    void I32ReinterpretF32() { EmitConversion(0xBC, 0xBE); }
    void I64ReinterpretF64() { EmitConversion(0xBD, 0xBF); }
    void F32ReinterpretI32() { EmitConversion(0xBE, 0xBC); }
    void F64ReinterpretI64() { EmitConversion(0xBF, 0xBD); }

    // Sign-extension ops
    void I32Extend8S()  { code_.EmitByte(0xC0); }
    void I32Extend16S() { code_.EmitByte(0xC1); }
    void I64Extend8S()  { code_.EmitByte(0xC2); }
    void I64Extend16S() { code_.EmitByte(0xC3); }
    void I64Extend32S() { code_.EmitByte(0xC4); }

    // Saturating float-to-int truncations (0xFC prefix)
    void I32TruncSatF32S() { code_.EmitByte(0xFC); code_.EmitU32Leb(0); }
    void I32TruncSatF32U() { code_.EmitByte(0xFC); code_.EmitU32Leb(1); }
    void I32TruncSatF64S() { code_.EmitByte(0xFC); code_.EmitU32Leb(2); }
    void I32TruncSatF64U() { code_.EmitByte(0xFC); code_.EmitU32Leb(3); }
    void I64TruncSatF32S() { code_.EmitByte(0xFC); code_.EmitU32Leb(4); }
    void I64TruncSatF32U() { code_.EmitByte(0xFC); code_.EmitU32Leb(5); }
    void I64TruncSatF64S() { code_.EmitByte(0xFC); code_.EmitU32Leb(6); }
    void I64TruncSatF64U() { code_.EmitByte(0xFC); code_.EmitU32Leb(7); }

    // SIMD128 & Relaxed SIMD (0xFD prefix)
    void Simd(SimdOp op) {
        code_.EmitByte(0xFD);
        code_.EmitU32Leb(static_cast<u32>(op));
    }
    void SimdLane(SimdOp op, u8 lane) {
        code_.EmitByte(0xFD);
        code_.EmitU32Leb(static_cast<u32>(op));
        code_.EmitByte(lane);
    }
    void SimdMem(SimdOp op, u32 align, u64 offset, u32 mem_idx = 0) {
        code_.EmitByte(0xFD);
        code_.EmitU32Leb(static_cast<u32>(op));
        EmitMemArg(align, offset, mem_idx);
    }
    void V128Const(std::array<u8, 16> bytes) {
        code_.EmitByte(0xFD);
        code_.EmitU32Leb(static_cast<u32>(SimdOp::V128Const));
        code_.EmitBytes(bytes);
    }
    void V128ConstU64(u64 lo, u64 hi) {
        std::array<u8, 16> bytes{};
        std::memcpy(bytes.data(), &lo, 8);
        std::memcpy(bytes.data() + 8, &hi, 8);
        V128Const(bytes);
    }
    void V128ConstZero() {
        V128Const(std::array<u8, 16>{});
    }
    void I8x16Shuffle(std::array<u8, 16> lanes) {
        code_.EmitByte(0xFD);
        code_.EmitU32Leb(static_cast<u32>(SimdOp::I8x16Shuffle));
        code_.EmitBytes(lanes);
    }

    // Threads / Atomics (0xFE prefix)
    void AtomicFence() {
        code_.EmitByte(0xFE);
        code_.EmitU32Leb(static_cast<u32>(AtomicOp::AtomicFence));
        code_.EmitByte(0x00);
    }
    void AtomicMem(AtomicOp op, u32 align, u64 offset, u32 mem_idx = 0) {
        code_.EmitByte(0xFE);
        code_.EmitU32Leb(static_cast<u32>(op));
        EmitMemArg(align, offset, mem_idx);
    }

private:
    void EmitConversion(u8 opcode, u8 inverse) {
        if (last_conversion_ == inverse && code_.Size() == last_conversion_end_) {
            code_.PopByte();
            last_conversion_ = 0;
            return;
        }
        code_.EmitByte(opcode);
        last_conversion_ = opcode;
        last_conversion_end_ = code_.Size();
    }

    u8 last_conversion_ = 0;
    size_t last_conversion_end_ = 0;
    u32 next_local_ = 0;
    std::vector<ValType> locals_;
    ByteBuf code_;
    size_t last_set_begin_ = 0;
    size_t last_set_end_ = 0;      // 0 before the first LocalSet
    u32 last_set_local_ = kOnStack;
};

// Complete WebAssembly binary module builder
class ModuleWriter {
public:
    // Add or deduplicate a function type; returns type index
    u32 AddType(FuncType type);

    // Import declarations (order matters: function imports define func indices 0..N-1)
    u32 ImportFunc(std::string module, std::string name, u32 type_idx);
    u32 ImportMemory64(std::string module, std::string name, u64 min_pages,
                       bool has_max, u64 max_pages, bool shared);
    u32 ImportTable(std::string module, std::string name, ValType elem_type,
                    u32 min_elems, bool has_max = false, u32 max_elems = 0);

    // Defined functions (returns global WASM func index = num_imported_funcs + local_idx)
    u32 AddFunction(u32 type_idx, std::vector<u8> body);

    // Exports
    void AddExport(std::string name, ExportKind kind, u32 index);

    // Active element segment populating table 0 at constant i32 offset
    void AddActiveElemSegment(u32 table_idx, u32 offset, std::vector<u32> func_indices);

    // Custom section (e.g. "wasmnx.meta")
    void AddCustomSection(std::string name, std::vector<u8> payload);

    // Emit final WebAssembly binary module (const view or consuming zero-copy path)
    std::vector<u8> Finish() const;
    std::vector<u8> TakeBinary();

    u32 NumImportedFuncs() const { return num_imported_funcs_; }
    u32 NumDefinedFuncs() const { return static_cast<u32>(func_type_indices_.size()); }

private:
    static constexpr size_t kCodeChunkCapacity = 16ULL << 20;  // 16 MiB chunks (zero 2x realloc spikes)

    struct ImportEntry {
        enum class Kind : u8 { Func = 0, Table = 1, Memory = 2 };
        std::string module;
        std::string name;
        Kind kind;
        // Func
        u32 type_idx = 0;
        // Memory
        u8 mem_flags = 0;
        u64 mem_min = 0;
        u64 mem_max = 0;
        // Table
        ValType table_elem = ValType::FuncRef;
        u8 table_flags = 0;
        u32 table_min = 0;
        u32 table_max = 0;
    };

    struct ExportEntry {
        std::string name;
        ExportKind kind;
        u32 index;
    };

    struct ActiveElemSegment {
        u32 table_idx;
        u32 offset;
        std::vector<u32> func_indices;
    };

    struct CustomSection {
        std::string name;
        std::vector<u8> payload;
    };

    std::vector<u8> FinishImpl(bool consume);

    std::vector<FuncType> types_;
    std::vector<ImportEntry> imports_;
    u32 num_imported_funcs_ = 0;
    u32 num_imported_mems_ = 0;
    u32 num_imported_tables_ = 0;

    std::vector<u32> func_type_indices_;
    std::vector<std::vector<u8>> code_chunks_;
    u64 total_code_bytes_ = 0;
    std::vector<ExportEntry> exports_;
    std::vector<ActiveElemSegment> elem_segments_;
    std::vector<CustomSection> custom_sections_;
};

}  // namespace wasmnx::wasm
