#pragma once

#include <cstddef>
#include <cstdint>

#include "common/types.hpp"

namespace wasmnx::abi {

// ============================================================================
// Guest Virtual Address Space Layout (35-bit effective VA: [0 .. 32 GiB))
// Controlled by WasmNX Horizon kernel via svcGetInfo / ASLR.
// ============================================================================
inline constexpr u32 kVaBits = 35;
inline constexpr u64 kVaSize = 1ULL << kVaBits;           // 32 GiB
inline constexpr u32 kPageShift = 12;                     // 4 KiB pages
inline constexpr u64 kPageSize = 1ULL << kPageShift;      // 0x1000
inline constexpr u64 kPageMask = kPageSize - 1;           // 0xFFF
inline constexpr u64 kPageTableEntries = kVaSize >> kPageShift;  // 8,388,608 entries
inline constexpr u64 kPageTableBytes = kPageTableEntries * sizeof(u64);  // 64 MiB

// Region ranges reported to guest via svcGetInfo
inline constexpr VAddr kCodeRegionBase = 0x0000'0000'0800'0000ULL;   // 128 MiB .. 4 GiB
inline constexpr u64   kCodeRegionSize = 0x0000'0000'F800'0000ULL;
// Games with virtual address memory reserve 12 GiB of the alias region up front.
inline constexpr VAddr kAliasRegionBase = 0x0000'0001'0000'0000ULL;  // 4 GiB .. 20 GiB
inline constexpr u64   kAliasRegionSize = 0x0000'0004'0000'0000ULL;
inline constexpr VAddr kHeapRegionBase = 0x0000'0005'0000'0000ULL;   // 20 GiB .. 26 GiB
inline constexpr u64   kHeapRegionSize = 0x0000'0001'8000'0000ULL;
// The heap never grows past 4 GiB, so the end of its region is free for addresses the runtime hands out.
inline constexpr VAddr kHeapSpareBase = kHeapRegionBase + 0x0000'0001'0000'0000ULL;
inline constexpr VAddr kStackRegionBase = 0x0000'0006'8000'0000ULL;  // 26 GiB .. 28 GiB
inline constexpr u64   kStackRegionSize = 0x0000'0000'8000'0000ULL;
inline constexpr VAddr kTlsRegionBase = 0x0000'0007'0000'0000ULL;    // 28 GiB .. 30 GiB
inline constexpr u64   kTlsRegionSize = 0x0000'0000'8000'0000ULL;
inline constexpr VAddr kInterposeRegionBase = 0x0000'0007'FF00'0000ULL;  // Synthetic hook PCs
inline constexpr u64   kInterposeRegionSize = 0x0000'0000'00FF'0000ULL;

// Physical RAM layout inside WASM64 Memory 0 ("ram")
// [0x0000_0000 .. 0x0010_0000): reserved for runtime metadata & CpuContext pool (never mapped to guest VA)
inline constexpr PAddr kCpuContextPoolBase = 0x0000'0000'0001'0000ULL;  // 64 KiB offset
inline constexpr u64   kCpuContextStride   = 0x0000'0000'0000'0400ULL;  // 1 KiB per vCPU thread
inline constexpr u32   kMaxThreads         = 256;
inline constexpr PAddr kGuestPhysAllocBase = 0x0000'0000'0010'0000ULL;  // 1 MiB start of guest physical pages

// Page Table Entry (u64 in Memory 1 "pt" at index (va >> 12))
inline constexpr u64 kPteRead  = 1ULL << 0;
inline constexpr u64 kPteWrite = 1ULL << 1;
inline constexpr u64 kPteExec  = 1ULL << 2;
inline constexpr u64 kPteValid = 1ULL << 3;
inline constexpr u64 kPteDemandZero = 1ULL << 4;  // Reads as zero; moves to its own page on the first write
inline constexpr u64 kPteAddrMask = ~kPageMask;

// ============================================================================
// Per-thread vCPU state stored in Memory 0 ("ram") at ctx pointer
// Uniform WASM signature for every recompiled function: (param $ctx i64) -> ()
// ============================================================================
struct alignas(16) CpuContext {
    u64 x[31];             // 0x000..0x0F7: X0..X30
    u64 sp;                // 0x0F8: SP_EL0
    u64 pc;                // 0x100: Current/next guest PC
    u32 nzcv;              // 0x108: ARM PSTATE NZCV in bits [31:28] (N=31,Z=30,C=29,V=28)
    u32 fpcr;              // 0x10C: FPCR
    u32 fpsr;              // 0x110: FPSR
    u32 halt_reason;       // 0x114: 0=running, 1=exit, 2=trap/brk, 3=yield/wait, 4=unmapped
    u64 tpidr_el0;         // 0x118: TPIDR_EL0
    u64 tpidrro_el0;       // 0x120: TPIDRRO_EL0 (Horizon TLS base)
    u64 exclusive_addr;    // 0x128: Exclusive monitor address
    u64 exclusive_val_lo;  // 0x130: Exclusive monitor low 64 bits
    u64 exclusive_val_hi;  // 0x138: Exclusive monitor high 64 bits
    u32 exclusive_state;   // 0x140: 0=open, 1=active
    u32 thread_id;         // 0x144: Horizon thread slot index
    u64 dczid_el0;         // 0x148: Cache zero ID (4 -> 64-byte DC ZVA)
    alignas(16) u8 v[32][16];  // 0x150..0x34F: V0..V31 (little-endian 128-bit NEON regs)
};

inline constexpr u32 kOffX           = 0x000;
inline constexpr u32 kOffSp          = 0x0F8;
inline constexpr u32 kOffPc          = 0x100;
inline constexpr u32 kOffNzcv        = 0x108;
inline constexpr u32 kOffFpcr        = 0x10C;
inline constexpr u32 kOffFpsr        = 0x110;
inline constexpr u32 kOffHaltReason  = 0x114;
inline constexpr u32 kOffTpidr       = 0x118;
inline constexpr u32 kOffTpidrro     = 0x120;
inline constexpr u32 kOffExclAddr    = 0x128;
inline constexpr u32 kOffExclValLo   = 0x130;
inline constexpr u32 kOffExclValHi   = 0x138;
inline constexpr u32 kOffExclState   = 0x140;
inline constexpr u32 kOffThreadId    = 0x144;
inline constexpr u32 kOffDczid       = 0x148;
inline constexpr u32 kOffV           = 0x150;

static_assert(offsetof(CpuContext, x) == kOffX);
static_assert(offsetof(CpuContext, sp) == kOffSp);
static_assert(offsetof(CpuContext, pc) == kOffPc);
static_assert(offsetof(CpuContext, nzcv) == kOffNzcv);
static_assert(offsetof(CpuContext, fpcr) == kOffFpcr);
static_assert(offsetof(CpuContext, fpsr) == kOffFpsr);
static_assert(offsetof(CpuContext, halt_reason) == kOffHaltReason);
static_assert(offsetof(CpuContext, tpidr_el0) == kOffTpidr);
static_assert(offsetof(CpuContext, tpidrro_el0) == kOffTpidrro);
static_assert(offsetof(CpuContext, exclusive_addr) == kOffExclAddr);
static_assert(offsetof(CpuContext, exclusive_val_lo) == kOffExclValLo);
static_assert(offsetof(CpuContext, exclusive_val_hi) == kOffExclValHi);
static_assert(offsetof(CpuContext, exclusive_state) == kOffExclState);
static_assert(offsetof(CpuContext, thread_id) == kOffThreadId);
static_assert(offsetof(CpuContext, dczid_el0) == kOffDczid);
static_assert(offsetof(CpuContext, v) == kOffV);
static_assert(sizeof(CpuContext) == 0x350);

// Per-thread runtime scratch area inside kCpuContextStride (0x350..0x3FF, outside CpuContext):
//   0x350..0x37F: NEON VecHelper scratch slots (3 x v128: rd, rn, rm)
//   0x380..0x383: Cooperative loop back-edge yield fuel counter (u32, PageTable mode)
//   0x384..0x387: 1 while a core worker executes the thread, 0 while it is suspended (u32, atomic)
//   0x388..0x38B: 1 while svcSetThreadActivity has the thread paused (u32, atomic)
inline constexpr u32 kOffYieldFuel   = 0x380;
inline constexpr u32 kOffExecuting   = 0x384;
inline constexpr u32 kOffPaused      = 0x388;
static_assert(kOffYieldFuel >= sizeof(CpuContext) && kOffYieldFuel + sizeof(u32) <= kCpuContextStride);

// Halt reason codes
enum class HaltReason : u32 {
    None     = 0,
    Exit     = 1,
    Break    = 2,
    Yield    = 3,
    MemFault = 4,
    Unimpl   = 5,
};

// Recompiler memory addressing mode
enum class MemoryMode : u32 {
    PageTable = 0,  // Full Horizon 35-bit VA -> 4 KiB flat page table in Memory 1 ("pt")
    Direct    = 1,  // Direct linear offset into Memory 0 ("ram") for standalone tests
};

// ============================================================================
// Standard WASM import indices & names for every recompiled NSO module
// Module namespace: "env"
// ============================================================================
inline constexpr const char* kImportModule = "env";
inline constexpr const char* kImportRam    = "ram";       // Memory 0 (i64, shared)
inline constexpr const char* kImportPt     = "pt";        // Memory 1 (i64, shared)
inline constexpr const char* kImportTable  = "dispatch";  // Table 0 (funcref)

// Imported host helper function indices (in order of declaration in every emitted .wasm)
enum class HostImport : u32 {
    Svc            = 0,  // (ctx: i64, imm: i32) -> ()
    ResolvePc      = 1,  // (pc: i64) -> i32 (dispatch table slot)
    Interpose      = 2,  // (ctx: i64, hook_id: i32) -> ()
    MemReadSlow    = 3,  // (ctx: i64, va: i64, size: i32) -> i64
    MemWriteSlow   = 4,  // (ctx: i64, va: i64, val: i64, size: i32) -> ()
    MemRead128     = 5,  // (ctx: i64, va: i64) -> v128
    MemWrite128    = 6,  // (ctx: i64, va: i64, val: v128) -> ()
    ExclRead       = 7,  // (ctx: i64, va: i64, size: i32) -> i64
    ExclWrite      = 8,  // (ctx: i64, va: i64, val: i64, size: i32) -> i32 (0=success, 1=fail)
    ExclRead128    = 9,  // (ctx: i64, va: i64) -> v128
    ExclWrite128   = 10, // (ctx: i64, va: i64, lo: i64, hi: i64) -> i32
    ExclClear      = 11, // (ctx: i64) -> ()
    GetCntpct      = 12, // (ctx: i64) -> i64
    DataCacheOp    = 13, // (ctx: i64, va: i64, op: i32) -> ()
    Exception      = 14, // (ctx: i64, pc: i64, exc: i32) -> ()
    FallbackBlock  = 15, // (ctx: i64, pc: i64) -> ()
    FpHelper       = 16, // (ctx: i64, op: i32, a: i64, b: i64, c: i64) -> i64
    VecHelper      = 17, // (ctx: i64, op: i32, rd: i32, rn: i32, rm: i32, imm: i32) -> ()
    Count          = 18,
};

// Complex FP / Crypto scalar helper sub-opcodes (HostImport::FpHelper)
// Vector instructions without a short WASM equivalent. The operands are slots of CpuContext::v.
// Unless noted, imm is the element size in bytes and the result is rd = op(rn, rm).
enum class VecHelperOp : u32 {
    AesEncryptRound = 1,        // rd = ShiftRows(SubBytes(rn))
    AesDecryptRound,            // rd = InvShiftRows(InvSubBytes(rn))
    AesMixColumns,              // rd = MixColumns(rn)
    AesInvMixColumns,           // rd = InvMixColumns(rn)
    PolynomialMultiply,         // PMUL on bytes
    PolynomialMultiplyLong,     // PMULL on the low halves of 1 or 8 byte elements
    RoundingShiftLeftSigned,    // SRSHL
    RoundingShiftLeftUnsigned,  // URSHL
    AccumulateUnsigned,         // SUQADD: unsigned rn + signed accumulator rm, saturated
    AccumulateSigned,           // USQADD: signed rn + unsigned accumulator rm, saturated
    DoublingMultiplyLong,       // SQDMULL on the low halves
    SaturatedAbs64,             // SQABS on rn
    SaturatedNeg64,             // SQNEG on rn
    RecipEstimate,              // URECPE on rn
    RecipSqrtEstimate,          // URSQRTE on rn
    FpMultiplyExtended,         // FMULX: 0 * infinity is 2
};

enum class FpHelperOp : u32 {
    Crc32B = 1,
    Crc32H = 2,
    Crc32W = 3,
    Crc32X = 4,
    Crc32CB = 5,
    Crc32CH = 6,
    Crc32CW = 7,
    Crc32CX = 8,
    F32RecipEstimate = 10,
    F64RecipEstimate = 11,
    F32RecipStepFused = 12,
    F64RecipStepFused = 13,
    F32RSqrtEstimate = 14,
    F64RSqrtEstimate = 15,
    F32RSqrtStepFused = 16,
    F64RSqrtStepFused = 17,
    F32RecipExponent = 18,
    F64RecipExponent = 19,
    F16ToF32 = 20,
    F32ToF16 = 21,
    F16ToF64 = 22,
    F64ToF16 = 23,
    F32MulAdd = 24,
    F64MulAdd = 25,
    F32RoundInt = 26,
    F64RoundInt = 27,
    F32ToFixedS32 = 28,
    F32ToFixedU32 = 29,
    F32ToFixedS64 = 30,
    F32ToFixedU64 = 31,
    F64ToFixedS32 = 32,
    F64ToFixedU32 = 33,
    F64ToFixedS64 = 34,
    F64ToFixedU64 = 35,
    F32Compare = 36,
    F64Compare = 37,
    F32Max = 38,
    F32Min = 39,
    F64Max = 40,
    F64Min = 41,
    F32MaxNumeric = 42,
    F32MinNumeric = 43,
    F64MaxNumeric = 44,
    F64MinNumeric = 45,
};

// Reserved Interpose hook IDs (well-known ranges)
inline constexpr u32 kHookNvnBootstrapLoader = 1;
inline constexpr u32 kHookNvnBase            = 0x1000;  // 0x1000..0x1FFF: NVN API exports
inline constexpr u32 kHookLibcBase           = 0x2000;  // 0x2000..0x20FF: memcpy/memset/memmove/strlen
inline constexpr u32 kHookEglGlesBase        = 0x3000;  // 0x3000..0x3FFF: EGL + OpenGL ES / GL API exports
inline constexpr u32 kHookVulkanBase         = 0x4000;  // 0x4000..0x4FFF: Vulkan 1.1 + VK_NN_vi_surface API exports

}  // namespace wasmnx::abi
