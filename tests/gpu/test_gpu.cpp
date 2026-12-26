#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/gpu_cmd.hpp"
#include "gpu/gles/gles_runtime.hpp"
#include "gpu/nvn/gpu_cmd_writer.hpp"
#include "gpu/nvn/nvn_dispatcher.hpp"
#include "gpu/nvn/nvn_mem.hpp"
#include "gpu/nvn/nvn_types.hpp"
#include "gpu/nvn/slice_cache.hpp"
#include "gpu/shader/maxwell_decoder.hpp"
#include "gpu/shader/wgsl_compiler.hpp"
#include "gpu/texture/bc_transcoder.hpp"
#include "gpu/texture/bcn_encoder.hpp"
#include "gpu/texture/block_linear.hpp"
#ifdef WASMNX_HAS_BCN_TESTS
#include "bc7decomp.h"
#include "rgbcx.h"
#endif

using namespace wasmnx;
using namespace wasmnx::gpu;

namespace {

int g_failures = 0;
bool g_dump_wgsl = false;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        auto _a = (a);                                                                         \
        auto _b = (b);                                                                         \
        if (_a != _b) {                                                                        \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #a << " (" << _a  \
                      << ") != " << #b << " (" << _b << ")\n";                                 \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

// Helper to pack Maxwell 64-bit instructions into 32-byte bundles (sched word at +0, 3 insns at +8/+16/+24)
std::vector<u8> PackMaxwellCode(const std::vector<u64>& insns, const std::vector<u8>* sph = nullptr) {
    std::vector<u8> out;
    if (sph) {
        out.insert(out.end(), sph->begin(), sph->end());
    }
    auto push_u64 = [&](u64 v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<u8>((v >> (i * 8)) & 0xFFu));
    };
    for (size_t i = 0; i < insns.size(); ++i) {
        if (i % 3 == 0) {
            push_u64(0x001FC800FE2007E0ULL);  // Standard Maxwell scheduling control word
        }
        push_u64(insns[i]);
    }
    // Pad trailing bundle if needed
    while ((out.size() - (sph ? sph->size() : 0)) % 32 != 0) {
        push_u64(0x50B0000000070F00ULL);  // NOP
    }
    return out;
}

// Maxwell SASS instruction encoders (exact bitfields verified against maxwell.inc & translate/impl/)
constexpr u64 EncPred(u32 pred = 7, bool neg = false) {
    return static_cast<u64>((pred & 7u) | (neg ? 8u : 0u)) << 16;
}

// ALD R[rd] (sz: 0=B32, 1=B64, 2=B96, 3=B128), a[offset]
constexpr u64 EncALD(u32 rd, u32 attr_byte_offset, u32 sz = 3, u32 pred = 7) {
    return (0xEFD8ULL << 48) | (static_cast<u64>(sz & 3u) << 47) |
           (static_cast<u64>(255u) << 39) | (static_cast<u64>(attr_byte_offset & 0x3FFu) << 20) |
           EncPred(pred) | (static_cast<u64>(255u) << 8) | (rd & 0xFFu);
}

// AST a[offset], R[rs]
constexpr u64 EncAST(u32 rs, u32 attr_byte_offset, u32 sz = 3, u32 pred = 7) {
    return (0xEFF0ULL << 48) | (static_cast<u64>(sz & 3u) << 47) |
           (static_cast<u64>(255u) << 39) | (static_cast<u64>(attr_byte_offset & 0x3FFu) << 20) |
           EncPred(pred) | (static_cast<u64>(255u) << 8) | (rs & 0xFFu);
}

// IPA R[rd], a[attr_index] (pass mode)
constexpr u64 EncIPA(u32 rd, u32 attr_index, u32 pred = 7) {
    return (0xE000ULL << 48) | (static_cast<u64>(attr_index & 0xFFu) << 30) |
           EncPred(pred) | (static_cast<u64>(255u) << 8) | (rd & 0xFFu);
}

// LDC.32 R[rd], c[bank][offset]
constexpr u64 EncLDC(u32 rd, u32 bank, u32 byte_offset, u32 ra = 255, u32 sz = 4, u32 pred = 7) {
    return (0xEF90ULL << 48) | (static_cast<u64>(sz & 7u) << 48) |
           (static_cast<u64>(bank & 0x1Fu) << 36) | (static_cast<u64>(byte_offset & 0xFFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// FADD (cbuf) R[rd], R[ra], c[bank][byte_off]
constexpr u64 EncFADD_cbuf(u32 rd, u32 ra, u32 bank, u32 byte_off, bool sat = false, u32 pred = 7) {
    return (0x4C58ULL << 48) | (sat ? (1ULL << 50) : 0ULL) |
           (static_cast<u64>(bank & 0x1Fu) << 34) | (static_cast<u64>((byte_off / 4u) & 0x3FFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// FMUL (reg) R[rd], R[ra], R[rb]
constexpr u64 EncFMUL_reg(u32 rd, u32 ra, u32 rb, bool sat = false, u32 pred = 7) {
    return (0x5C68ULL << 48) | (sat ? (1ULL << 50) : 0ULL) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// FFMA (reg) R[rd], R[ra], R[rb], R[rc]
constexpr u64 EncFFMA_reg(u32 rd, u32 ra, u32 rb, u32 rc, u32 pred = 7) {
    return (0x5980ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// FSETP.LT.AND P[pa], P[pb], R[ra], R[rb], PT
constexpr u64 EncFSETP_reg(u32 pa, u32 pb, u32 ra, u32 rb, u32 cmp_op = 1, u32 pred = 7) {
    return (0x5BB0ULL << 48) | (static_cast<u64>(cmp_op & 0xFu) << 48) |
           (static_cast<u64>(7u) << 39) | (static_cast<u64>(rb & 0xFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) |
           (static_cast<u64>(pa & 7u) << 3) | (pb & 7u);
}

// MOV32I R[rd], imm32
constexpr u64 EncMOV32I(u32 rd, u32 imm32, u32 pred = 7) {
    return (0x0100ULL << 48) | (static_cast<u64>(imm32) << 20) |
           EncPred(pred) | (0xFULL << 12) | (rd & 0xFFu);
}

// TEX.2D R[rd], R[coord], cbuf_off, mask=0xF
constexpr u64 EncTEX_2D(u32 rd, u32 coord_reg, u32 cbuf_byte_off, u32 mask = 0xFu, u32 pred = 7) {
    return (0xC000ULL << 48) | (static_cast<u64>((cbuf_byte_off / 4u) & 0x1FFFu) << 36) |
           (static_cast<u64>(mask & 0xFu) << 31) | (static_cast<u64>(2u) << 28) |
           EncPred(pred) | (static_cast<u64>(coord_reg & 0xFFu) << 8) | (rd & 0xFFu);
}

// S2R R[rd], SR[sr]
constexpr u64 EncS2R(u32 rd, u32 sr, u32 pred = 7) {
    return (0xF0C8ULL << 48) | (static_cast<u64>(sr & 0xFFu) << 20) | EncPred(pred) | (rd & 0xFFu);
}

// IADD (reg) R[rd], R[ra], R[rb]
constexpr u64 EncIADD_reg(u32 rd, u32 ra, u32 rb, u32 pred = 7) {
    return (0x5C10ULL << 48) | (static_cast<u64>(rb & 0xFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// SHL (imm) R[rd], R[ra], imm
constexpr u64 EncSHL_imm(u32 rd, u32 ra, u32 shift, u32 pred = 7) {
    return (0x3848ULL << 48) | (static_cast<u64>(shift & 0x7FFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// MUFU R[rd], R[ra], op (8=SQRT, 4=RCP)
constexpr u64 EncMUFU(u32 rd, u32 ra, u32 mufu_op, u32 pred = 7) {
    return (0x5080ULL << 48) | (static_cast<u64>(mufu_op & 0xFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// LDG.32 R[rd], [R[ra] + off]
constexpr u64 EncLDG32(u32 rd, u32 ra, i32 off = 0, u32 pred = 7) {
    return (0xEED0ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFF) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// STG.32 [R[ra] + off], R[rs]
constexpr u64 EncSTG32(u32 rs, u32 ra, i32 off = 0, u32 pred = 7) {
    return (0xEED8ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFF) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rs & 0xFFu);
}

// BAR.SYNC 0
constexpr u64 EncBAR(u32 pred = 7) {
    return (0xF0A8ULL << 48) | EncPred(pred);
}

// POPC (reg) R[rd], R[rb]
constexpr u64 EncPOPC_reg(u32 rd, u32 rb, u32 pred = 7) {
    return (0x5C08ULL << 48) | (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) | (rd & 0xFFu);
}

// FLO (reg) R[rd], R[rb]
constexpr u64 EncFLO_reg(u32 rd, u32 rb, u32 pred = 7) {
    return (0x5C30ULL << 48) | (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) | (rd & 0xFFu);
}

// BFE (imm) R[rd], R[ra], pack
constexpr u64 EncBFE_imm(u32 rd, u32 ra, u32 pack, u32 pred = 7) {
    return (0x3800ULL << 48) | (static_cast<u64>(pack & 0x7FFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// LOP3 (reg) R[rd], R[ra], R[rb], R[rc], lut
constexpr u64 EncLOP3_reg(u32 rd, u32 ra, u32 rb, u32 rc, u32 lut, u32 pred = 7) {
    return (0x5BE0ULL << 48) | (7ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(lut & 0xFFu) << 28) | (static_cast<u64>(rb & 0xFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// BRA rel_offset (predicated or unconditional)
constexpr u64 EncBRA(i32 rel_bytes, u32 pred = 7, bool neg = false) {
    return (0xE240ULL << 48) | (static_cast<u64>(rel_bytes & 0xFFFFFF) << 20) | EncPred(pred, neg) | 0xFu;
}

// SSY rel_offset
constexpr u64 EncSSY(i32 rel_bytes, u32 pred = 7) {
    return (0xE290ULL << 48) | (static_cast<u64>(rel_bytes & 0xFFFFFF) << 20) | EncPred(pred);
}

// SYNC
constexpr u64 EncSYNC(u32 pred = 7) {
    return (0xF0F8ULL << 48) | EncPred(pred) | 0xFu;
}

// IADD3 (reg) R[rd], R[ra], R[rb], R[rc]
constexpr u64 EncIADD3_reg(u32 rd, u32 ra, u32 rb, u32 rc, u32 pred = 7) {
    return (0x5CC0ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// ISCADD (reg) R[rd], R[ra], R[rb], scale
constexpr u64 EncISCADD_reg(u32 rd, u32 ra, u32 rb, u32 scale, u32 pred = 7) {
    return (0x5C18ULL << 48) | (static_cast<u64>(scale & 0x1Fu) << 39) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// XMAD (reg) R[rd], R[ra], R[rb], R[rc]
constexpr u64 EncXMAD_reg(u32 rd, u32 ra, u32 rb, u32 rc, u32 pred = 7) {
    return (0x5B00ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// SHF.R (imm) R[rd], R[ra], shift, R[rc]
constexpr u64 EncSHF_r_imm(u32 rd, u32 ra, u32 shift, u32 rc, u32 pred = 7) {
    return (0x38F8ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(shift & 0x7FFFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// BFI (imm) R[rd], R[ra], pack, R[rc] (bit 56 = 0 for positive imm20)
constexpr u64 EncBFI_imm(u32 rd, u32 ra, u32 pack, u32 rc, u32 pred = 7) {
    return (0x36F0ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(pack & 0x7FFFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// SEL (reg) R[rd], R[ra], R[rb], P[p]
constexpr u64 EncSEL_reg(u32 rd, u32 ra, u32 rb, u32 p, u32 pred = 7) {
    return (0x5CA0ULL << 48) | (static_cast<u64>(p & 7u) << 39) |
           (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// PSETP.AND.AND P[pa], P[pb], P[p1], P[p2], P[p3]
constexpr u64 EncPSETP(u32 pa, u32 pb, u32 p1, u32 p2, u32 p3 = 7, u32 pred = 7) {
    return (0x5090ULL << 48) | (static_cast<u64>(p3 & 7u) << 39) |
           (static_cast<u64>(p2 & 7u) << 29) | EncPred(pred) |
           (static_cast<u64>(p1 & 7u) << 12) | (static_cast<u64>(pa & 7u) << 3) | (pb & 7u);
}

// F2I.S32.F32 (reg) R[rd], R[rb]
constexpr u64 EncF2I_reg(u32 rd, u32 rb, u32 pred = 7) {
    return (0x5CB0ULL << 48) | (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (1ULL << 12) | (2ULL << 10) | (2ULL << 8) | (rd & 0xFFu);
}

// I2F.F32.S32 (reg) R[rd], R[rb]
constexpr u64 EncI2F_reg(u32 rd, u32 rb, u32 pred = 7) {
    return (0x5CB8ULL << 48) | (static_cast<u64>(rb & 0xFFu) << 20) | EncPred(pred) |
           (1ULL << 13) | (2ULL << 10) | (2ULL << 8) | (rd & 0xFFu);
}

// PRMT (imm) R[rd], R[ra], imm, R[rc] (bit 56 = 0 for positive imm20)
constexpr u64 EncPRMT_imm(u32 rd, u32 ra, u32 sel, u32 rc, u32 pred = 7) {
    return (0x36C0ULL << 48) | (static_cast<u64>(rc & 0xFFu) << 39) |
           (static_cast<u64>(sel & 0xFFFFu) << 20) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// LDL.32 / STL.32 / LDS.32 / STS.32
constexpr u64 EncLDL32(u32 rd, u32 ra, u32 off, u32 pred = 7) {
    return (0xEF40ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}
constexpr u64 EncSTL32(u32 rs, u32 ra, u32 off, u32 pred = 7) {
    return (0xEF50ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rs & 0xFFu);
}
constexpr u64 EncLDS32(u32 rd, u32 ra, u32 off, u32 pred = 7) {
    return (0xEF48ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}
constexpr u64 EncSTS32(u32 rs, u32 ra, u32 off, u32 pred = 7) {
    return (0xEF58ULL << 48) | (4ULL << 48) | (static_cast<u64>(off & 0xFFFFFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rs & 0xFFu);
}

// TEXS.2D R[rd], R[rd_b], R[ra], R[rb], cbuf_off
constexpr u64 EncTEXS_2D(u32 rd, u32 rd_b, u32 ra, u32 rb, u32 cbuf_byte_off, u32 pred = 7) {
    return (0xD000ULL << 48) | (1ULL << 53) | (4ULL << 50) |
           (static_cast<u64>((cbuf_byte_off / 4u) & 0x1FFFu) << 36) |
           (static_cast<u64>(rd_b & 0xFFu) << 28) | (static_cast<u64>(rb & 0xFFu) << 20) |
           EncPred(pred) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// TXQ.DIM R[rd], R[ra], cbuf_off, mask=0xF
constexpr u64 EncTXQ(u32 rd, u32 ra, u32 cbuf_byte_off, u32 pred = 7) {
    return (0xDF48ULL << 48) | (static_cast<u64>((cbuf_byte_off / 4u) & 0x1FFFu) << 36) |
           (0xFULL << 31) | (1ULL << 22) | EncPred(pred) |
           (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
}

// KIL (predicated discard)
constexpr u64 EncKIL(u32 pred = 7, bool neg = false) {
    return (0xE330ULL << 48) | EncPred(pred, neg) | 0xFu;
}

// EXIT
constexpr u64 EncEXIT(u32 pred = 7, bool neg = false) {
    return (0xE300ULL << 48) | EncPred(pred, neg) | 0xFu;
}

// ============================================================================
// Test 1: Tegra Block Linear Size & Swizzle/Deswizzle Roundtrips
// ============================================================================
void TestBlockLinear() {
    std::cout << "[TEST] Tegra Block Linear size & swizzle/deswizzle roundtrips...\n";

    struct Case {
        const char* name;
        BlockLinearSurfaceDesc desc;
    };

    std::vector<Case> cases = {
        {"RGBA8 64x64",       {64, 64, 1, 1, 1, 1, 1, 4, 1u << GetOptimalGobYLog2(64), 1, 1}},
        {"RGBA8 1280x720",    {1280, 720, 1, 1, 1, 1, 1, 4, 1u << GetOptimalGobYLog2(720), 1, 1}},
        {"RGBA8 37x19 NPOT",  {37, 19, 1, 1, 1, 1, 1, 4, 1u << GetOptimalGobYLog2(19), 1, 1}},
        {"RGBA8 65x9 Edge",   {65, 9, 1, 1, 1, 1, 1, 4, 1u << GetOptimalGobYLog2(9), 1, 1}},
        {"RGBA8 63x7 Small",  {63, 7, 1, 1, 1, 1, 1, 4, 1u << GetOptimalGobYLog2(7), 1, 1}},
        {"RGBA8 128x64 Mip4", {128, 64, 1, 4, 2, 1, 1, 4, 1u << GetOptimalGobYLog2(64), 1, 1}},
        {"RGBA8 3D 16x16x8",  {16, 16, 8, 2, 1, 1, 1, 4, 1, 1u << GetOptimalGobZLog2(8), 1}},
        {"BC3 128x64 Mip3",   {128, 64, 1, 3, 1, 4, 4, 16, 1u << GetOptimalGobYLog2(16), 1, 1}},
        {"BC3 100x60 NPOT",   {100, 60, 1, 1, 1, 4, 4, 16, 1u << GetOptimalGobYLog2(15), 1, 1}},
        {"ASTC4x4 64x64",     {64, 64, 1, 2, 1, 4, 4, 16, 1u << GetOptimalGobYLog2(16), 1, 1}},
        {"ASTC8x8 128x128",   {128, 128, 1, 1, 1, 8, 8, 16, 1u << GetOptimalGobYLog2(16), 1, 1}},
    };

    // Check canonical 1280x720 RGBA8 size (gob_y=4 -> 16 GOBs tall = 128 rows per block; 720->6 blocks; width 1280*4/64=80 GOBs; 80*6*16*512 = 3,932,160)
    const auto sz_720p = CalculateBlockLinearSize(1280, 720, 1, 1, 1, 1, 1, 4, 16, 1, 1);
    EXPECT_EQ(sz_720p.total_size, 3932160ULL);

    // Brute-force per-byte reference swizzle using exact BlockLinearLayout::GetOffsetWithLineOffset bit formula
    auto ref_swizzle_level = [](const std::vector<u8>& src, std::vector<u8>& dst,
                                const BlockLinearSurfaceDesc& desc, const BlockLinearSizeInfo& sz_info,
                                u32 level, u32 layer) {
        const u32 lw = std::max(1u, desc.width >> level);
        const u32 lh = std::max(1u, desc.height >> level);
        const u32 ld = desc.depth > 1 ? std::max(1u, desc.depth >> level) : 1u;
        const auto [gy, gz] = GetMipGobBlockSizes(lh, ld, desc.block_height, desc.gob_blocks_in_y, desc.gob_blocks_in_z, level);
        const u32 wb = DivRoundUp(lw, desc.block_width);
        const u32 hb = DivRoundUp(lh, desc.block_height);
        const u32 bpb = desc.bytes_per_block;
        const u32 row_bytes = wb * bpb;
        const u64 base_off = sz_info.is_3d ? static_cast<u64>(sz_info.GetMipOffset(level))
                                           : sz_info.GetSubresourceOffset(layer, level);
        BlockLinearLayout layout(wb, hb, gy, gz, bpb);
        for (u32 z = 0; z < ld; ++z) {
            for (u32 y = 0; y < hb; ++y) {
                for (u32 xb = 0; xb < row_bytes; ++xb) {
                    const u32 bl_off = layout.GetOffsetWithLineOffset(xb, y, z);
                    const size_t lin_off = (static_cast<size_t>(z) * hb + y) * row_bytes + xb;
                    dst[static_cast<size_t>(base_off) + bl_off] = src[lin_off];
                }
            }
        }
    };

    for (const auto& tc : cases) {
        const auto sz = CalculateBlockLinearSize(
            tc.desc.width, tc.desc.height, tc.desc.depth, tc.desc.levels, tc.desc.layers,
            tc.desc.block_width, tc.desc.block_height, tc.desc.bytes_per_block,
            tc.desc.gob_blocks_in_y, tc.desc.gob_blocks_in_z, tc.desc.gob_blocks_in_tile_x);
        EXPECT_TRUE(sz.total_size > 0);
        EXPECT_EQ(sz.total_size % kGobSize, 0ULL);

        std::vector<u8> bl_fast(static_cast<size_t>(sz.total_size), 0xCC);
        std::vector<u8> bl_ref(static_cast<size_t>(sz.total_size), 0xCC);
        for (u32 layer = 0; layer < tc.desc.layers; ++layer) {
            for (u32 level = 0; level < tc.desc.levels; ++level) {
                const u32 lw = std::max(1u, tc.desc.width >> level);
                const u32 lh = std::max(1u, tc.desc.height >> level);
                const u32 ld = tc.desc.depth > 1 ? std::max(1u, tc.desc.depth >> level) : 1u;
                const u32 wb = DivRoundUp(lw, tc.desc.block_width);
                const u32 hb = DivRoundUp(lh, tc.desc.block_height);
                const size_t lin_bytes = static_cast<size_t>(wb) * hb * ld * tc.desc.bytes_per_block;

                std::vector<u8> src(lin_bytes);
                for (size_t i = 0; i < lin_bytes; ++i) {
                    src[i] = static_cast<u8>((i * 37u + level * 13u + layer * 71u + 5u) & 0xFFu);
                }
                SwizzleBlockLinearLevel(src, bl_fast, tc.desc, level, layer);
                ref_swizzle_level(src, bl_ref, tc.desc, sz, level, layer);
                EXPECT_TRUE(bl_fast == bl_ref);

                std::vector<u8> dst(lin_bytes, 0);
                DeswizzleBlockLinearLevel(bl_fast, dst, tc.desc, level, layer);
                EXPECT_TRUE(src == dst);
            }
        }
    }

    // Quick throughput check on 1280x720 RGBA8 (3.6864 MB)
    {
        BlockLinearSurfaceDesc d720{1280, 720, 1, 1, 1, 1, 1, 4, 16, 1, 1};
        std::vector<u8> lin_in(1280 * 720 * 4, 0x5Au);
        std::vector<u8> bl_buf(static_cast<size_t>(sz_720p.total_size), 0);
        std::vector<u8> lin_out(1280 * 720 * 4, 0);
        constexpr int kIters = 16;
        SwizzleBlockLinearLevel(lin_in, bl_buf, d720, 0, 0);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            DeswizzleBlockLinearLevel(bl_buf, lin_out, d720, 0, 0);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double mb = (static_cast<double>(lin_out.size()) * kIters) / (1024.0 * 1024.0);
        std::cout << "  1280x720 RGBA8 fast-GOB deswizzle: " << (sec > 0.0 ? (mb / sec) : 0.0)
                  << " MB/s (" << (sec * 1000.0 / kIters) << " ms/frame)\n";
        EXPECT_TRUE(lin_in == lin_out);
    }

    // Sub-region roundtrip test on 64x64 RGBA8
    BlockLinearSurfaceDesc sub_desc{64, 64, 1, 1, 1, 1, 1, 4, 8, 1, 1};
    const auto sub_sz = CalculateBlockLinearSize(64, 64, 1, 1, 1, 1, 1, 4, 8, 1, 1);
    std::vector<u8> bl_tex(static_cast<size_t>(sub_sz.total_size), 0);
    std::vector<u8> patch_in(17 * 13 * 4);
    for (size_t i = 0; i < patch_in.size(); ++i) patch_in[i] = static_cast<u8>((i * 19u + 3u) & 0xFFu);
    CopySubregionBlockLinear(bl_tex, patch_in, sub_desc, 0, 11, 7, 0, 17, 13, 1, 0, 0, true);

    std::vector<u8> patch_out(17 * 13 * 4, 0);
    CopySubregionBlockLinear(bl_tex, patch_out, sub_desc, 0, 11, 7, 0, 17, 13, 1, 0, 0, false);
    EXPECT_TRUE(patch_in == patch_out);
}

// ============================================================================
// Test 2: Maxwell SASS -> WGSL Shader Compiler
// ============================================================================
void TestMaxwellToWgsl() {
    std::cout << "[TEST] Maxwell SASS -> WGSL compiler (VS, FS, CS, CFG)...\n";

    // 2A. Vertex Shader: ALD pos/uv, LDC cbuf[0][0], FADD/FMUL/FFMA, AST gl_Position + v0, EXIT
    std::vector<u8> vs_sph(kMaxwellSphSize, 0);
    vs_sph[0x00] = 0x01;       // sph_type=1 (VTG)
    vs_sph[0x01] = 0x04;       // shader_type=1 (VS)
    vs_sph[0x18] = 0xFF;       // input generic 0 & 1
    vs_sph[0x35] = 0xF0;       // output position xyzw
    vs_sph[0x36] = 0x0F;       // output generic 0 xyzw

    std::vector<u64> vs_insns = {
        EncALD(0, 0x80, 3),            // R0..R3 = in.attr0 (position)
        EncALD(4, 0x90, 1),            // R4..R5 = in.attr1.xy (uv)
        EncLDC(8, 0, 0x00),            // R8 = cbuf0[0][0] (scale)
        EncFMUL_reg(0, 0, 8),          // R0 = R0 * R8
        EncFADD_cbuf(1, 1, 0, 0x04),   // R1 = R1 + cbuf0[0][1]
        EncFFMA_reg(2, 2, 8, 3),       // R2 = fma(R2, R8, R3)
        EncAST(0, 0x70, 3),            // out.position = R0..R3
        EncAST(4, 0x80, 1),            // out.v0.xy = R4..R5
        EncEXIT(),
    };
    auto vs_bin = PackMaxwellCode(vs_insns, &vs_sph);
    ShaderCompileOptions vs_opts{};
    vs_opts.stage = GpuShaderStage::Vertex;
    vs_opts.flip_y = true;
    vs_opts.depth_minus_one_to_one = true;
    auto vs_out = CompileMaxwellToWgsl(vs_bin, vs_opts);
    EXPECT_TRUE(vs_out.success);
    EXPECT_EQ(vs_out.used_cbuf_mask, 1u);
    EXPECT_TRUE((vs_out.input_attr_mask & 3u) == 3u);
    EXPECT_TRUE((vs_out.output_attr_mask & 1u) == 1u);
    EXPECT_TRUE(vs_out.wgsl.find("@vertex") != std::string::npos);
    EXPECT_TRUE(vs_out.wgsl.find("@group(0) @binding(0) var<uniform> cbuf0") != std::string::npos);
    EXPECT_TRUE(vs_out.wgsl.find("@builtin(position) position: vec4<f32>") != std::string::npos);
    EXPECT_TRUE(vs_out.wgsl.find("out.position.y = -out.position.y;") != std::string::npos);
    EXPECT_TRUE(vs_out.wgsl.find("out.position.z = out.position.z * 0.5 + out.position.w * 0.5;") != std::string::npos);
    EXPECT_TRUE(vs_out.wgsl.find("fma(") != std::string::npos);

    // 2B. Fragment Shader: IPA uv, TEX.2D, FSETP + @P0 KIL, EXIT
    std::vector<u8> fs_sph(kMaxwellSphSize, 0);
    fs_sph[0x00] = 0x02;       // sph_type=2 (PS)
    fs_sph[0x01] = 0x14;       // shader_type=5 (FS)
    fs_sph[0x18] = 0x0F;       // generic 0 active
    fs_sph[0x48] = 0x0F;       // omap.target = RT0 rgba

    std::vector<u64> fs_insns = {
        EncIPA(4, 32),                  // R4 = in.v0.x
        EncIPA(5, 33),                  // R5 = in.v0.y
        EncTEX_2D(0, 4, 0x20, 0xFu),    // R0..R3 = textureSample(tex0, samp0, vec2(R4, R5))
        EncMOV32I(6, 0x3DCCCCCDu),      // R6 = 0.1f
        EncFSETP_reg(0, 7, 3, 6, 1),    // P0 = (alpha < 0.1)
        EncKIL(0, false),               // @P0 discard
        EncEXIT(),
    };
    auto fs_bin = PackMaxwellCode(fs_insns, &fs_sph);
    ShaderCompileOptions fs_opts{};
    fs_opts.stage = GpuShaderStage::Fragment;
    auto fs_out = CompileMaxwellToWgsl(fs_bin, fs_opts);
    EXPECT_TRUE(fs_out.success);
    EXPECT_EQ(fs_out.textures.size(), 1u);
    EXPECT_TRUE(fs_out.wgsl.find("@fragment") != std::string::npos);
    EXPECT_TRUE(fs_out.wgsl.find("@group(1) @binding(0) var tex0: texture_2d<f32>;") != std::string::npos);
    EXPECT_TRUE(fs_out.wgsl.find("@group(1) @binding(1) var samp0: sampler;") != std::string::npos);
    EXPECT_TRUE(fs_out.wgsl.find("textureSample(tex0, samp0,") != std::string::npos);
    EXPECT_TRUE(fs_out.wgsl.find("discard;") != std::string::npos);
    EXPECT_TRUE(fs_out.wgsl.find("@location(0) color0: vec4<f32>") != std::string::npos);

    // 2B-2. Fragment Shader: TEX.CUBE_ARRAY (type=7) & TEX.2D_ARRAY.DC (type=3, is_dc=1)
    {
        auto enc_tex = [](u32 rd, u32 ra, u32 rb, u32 cbuf_byte_off, u32 type, bool dc) -> u64 {
            return (0xC000ULL << 48) |
                   (dc ? (1ULL << 50) : 0ULL) |
                   (static_cast<u64>((cbuf_byte_off / 4u) & 0x1FFFu) << 36) |
                   (0xFULL << 31) | (static_cast<u64>(type & 7u) << 28) |
                   (static_cast<u64>(rb & 0xFFu) << 20) |
                   EncPred(7) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
        };
        std::vector<u64> tex_insns = {
            enc_tex(0, 4, 0, 0x20, 7u, false),  // TexCubeArray: layer=R4, uvw=R5..R7
            enc_tex(8, 12, 16, 0x24, 3u, true), // Tex2DArray depth-compare: layer=R12, uv=R13..R14, dref=R16
            EncEXIT(),
        };
        auto tex_bin = PackMaxwellCode(tex_insns, &fs_sph);
        auto tex_out = CompileMaxwellToWgsl(tex_bin, fs_opts);
        EXPECT_TRUE(tex_out.success);
        EXPECT_TRUE(tex_out.wgsl.find("texture_cube_array<f32>") != std::string::npos);
        EXPECT_TRUE(tex_out.wgsl.find("textureSample(tex0, samp0, vec3<f32>(") != std::string::npos);
        EXPECT_TRUE(tex_out.wgsl.find("texture_depth_2d_array") != std::string::npos);
        EXPECT_TRUE(tex_out.wgsl.find("sampler_comparison") != std::string::npos);
        EXPECT_TRUE(tex_out.wgsl.find("textureSampleCompare(tex1, samp1, vec2<f32>(") != std::string::npos);
    }

    // 2B-3. Fragment Shader: TLDS from a 2D array and a comparison against infinity
    {
        auto enc_tlds = [](u32 rd, u32 rd_b, u32 ra, u32 rb, u32 cbuf_byte_off, u32 encoding) -> u64 {
            return (0xD200ULL << 48) | (static_cast<u64>(encoding & 0xFu) << 53) |
                   (static_cast<u64>((cbuf_byte_off / 4u) & 0x1FFFu) << 36) |
                   (static_cast<u64>(rd_b & 0xFFu) << 28) | (static_cast<u64>(rb & 0xFFu) << 20) |
                   EncPred(7) | (static_cast<u64>(ra & 0xFFu) << 8) | (rd & 0xFFu);
        };
        const u64 fsetp_inf = (0x36B2ULL << 48) | (7ULL << 39) | (0x7F800ULL << 20) | EncPred(7) | 7u;  // P0 = (R0 == inf)
        std::vector<u64> insns = {enc_tlds(0, 2, 4, 6, 0x20, 8), fsetp_inf, EncEXIT()};
        auto out = CompileMaxwellToWgsl(PackMaxwellCode(insns, &fs_sph), fs_opts);
        EXPECT_TRUE(out.success);
        EXPECT_EQ(out.textures.size(), 1u);
        EXPECT_TRUE(out.wgsl.find("var tex0: texture_2d_array<f32>;") != std::string::npos);
        EXPECT_TRUE(out.wgsl.find("textureLoad(tex0, vec2<i32>(i32(r6), i32(r7)), i32(r4 & 0xFFFFu), 0i)") !=
                    std::string::npos);
        EXPECT_TRUE(out.wgsl.find("bitcast<f32>(0x7f800000u | runtime_zero)") != std::string::npos);
        EXPECT_TRUE(out.wgsl.find("var<private> runtime_zero: u32 = 0u;") != std::string::npos);
    }

    // 2C. Compute Shader: full ALU + memory + bitops + barriers
    std::vector<u64> cs_insns = {
        EncS2R(0, 33),                  // R0 = tid.x
        EncS2R(1, 37),                  // R1 = ctaid.x
        EncIADD_reg(2, 0, 1),           // R2 = tid.x + ctaid.x
        EncSHL_imm(3, 2, 2),            // R3 = R2 << 2 (byte addr)
        EncLDG32(4, 3, 0),              // R4 = ssbo0[R3 >> 2]
        EncMUFU(5, 4, 8),               // R5 = sqrt(R4)
        EncPOPC_reg(6, 4),              // R6 = popc(R4)
        EncFLO_reg(7, 4),               // R7 = flo(R4)
        EncBFE_imm(8, 4, 0x0804u),      // R8 = bfe(R4, off=4, cnt=8)
        EncBFI_imm(10, 6, 0x0800u, 8),  // R10 = bfi(R8, R6, off=0, cnt=8)
        EncIADD3_reg(11, 6, 7, 10),     // R11 = R6 + R7 + R10
        EncISCADD_reg(12, 11, 8, 2),    // R12 = (R11 << 2) + R8
        EncXMAD_reg(13, 12, 6, 7),      // R13 = xmad(R12, R6, R7)
        EncSHF_r_imm(14, 13, 4, 12),    // R14 = shf.r(R13, R12, 4)
        EncF2I_reg(15, 5),              // R15 = i32(R5)
        EncI2F_reg(16, 15),             // R16 = f32(R15)
        EncPRMT_imm(17, 14, 0x3210u, 15),
        EncFSETP_reg(0, 1, 5, 16, 1),   // P0 = (R5 < R16)
        EncFSETP_reg(2, 3, 16, 5, 4),   // Second FSETP in same block (tests no WGSL redeclaration!)
        EncPSETP(4, 5, 0, 2, 7),        // P4 = P0 && P2
        EncSEL_reg(18, 14, 17, 4),      // R18 = select(R17, R14, P4)
        EncSTL32(18, 255, 0),           // lmem[0] = R18
        EncLDL32(19, 255, 0),           // R19 = lmem[0]
        EncSTS32(19, 3, 0),             // smem[R3 >> 2] = R19
        EncBAR(),                       // workgroupBarrier()
        EncLDS32(20, 3, 0),             // R20 = smem[R3 >> 2]
        EncLOP3_reg(9, 20, 7, 8, 0x96u),// R9 = R20 ^ R7 ^ R8
        EncSTG32(9, 3, 0),              // ssbo0[R3 >> 2] = R9
        EncEXIT(),
    };
    auto cs_bin = PackMaxwellCode(cs_insns, nullptr);
    ShaderCompileOptions cs_opts{};
    cs_opts.stage = GpuShaderStage::Compute;
    cs_opts.has_sph = false;
    cs_opts.compute.workgroup_x = 64;
    cs_opts.compute.workgroup_y = 1;
    cs_opts.compute.workgroup_z = 1;
    auto cs_out = CompileMaxwellToWgsl(cs_bin, cs_opts);
    EXPECT_TRUE(cs_out.success);
    EXPECT_EQ(cs_out.used_ssbo_mask, 1u);
    EXPECT_TRUE(cs_out.wgsl.find("@compute @workgroup_size(64, 1, 1)") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("@group(0) @binding(16) var<storage, read_write> ssbo0: array<u32>;") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("workgroupBarrier();") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("sqrt(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("countOneBits(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("firstLeadingBit(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("lop3_u32(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("bfe_u32(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("bfi_u32(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("prmt_u32(") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("var<workgroup> smem:") != std::string::npos);
    EXPECT_TRUE(cs_out.wgsl.find("var lmem: array<u32, 256>;") != std::string::npos);

    // 2D. Fragment Shader with TEXS + TXQ
    std::vector<u64> fs2_insns = {
        EncIPA(4, 32),
        EncIPA(5, 33),
        EncTEXS_2D(0, 2, 4, 5, 0x20),
        EncTXQ(8, 255, 0x20),
        EncEXIT(),
    };
    auto fs2_bin = PackMaxwellCode(fs2_insns, &fs_sph);
    auto fs2_out = CompileMaxwellToWgsl(fs2_bin, fs_opts);
    EXPECT_TRUE(fs2_out.success);
    EXPECT_TRUE(fs2_out.wgsl.find("textureSample(tex0, samp0") != std::string::npos);
    EXPECT_TRUE(fs2_out.wgsl.find("textureDimensions(tex0") != std::string::npos);
    EXPECT_TRUE(fs2_out.wgsl.find("textureNumLevels(tex0)") != std::string::npos);

    // 2E. Multi-block CFG test with SSY + predicated BRA + SYNC
    std::vector<u64> cfg_insns = {
        EncSSY(40),                     // pc=0x08 -> reconverge at 0x38 (0x08 + 8 + 40 = 0x38)
        EncFSETP_reg(0, 7, 0, 1, 1),    // pc=0x10 -> P0 = (R0 < R1)
        EncBRA(24, 0, false),           // pc=0x18 -> if (P0) goto 0x38 (0x18 + 8 + 24 = 0x38)
        EncMOV32I(2, 0x3f800000u),      // pc=0x28 (skip sched at 0x20!)
        EncSYNC(),                      // pc=0x30 -> pop 0x38
        EncEXIT(),                      // pc=0x38
    };
    auto cfg_bin = PackMaxwellCode(cfg_insns, nullptr);
    ShaderCompileOptions cfg_opts{};
    cfg_opts.stage = GpuShaderStage::Compute;
    cfg_opts.has_sph = false;
    auto cfg_out = CompileMaxwellToWgsl(cfg_bin, cfg_opts);
    EXPECT_TRUE(cfg_out.success);
    EXPECT_TRUE(cfg_out.wgsl.find("loop {") != std::string::npos);
    EXPECT_TRUE(cfg_out.wgsl.find("switch (pc)") != std::string::npos);
    EXPECT_TRUE(cfg_out.wgsl.find("ssy_stack") != std::string::npos);

    if (g_dump_wgsl) {
        std::cout << "=== VS WGSL ===\n" << vs_out.wgsl
                  << "=== FS WGSL ===\n" << fs_out.wgsl
                  << "=== CS WGSL ===\n" << cs_out.wgsl
                  << "=== FS2 (TEXS+TXQ) WGSL ===\n" << fs2_out.wgsl
                  << "=== CFG WGSL ===\n" << cfg_out.wgsl;
    }
}

// ============================================================================
// Test 3: Full NVN Lifecycle Integration Test via NvnDispatcher::Invoke
// ============================================================================
void TestNvnFullLifecycle() {
    std::cout << "[TEST] Full NVN API lifecycle via NvnDispatcher::Invoke...\n";

    // Allocate 16 MiB flat guest RAM starting at 0x10000000
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(16 * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnDispatcher dispatcher;
    abi::CpuContext ctx{};

    // Bump allocator inside guest RAM for NVN objects & pools
    VAddr alloc_cur = kRamBase + 0x1000;
    auto guest_alloc = [&](size_t size, size_t align = 64) -> VAddr {
        alloc_cur = (alloc_cur + align - 1) & ~(static_cast<VAddr>(align) - 1);
        VAddr ptr = alloc_cur;
        alloc_cur += size;
        return ptr;
    };
    auto guest_str = [&](const char* s) -> VAddr {
        const size_t len = std::strlen(s) + 1;
        VAddr ptr = guest_alloc(len, 8);
        mem.WriteBytes(ptr, s, len);
        return ptr;
    };

    // Helper: invoke a synthetic guest PC resolved via NVN loader
    auto call_pc = [&](VAddr pc, std::initializer_list<u64> x_args, std::initializer_list<f32> f_args = {}) -> u64 {
        const u32 hook_id = NvnDispatcher::GuestPcToHookId(pc);
        EXPECT_TRUE(hook_id != 0);
        std::memset(ctx.x, 0, sizeof(ctx.x));
        std::memset(ctx.v, 0, sizeof(ctx.v));
        size_t i = 0;
        for (u64 v : x_args) ctx.x[i++] = v;
        size_t fi = 0;
        for (f32 fv : f_args) std::memcpy(ctx.v[fi++], &fv, sizeof(f32));
        EXPECT_TRUE(dispatcher.Invoke(ctx, mem, hook_id));
        return ctx.x[0];
    };

    // 1. Bootstrap loader -> resolve nvnDeviceGetProcAddress
    VAddr bootstrap_pc = NvnDispatcher::HookIdToGuestPc(abi::kHookNvnBootstrapLoader);
    VAddr get_proc_pc = call_pc(bootstrap_pc, {guest_str("nvnDeviceGetProcAddress")});
    EXPECT_TRUE(get_proc_pc >= abi::kInterposeRegionBase);

    auto resolve = [&](VAddr dev, const char* name) -> VAddr {
        VAddr pc = call_pc(get_proc_pc, {dev, guest_str(name)});
        EXPECT_TRUE(pc != 0);
        return pc;
    };

    // 2. Device init & queries
    VAddr dev_builder = guest_alloc(64);
    VAddr device = guest_alloc(0x3000, 64);
    call_pc(resolve(0, "nvnDeviceBuilderSetDefaults"), {dev_builder});
    call_pc(resolve(0, "nvnDeviceBuilderSetFlags"), {dev_builder, 0});
    EXPECT_EQ(call_pc(resolve(0, "nvnDeviceInitialize"), {device, dev_builder}), 1ULL);

    VAddr int_out = guest_alloc(16);
    call_pc(resolve(device, "nvnDeviceGetInteger"), {device, 0, int_out});  // API_MAJOR_VERSION
    EXPECT_EQ(mem.Read<i32>(int_out), 55);
    call_pc(resolve(device, "nvnDeviceGetInteger"), {device, 15, int_out});  // TEXTURE_DESCRIPTOR_SIZE
    EXPECT_EQ(mem.Read<i32>(int_out), 32);
    call_pc(resolve(device, "nvnDeviceSetWindowOriginMode"), {device, 0});  // LowerLeft
    call_pc(resolve(device, "nvnDeviceSetDepthMode"), {device, 0});         // NearIsMinusW

    // 3. Memory pools (buffer pool, shader pool, texture/RT pool, descriptor pool)
    VAddr pool_builder = guest_alloc(64);
    auto make_pool = [&](size_t size, i32 flags) -> std::pair<VAddr, VAddr> {
        VAddr pool_obj = guest_alloc(0x100, 64);
        VAddr backing = guest_alloc(size, 0x10000);
        call_pc(resolve(device, "nvnMemoryPoolBuilderSetDevice"), {pool_builder, device});
        call_pc(resolve(device, "nvnMemoryPoolBuilderSetDefaults"), {pool_builder});
        call_pc(resolve(device, "nvnMemoryPoolBuilderSetStorage"), {pool_builder, backing, size});
        call_pc(resolve(device, "nvnMemoryPoolBuilderSetFlags"), {pool_builder, static_cast<u64>(flags)});
        EXPECT_EQ(call_pc(resolve(device, "nvnMemoryPoolInitialize"), {pool_obj, pool_builder}), 1ULL);
        return {pool_obj, backing};
    };

    auto [buf_pool, buf_backing] = make_pool(0x20000, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    auto [sh_pool, sh_backing] = make_pool(0x20000, kNvnPoolCpuUncached | kNvnPoolGpuCached | kNvnPoolShaderCode);
    auto [tex_pool_mem, tex_backing] = make_pool(0x800000, kNvnPoolCpuUncached | kNvnPoolGpuCached | kNvnPoolCompressible);
    auto [desc_mem, desc_backing] = make_pool(0x10000, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    (void)tex_backing;
    (void)desc_backing;

    // 4. Vertex + Index + Uniform buffers
    VAddr buf_builder = guest_alloc(64);
    VAddr vtx_buf = guest_alloc(64);
    VAddr idx_buf = guest_alloc(64);
    VAddr ubo_buf = guest_alloc(64);
    auto make_buf = [&](VAddr obj, u64 off, u64 sz) -> u64 {
        call_pc(resolve(device, "nvnBufferBuilderSetDevice"), {buf_builder, device});
        call_pc(resolve(device, "nvnBufferBuilderSetDefaults"), {buf_builder});
        call_pc(resolve(device, "nvnBufferBuilderSetStorage"), {buf_builder, buf_pool, off, sz});
        EXPECT_EQ(call_pc(resolve(device, "nvnBufferInitialize"), {obj, buf_builder}), 1ULL);
        return call_pc(resolve(device, "nvnBufferGetAddress"), {obj});
    };
    const u64 vtx_addr = make_buf(vtx_buf, 0x0000, 1024);
    const u64 idx_addr = make_buf(idx_buf, 0x1000, 256);
    const u64 ubo_addr = make_buf(ubo_buf, 0x2000, 256);
    EXPECT_EQ(call_pc(resolve(device, "nvnBufferMap"), {vtx_buf}), buf_backing);
    call_pc(resolve(device, "nvnBufferFlushMappedRange"), {vtx_buf, 0, 1024});

    // 5. Render targets (1280x720 RGBA8 + D24S8) and sampled 64x64 RGBA8 sprite texture
    VAddr tex_builder = guest_alloc(0x80);
    VAddr rt_color = guest_alloc(0xC0);
    VAddr rt_depth = guest_alloc(0xC0);
    VAddr sprite_tex = guest_alloc(0xC0);

    auto make_tex2d = [&](VAddr tex_obj, i32 w, i32 h, i32 fmt, u64 pool_off) -> u64 {
        call_pc(resolve(device, "nvnTextureBuilderSetDevice"), {tex_builder, device});
        call_pc(resolve(device, "nvnTextureBuilderSetDefaults"), {tex_builder});
        call_pc(resolve(device, "nvnTextureBuilderSetTarget"), {tex_builder, kNvnTarget2D});
        call_pc(resolve(device, "nvnTextureBuilderSetSize2D"), {tex_builder, static_cast<u64>(w), static_cast<u64>(h)});
        call_pc(resolve(device, "nvnTextureBuilderSetFormat"), {tex_builder, static_cast<u64>(fmt)});
        const u64 sz = call_pc(resolve(device, "nvnTextureBuilderGetStorageSize"), {tex_builder});
        EXPECT_TRUE(sz > 0);
        call_pc(resolve(device, "nvnTextureBuilderSetStorage"), {tex_builder, tex_pool_mem, pool_off});
        EXPECT_EQ(call_pc(resolve(device, "nvnTextureInitialize"), {tex_obj, tex_builder}), 1ULL);
        return sz;
    };

    const u64 rt_color_sz = make_tex2d(rt_color, 1280, 720, nvn_fmt::kRGBA8, 0x000000);
    EXPECT_EQ(rt_color_sz, 3932160ULL);
    const u64 rt_depth_off = AlignUpU64(rt_color_sz, 0x10000ULL);
    const u64 rt_depth_sz = make_tex2d(rt_depth, 1280, 720, nvn_fmt::kDepth24Stencil8, rt_depth_off);
    const u64 sprite_off = AlignUpU64(rt_depth_off + rt_depth_sz, 0x10000ULL);
    make_tex2d(sprite_tex, 64, 64, nvn_fmt::kRGBA8, sprite_off);

    // Verify nvnTextureWriteTexels -> nvnTextureReadTexels roundtrip via NVN API
    VAddr region = guest_alloc(24);
    mem.Write<i32>(region + 0, 0);
    mem.Write<i32>(region + 4, 0);
    mem.Write<i32>(region + 8, 0);
    mem.Write<i32>(region + 12, 64);
    mem.Write<i32>(region + 16, 64);
    mem.Write<i32>(region + 20, 1);
    VAddr tex_src = guest_alloc(64 * 64 * 4);
    VAddr tex_dst = guest_alloc(64 * 64 * 4);
    for (u32 i = 0; i < 64 * 64 * 4; ++i) {
        mem.Write<u8>(tex_src + i, static_cast<u8>((i * 29u + 7u) & 0xFFu));
    }
    call_pc(resolve(device, "nvnTextureWriteTexels"), {sprite_tex, 0, region, tex_src});
    call_pc(resolve(device, "nvnTextureReadTexels"), {sprite_tex, 0, region, tex_dst});
    for (u32 i = 0; i < 64 * 64 * 4; ++i) {
        EXPECT_EQ(mem.Read<u8>(tex_src + i), mem.Read<u8>(tex_dst + i));
    }

    // 6. TexturePool, Sampler, SamplerPool, TextureHandle
    VAddr tpool = guest_alloc(0x40);
    VAddr spool = guest_alloc(0x40);
    VAddr samp_builder = guest_alloc(0x40);
    VAddr samp = guest_alloc(0x60);
    EXPECT_EQ(call_pc(resolve(device, "nvnTexturePoolInitialize"), {tpool, desc_mem, 0, 512}), 1ULL);
    EXPECT_EQ(call_pc(resolve(device, "nvnSamplerPoolInitialize"), {spool, desc_mem, 0x4000, 512}), 1ULL);
    call_pc(resolve(device, "nvnTexturePoolRegisterTexture"), {tpool, 256, sprite_tex, 0});
    call_pc(resolve(device, "nvnSamplerBuilderSetDevice"), {samp_builder, device});
    call_pc(resolve(device, "nvnSamplerBuilderSetDefaults"), {samp_builder});
    call_pc(resolve(device, "nvnSamplerBuilderSetMinMagFilter"), {samp_builder, 1, 1});
    call_pc(resolve(device, "nvnSamplerBuilderSetLodClamp"), {samp_builder}, {0.0f, 8.0f});
    EXPECT_EQ(call_pc(resolve(device, "nvnSamplerInitialize"), {samp, samp_builder}), 1ULL);
    const VAddr samp_out = guest_alloc(0x20);
    call_pc(resolve(device, "nvnSamplerGetMinMagFilter"), {samp, samp_out, samp_out + 4});
    call_pc(resolve(device, "nvnSamplerGetLodClamp"), {samp, 0, samp_out + 8});
    call_pc(resolve(device, "nvnTextureGetSwizzle"), {sprite_tex, samp_out + 12, 0, 0, samp_out + 16});
    EXPECT_EQ(mem.Read<u32>(samp_out), 1u);
    EXPECT_EQ(mem.Read<u32>(samp_out + 4), 1u);
    EXPECT_EQ(mem.Read<f32>(samp_out + 8), 8.0f);
    EXPECT_EQ(mem.Read<u32>(samp_out + 12), 2u);
    EXPECT_EQ(mem.Read<u32>(samp_out + 16), 5u);
    call_pc(resolve(device, "nvnSamplerPoolRegisterSampler"), {spool, 256, samp});
    const u64 tex_handle = call_pc(resolve(device, "nvnDeviceGetTextureHandle"), {device, 256, 256});
    EXPECT_EQ(tex_handle, 256ULL | (256ULL << 20));

    // 7. Program with real Maxwell VS + FS binaries and NVN control sections
    std::vector<u8> vs_sph(kMaxwellSphSize, 0);
    vs_sph[0x00] = 0x01; vs_sph[0x01] = 0x04; vs_sph[0x18] = 0xFF; vs_sph[0x35] = 0xF0; vs_sph[0x36] = 0x0F;
    auto vs_bin = PackMaxwellCode({
        EncALD(0, 0x80, 3),
        EncALD(4, 0x90, 1),
        EncAST(0, 0x70, 3),
        EncAST(4, 0x80, 1),
        EncEXIT(),
    }, &vs_sph);

    std::vector<u8> fs_sph(kMaxwellSphSize, 0);
    fs_sph[0x00] = 0x02; fs_sph[0x01] = 0x14; fs_sph[0x18] = 0x0F; fs_sph[0x48] = 0x0F;
    auto fs_bin = PackMaxwellCode({
        EncIPA(4, 32),
        EncIPA(5, 33),
        EncTEX_2D(0, 4, 0x20, 0xFu),
        EncEXIT(),
    }, &fs_sph);

    mem.WriteBytes(sh_backing + 0x0000, vs_bin.data(), vs_bin.size());
    mem.WriteBytes(sh_backing + 0x1000, fs_bin.data(), fs_bin.size());

    VAddr vs_ctrl = guest_alloc(2048);
    VAddr fs_ctrl = guest_alloc(2048);
    mem.Write<u32>(vs_ctrl + 0, nvn_off::kControlMagic);
    mem.Write<i32>(vs_ctrl + nvn_off::kControlMajor, 1);
    mem.Write<i32>(vs_ctrl + nvn_off::kControlMinor, 16);
    mem.Write<u32>(vs_ctrl + nvn_off::kControlProgOffset, 0);
    mem.Write<i32>(vs_ctrl + nvn_off::kControlStage, kNvnStageVertex);

    mem.Write<u32>(fs_ctrl + 0, nvn_off::kControlMagic);
    mem.Write<i32>(fs_ctrl + nvn_off::kControlMajor, 1);
    mem.Write<i32>(fs_ctrl + nvn_off::kControlMinor, 16);
    mem.Write<u32>(fs_ctrl + nvn_off::kControlConstSize, 32);
    mem.Write<u32>(fs_ctrl + nvn_off::kControlConstOffset, 0x200);
    mem.Write<u32>(fs_ctrl + nvn_off::kControlProgOffset, 0);
    mem.Write<i32>(fs_ctrl + nvn_off::kControlStage, kNvnStageFragment);
    // Write a recognizable 32-byte compiler constant block for FS cb1 at sh_backing + 0x1200
    mem.Write<u32>(sh_backing + 0x1200, 0x3F800000u);

    VAddr shader_data_arr = guest_alloc(32);
    mem.Write<u64>(shader_data_arr + 0, sh_backing + 0x0000);
    mem.Write<u64>(shader_data_arr + 8, vs_ctrl);
    mem.Write<u64>(shader_data_arr + 16, sh_backing + 0x1000);
    mem.Write<u64>(shader_data_arr + 24, fs_ctrl);

    VAddr program = guest_alloc(0xC0);
    EXPECT_EQ(call_pc(resolve(device, "nvnProgramInitialize"), {program, device}), 1ULL);
    EXPECT_EQ(call_pc(resolve(device, "nvnProgramSetShaders"), {program, 2, shader_data_arr}), 1ULL);

    // 8. Window, Queue, Sync
    VAddr win_builder = guest_alloc(64);
    VAddr window = guest_alloc(0x180);
    VAddr win_tex_arr = guest_alloc(16);
    mem.Write<u64>(win_tex_arr, rt_color);
    call_pc(resolve(device, "nvnWindowBuilderSetDevice"), {win_builder, device});
    call_pc(resolve(device, "nvnWindowBuilderSetDefaults"), {win_builder});
    call_pc(resolve(device, "nvnWindowBuilderSetTextures"), {win_builder, 1, win_tex_arr});
    call_pc(resolve(device, "nvnWindowBuilderSetPresentInterval"), {win_builder, 1});
    EXPECT_EQ(call_pc(resolve(device, "nvnWindowInitialize"), {window, win_builder}), 1ULL);
    EXPECT_EQ(call_pc(resolve(device, "nvnWindowGetNumTextures"), {window}), 1ULL);

    VAddr acq_sync = guest_alloc(0x40);
    VAddr frame_sync = guest_alloc(0x40);
    EXPECT_EQ(call_pc(resolve(device, "nvnSyncInitialize"), {acq_sync, device}), 1ULL);
    EXPECT_EQ(call_pc(resolve(device, "nvnSyncInitialize"), {frame_sync, device}), 1ULL);

    VAddr acq_idx_ptr = guest_alloc(8);
    EXPECT_EQ(call_pc(resolve(device, "nvnWindowAcquireTexture"), {window, acq_sync, acq_idx_ptr}), 0ULL);
    EXPECT_EQ(mem.Read<i32>(acq_idx_ptr), 0);

    VAddr q_builder = guest_alloc(64);
    VAddr queue = guest_alloc(0x2000);
    call_pc(resolve(device, "nvnQueueBuilderSetDevice"), {q_builder, device});
    call_pc(resolve(device, "nvnQueueBuilderSetDefaults"), {q_builder});
    EXPECT_EQ(call_pc(resolve(device, "nvnQueueInitialize"), {queue, q_builder}), 1ULL);

    // 9. State objects
    VAddr blend = guest_alloc(16);
    VAddr color_st = guest_alloc(16);
    VAddr mask_st = guest_alloc(16);
    VAddr ds_st = guest_alloc(16);
    VAddr poly_st = guest_alloc(16);
    VAddr vtx_attribs = guest_alloc(16);
    VAddr vtx_streams = guest_alloc(16);

    call_pc(resolve(device, "nvnBlendStateSetDefaults"), {blend});
    call_pc(resolve(device, "nvnColorStateSetDefaults"), {color_st});
    call_pc(resolve(device, "nvnColorStateSetBlendEnable"), {color_st, 0, 1});
    call_pc(resolve(device, "nvnChannelMaskStateSetDefaults"), {mask_st});
    call_pc(resolve(device, "nvnDepthStencilStateSetDefaults"), {ds_st});
    call_pc(resolve(device, "nvnDepthStencilStateSetDepthTestEnable"), {ds_st, 1});
    call_pc(resolve(device, "nvnPolygonStateSetDefaults"), {poly_st});
    call_pc(resolve(device, "nvnVertexAttribStateSetDefaults"), {vtx_attribs});
    call_pc(resolve(device, "nvnVertexAttribStateSetFormat"), {vtx_attribs, nvn_fmt::kRGB32F, 0});
    call_pc(resolve(device, "nvnVertexAttribStateSetStreamIndex"), {vtx_attribs, 0});
    call_pc(resolve(device, "nvnVertexStreamStateSetDefaults"), {vtx_streams});
    call_pc(resolve(device, "nvnVertexStreamStateSetStride"), {vtx_streams, 20});

    // 10. Record command buffer
    VAddr cmd_buf = guest_alloc(0xA0);
    VAddr ctrl_mem = guest_alloc(0x4000);
    EXPECT_EQ(call_pc(resolve(device, "nvnCommandBufferInitialize"), {cmd_buf, device}), 1ULL);
    call_pc(resolve(device, "nvnCommandBufferAddCommandMemory"), {cmd_buf, buf_pool, 0x10000, 0x4000});
    call_pc(resolve(device, "nvnCommandBufferAddControlMemory"), {cmd_buf, ctrl_mem, 0x4000});
    call_pc(resolve(device, "nvnCommandBufferBeginRecording"), {cmd_buf});

    call_pc(resolve(device, "nvnCommandBufferSetTexturePool"), {cmd_buf, tpool});
    call_pc(resolve(device, "nvnCommandBufferSetSamplerPool"), {cmd_buf, spool});

    VAddr rt_arr = guest_alloc(8);
    mem.Write<u64>(rt_arr, rt_color);
    call_pc(resolve(device, "nvnCommandBufferSetRenderTargets"), {cmd_buf, 1, rt_arr, 0, rt_depth, 0});
    call_pc(resolve(device, "nvnCommandBufferSetViewport"), {cmd_buf, 0, 0, 1280, 720});
    call_pc(resolve(device, "nvnCommandBufferSetScissor"), {cmd_buf, 0, 0, 1280, 720});
    call_pc(resolve(device, "nvnCommandBufferSetDepthRange"), {cmd_buf}, {0.0f, 1.0f});

    VAddr clear_col = guest_alloc(16);
    mem.Write<f32>(clear_col + 0, 0.25f);
    mem.Write<f32>(clear_col + 4, 0.50f);
    mem.Write<f32>(clear_col + 8, 0.75f);
    mem.Write<f32>(clear_col + 12, 1.00f);
    call_pc(resolve(device, "nvnCommandBufferClearColor"), {cmd_buf, 0, clear_col, 0xF});
    call_pc(resolve(device, "nvnCommandBufferClearDepthStencil"), {cmd_buf, 1, 0, 0xFF}, {1.0f});

    call_pc(resolve(device, "nvnCommandBufferBindProgram"), {cmd_buf, program, 0x3});
    call_pc(resolve(device, "nvnCommandBufferBindBlendState"), {cmd_buf, blend});
    call_pc(resolve(device, "nvnCommandBufferBindColorState"), {cmd_buf, color_st});
    call_pc(resolve(device, "nvnCommandBufferBindChannelMaskState"), {cmd_buf, mask_st});
    call_pc(resolve(device, "nvnCommandBufferBindDepthStencilState"), {cmd_buf, ds_st});
    call_pc(resolve(device, "nvnCommandBufferBindPolygonState"), {cmd_buf, poly_st});
    call_pc(resolve(device, "nvnCommandBufferBindVertexAttribState"), {cmd_buf, 1, vtx_attribs});
    call_pc(resolve(device, "nvnCommandBufferBindVertexStreamState"), {cmd_buf, 1, vtx_streams});
    call_pc(resolve(device, "nvnCommandBufferBindVertexBuffer"), {cmd_buf, 0, vtx_addr, 1024});
    call_pc(resolve(device, "nvnCommandBufferBindUniformBuffer"), {cmd_buf, kNvnStageVertex, 0, ubo_addr, 256});
    call_pc(resolve(device, "nvnCommandBufferBindUniformBuffer"), {cmd_buf, kNvnStageCompute, 2, ubo_addr, 64});
    call_pc(resolve(device, "nvnCommandBufferBindTexture"), {cmd_buf, kNvnStageFragment, 0, tex_handle});

    VAddr ubo_patch = guest_alloc(16);
    mem.Write<f32>(ubo_patch, 2.0f);
    call_pc(resolve(device, "nvnCommandBufferUpdateUniformBuffer"), {cmd_buf, ubo_addr, 256, 0, 16, ubo_patch});

    call_pc(resolve(device, "nvnCommandBufferDrawArrays"), {cmd_buf, 4 /* TRIANGLES */, 0, 3});
    call_pc(resolve(device, "nvnCommandBufferDrawElements"), {cmd_buf, 4 /* TRIANGLES */, 1 /* U16 */, 6, idx_addr});

    // Test secondary command list via CallCommands + CopyBufferToBuffer + Separate texture/sampler + Event
    VAddr cmd_buf2 = guest_alloc(0xA0);
    EXPECT_EQ(call_pc(resolve(device, "nvnCommandBufferInitialize"), {cmd_buf2, device}), 1ULL);
    call_pc(resolve(device, "nvnCommandBufferBeginRecording"), {cmd_buf2});
    call_pc(resolve(device, "nvnCommandBufferCopyBufferToBuffer"), {cmd_buf2, vtx_addr, ubo_addr, 64, 0});
    call_pc(resolve(device, "nvnCommandBufferBindSeparateTexture"), {cmd_buf2, kNvnStageFragment, 1, call_pc(resolve(device, "nvnDeviceGetSeparateTextureHandle"), {device, 256})});
    call_pc(resolve(device, "nvnCommandBufferBindSeparateSampler"), {cmd_buf2, kNvnStageFragment, 1, call_pc(resolve(device, "nvnDeviceGetSeparateSamplerHandle"), {device, 256})});
    const u64 sub_handle = call_pc(resolve(device, "nvnCommandBufferEndRecording"), {cmd_buf2});
    EXPECT_TRUE(sub_handle != 0);
    VAddr sub_arr = guest_alloc(8);
    mem.Write<u64>(sub_arr, sub_handle);
    call_pc(resolve(device, "nvnCommandBufferCallCommands"), {cmd_buf, 1, sub_arr});

    // Event test
    VAddr ev_builder = guest_alloc(32);
    VAddr ev_obj = guest_alloc(32);
    call_pc(resolve(device, "nvnEventBuilderSetDefaults"), {ev_builder});
    call_pc(resolve(device, "nvnEventBuilderSetStorage"), {ev_builder, buf_pool, 0x3000});
    EXPECT_EQ(call_pc(resolve(device, "nvnEventInitialize"), {ev_obj, ev_builder}), 1ULL);
    call_pc(resolve(device, "nvnEventSignal"), {ev_obj, 0, 42});
    EXPECT_EQ(call_pc(resolve(device, "nvnEventGetValue"), {ev_obj}), 42ULL);

    call_pc(resolve(device, "nvnCommandBufferFenceSync"), {cmd_buf, frame_sync, 0, 0});

    const u64 cmd_handle = call_pc(resolve(device, "nvnCommandBufferEndRecording"), {cmd_buf});
    EXPECT_TRUE(cmd_handle != 0);

    // 11. Submit & Present
    VAddr handle_arr = guest_alloc(8);
    mem.Write<u64>(handle_arr, cmd_handle);
    call_pc(resolve(device, "nvnQueueSubmitCommands"), {queue, 1, handle_arr});
    call_pc(resolve(device, "nvnQueuePresentTexture"), {queue, window, 0});
    EXPECT_EQ(call_pc(resolve(device, "nvnSyncWait"), {frame_sync, 0xFFFFFFFFFFFFFFFFULL}), 0ULL);

    // 12. Drain and strictly validate EVERY binary packet in GpuCmdStream!
    const u32 ffi_size = wasmnx_gpu_cmd_stream_size(&dispatcher);
    const u8* ffi_ptr = wasmnx_gpu_cmd_stream_ptr(&dispatcher);
    EXPECT_TRUE(ffi_ptr != nullptr && ffi_size >= sizeof(GpuCmdStreamHeader));

    std::vector<u8> stream = dispatcher.DrainCommandStream();
    EXPECT_EQ(stream.size(), static_cast<size_t>(ffi_size));
    EXPECT_EQ(stream.size() % 8, 0u);

    GpuCmdStreamHeader shdr{};
    std::memcpy(&shdr, stream.data(), sizeof(shdr));
    EXPECT_EQ(shdr.magic, kGpuCmdStreamMagic);
    EXPECT_EQ(shdr.version, kGpuCmdStreamVersion);
    EXPECT_EQ(shdr.total_bytes, static_cast<u32>(stream.size()));
    EXPECT_TRUE(shdr.packet_count >= 18u);

    u32 count_pools = 0, count_textures = 0, count_samplers = 0, count_shaders = 0;
    u32 count_uploads = 0, count_tex_uploads = 0, count_rt = 0, count_clear_c = 0, count_clear_ds = 0;
    u32 count_pipeline = 0, count_vfmt = 0, count_draw_arr = 0, count_draw_elem = 0;
    u32 count_bind_tex = 0, count_bind_ub = 0, count_copy_b2b = 0, count_sync = 0, count_present = 0;
    bool saw_fs_cb1 = false, saw_vs_cb3 = false, saw_cs_cb5 = false, saw_rgb32f_attrib = false;
    std::string emitted_vs_wgsl, emitted_fs_wgsl;

    size_t offset = sizeof(GpuCmdStreamHeader);
    u32 parsed_packets = 0;
    while (offset < stream.size()) {
        EXPECT_TRUE(offset + sizeof(GpuCmdHeader) <= stream.size());
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + offset, sizeof(hdr));
        EXPECT_EQ(hdr.byte_size % 8u, 0u);
        EXPECT_TRUE(hdr.byte_size >= sizeof(GpuCmdHeader));
        EXPECT_TRUE(offset + hdr.byte_size <= stream.size());

        const auto op = static_cast<GpuCmdOp>(hdr.op);
        switch (op) {
            case GpuCmdOp::CreateBufferPool: ++count_pools; break;
            case GpuCmdOp::CreateTexture: ++count_textures; break;
            case GpuCmdOp::CreateSampler: ++count_samplers; break;
            case GpuCmdOp::UploadBufferData: ++count_uploads; break;
            case GpuCmdOp::UploadTexture: ++count_tex_uploads; break;
            case GpuCmdOp::CreateShaderModule: {
                GpuCmdCreateShaderModuleHeader sm{};
                std::memcpy(&sm, stream.data() + offset, sizeof(sm));
                std::string wgsl(reinterpret_cast<const char*>(stream.data() + offset + sizeof(sm)),
                                 sm.wgsl_byte_len);
                if (sm.stage == static_cast<u32>(GpuShaderStage::Vertex)) emitted_vs_wgsl = wgsl;
                if (sm.stage == static_cast<u32>(GpuShaderStage::Fragment)) emitted_fs_wgsl = wgsl;
                ++count_shaders;
                break;
            }
            case GpuCmdOp::SetRenderTargets: {
                GpuCmdSetRenderTargets rt{};
                std::memcpy(&rt, stream.data() + offset, sizeof(rt));
                EXPECT_EQ(rt.color_count, 1u);
                EXPECT_EQ(rt.width, 1280u);
                EXPECT_EQ(rt.height, 720u);
                EXPECT_TRUE(rt.depth_tex_id != 0);
                ++count_rt;
                break;
            }
            case GpuCmdOp::ClearColor: {
                GpuCmdClearColor cc{};
                std::memcpy(&cc, stream.data() + offset, sizeof(cc));
                EXPECT_EQ(cc.rt_index, 0u);
                EXPECT_TRUE(std::fabs(cc.r - 0.25f) < 1e-5f);
                EXPECT_TRUE(std::fabs(cc.g - 0.50f) < 1e-5f);
                EXPECT_TRUE(std::fabs(cc.b - 0.75f) < 1e-5f);
                EXPECT_TRUE(std::fabs(cc.a - 1.00f) < 1e-5f);
                ++count_clear_c;
                break;
            }
            case GpuCmdOp::ClearDepthStencil: {
                GpuCmdClearDepthStencil cds{};
                std::memcpy(&cds, stream.data() + offset, sizeof(cds));
                EXPECT_TRUE(std::fabs(cds.depth - 1.0f) < 1e-5f);
                EXPECT_EQ(cds.mask, 3u);
                ++count_clear_ds;
                break;
            }
            case GpuCmdOp::SetPipelineState: {
                GpuCmdSetPipelineState ps{};
                std::memcpy(&ps, stream.data() + offset, sizeof(ps));
                EXPECT_TRUE(ps.vs_id != 0 && ps.fs_id != 0);
                EXPECT_EQ(ps.topology, static_cast<u32>(GpuTopology::TriangleList));
                EXPECT_EQ(ps.depth_test, 1u);
                EXPECT_EQ(ps.depth_func, 1u);      // 0-based gpu_cmd LESS
                EXPECT_EQ(ps.blend_enable, 1u);
                EXPECT_EQ(ps.blend_src_rgb, 1u);   // 0-based gpu_cmd ONE
                EXPECT_EQ(ps.blend_dst_rgb, 0u);   // 0-based gpu_cmd ZERO
                EXPECT_EQ(ps.blend_op_rgb, 0u);    // 0-based gpu_cmd ADD
                EXPECT_EQ(ps.front_face, 1u);      // LowerLeft flips CCW -> CW
                ++count_pipeline;
                break;
            }
            case GpuCmdOp::SetVertexFormat: {
                GpuCmdSetVertexFormatHeader vf{};
                std::memcpy(&vf, stream.data() + offset, sizeof(vf));
                if (vf.attrib_count >= 1) {
                    GpuVertexAttrib attr{};
                    std::memcpy(&attr, stream.data() + offset + sizeof(vf), sizeof(attr));
                    if (attr.format == static_cast<u32>(GpuFormat::RGB32Float)) {
                        saw_rgb32f_attrib = true;
                    }
                }
                ++count_vfmt;
                break;
            }
            case GpuCmdOp::BindUniformBuffer: {
                GpuCmdBindBuffer bb{};
                std::memcpy(&bb, stream.data() + offset, sizeof(bb));
                if (bb.stage == static_cast<u32>(GpuShaderStage::Fragment) && bb.slot == 1u &&
                    bb.offset == 0x1200ULL && bb.size == 32ULL) {
                    saw_fs_cb1 = true;
                }
                if (bb.stage == static_cast<u32>(GpuShaderStage::Vertex) && bb.slot == 3u &&
                    bb.size == 256ULL) {
                    saw_vs_cb3 = true;
                }
                if (bb.stage == static_cast<u32>(GpuShaderStage::Compute) && bb.slot == 5u &&
                    bb.size == 64ULL) {
                    saw_cs_cb5 = true;
                }
                ++count_bind_ub;
                break;
            }
            case GpuCmdOp::BindTextureSampler: {
                GpuCmdBindTextureSampler bts{};
                std::memcpy(&bts, stream.data() + offset, sizeof(bts));
                if (bts.slot == 0) EXPECT_TRUE(bts.tex_id != 0 && bts.sampler_id != 0);
                ++count_bind_tex;
                break;
            }
            case GpuCmdOp::CopyBufferToBuffer: ++count_copy_b2b; break;
            case GpuCmdOp::DrawArrays: {
                GpuCmdDrawArrays da{};
                std::memcpy(&da, stream.data() + offset, sizeof(da));
                EXPECT_EQ(da.topology, static_cast<u32>(GpuTopology::TriangleList));
                EXPECT_EQ(da.count, 3u);
                EXPECT_EQ(da.instance_count, 1u);
                ++count_draw_arr;
                break;
            }
            case GpuCmdOp::DrawElements: {
                GpuCmdDrawElements de{};
                std::memcpy(&de, stream.data() + offset, sizeof(de));
                EXPECT_EQ(de.topology, static_cast<u32>(GpuTopology::TriangleList));
                EXPECT_EQ(de.index_type, 1u);
                EXPECT_EQ(de.count, 6u);
                ++count_draw_elem;
                break;
            }
            case GpuCmdOp::SignalSync: ++count_sync; break;
            case GpuCmdOp::Present: {
                GpuCmdPresent pr{};
                std::memcpy(&pr, stream.data() + offset, sizeof(pr));
                EXPECT_TRUE(pr.tex_id != 0);
                EXPECT_EQ(pr.crop_w, 1280);
                EXPECT_EQ(pr.crop_h, 720);
                EXPECT_EQ(pr.swap_interval, 1u);
                EXPECT_EQ(pr.hdr.flags, kGpuPresentFlagFlipY);
                ++count_present;
                break;
            }
            default:
                break;
        }
        offset += hdr.byte_size;
        ++parsed_packets;
    }

    EXPECT_EQ(parsed_packets, shdr.packet_count);
    EXPECT_EQ(count_pools, 4u);
    EXPECT_EQ(count_textures, 3u);
    EXPECT_EQ(count_samplers, 1u);
    EXPECT_EQ(count_shaders, 2u);
    EXPECT_TRUE(count_uploads >= 3u);
    EXPECT_EQ(count_tex_uploads, 1u);
    EXPECT_EQ(count_rt, 1u);
    EXPECT_EQ(count_clear_c, 1u);
    EXPECT_EQ(count_clear_ds, 1u);
    EXPECT_EQ(count_pipeline, 1u);
    EXPECT_EQ(count_vfmt, 1u);
    EXPECT_EQ(count_bind_tex, 3u);
    EXPECT_EQ(count_bind_ub, 3u);
    EXPECT_TRUE(saw_fs_cb1);
    EXPECT_TRUE(saw_vs_cb3);
    EXPECT_TRUE(saw_cs_cb5);
    EXPECT_TRUE(saw_rgb32f_attrib);
    EXPECT_EQ(count_copy_b2b, 1u);
    EXPECT_EQ(count_draw_arr, 1u);
    EXPECT_EQ(count_draw_elem, 1u);
    EXPECT_EQ(count_sync, 1u);
    EXPECT_EQ(count_present, 1u);

    EXPECT_TRUE(emitted_vs_wgsl.find("@vertex") != std::string::npos);
    EXPECT_TRUE(emitted_vs_wgsl.find(".position.y = -") != std::string::npos);
    EXPECT_TRUE(emitted_fs_wgsl.find("@fragment") != std::string::npos);
    EXPECT_TRUE(emitted_fs_wgsl.find("textureSample(tex0, samp0,") != std::string::npos);

    std::cout << "  Verified " << parsed_packets << " binary GpuCmdStream packets (" << stream.size()
              << " bytes), VS WGSL (" << emitted_vs_wgsl.size() << " B), FS WGSL ("
              << emitted_fs_wgsl.size() << " B).\n";
}

void TestNvnCopyTextureToBufferReadback() {
    std::cout << "[TEST] NVN CopyTextureToBuffer Readback Queue...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(8ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnDispatcher disp;

    VAddr alloc_cur = kRamBase + 0x1000;
    auto guest_alloc = [&](size_t size, size_t align = 64) -> VAddr {
        alloc_cur = (alloc_cur + align - 1) & ~(static_cast<VAddr>(align) - 1);
        VAddr ptr = alloc_cur;
        alloc_cur += size;
        return ptr;
    };

    auto call = [&](const char* name, std::initializer_list<u64> xregs) -> u64 {
        abi::CpuContext ctx{};
        size_t i = 0;
        for (u64 v : xregs) {
            if (i < 8) ctx.x[i++] = v;
        }
        const u32 hook = disp.GetHookId(name);
        EXPECT_TRUE(hook != 0);
        EXPECT_TRUE(disp.Invoke(ctx, mem, hook));
        return ctx.x[0];
    };

    const VAddr dev_b   = guest_alloc(0x100);
    const VAddr dev     = guest_alloc(0x3000);
    const VAddr pool_b  = guest_alloc(0x100);
    const VAddr tex_pool= guest_alloc(0x100);
    const VAddr buf_pool= guest_alloc(0x100);
    const VAddr tex_b   = guest_alloc(0x100);
    const VAddr tex     = guest_alloc(0x100);
    const VAddr view    = guest_alloc(0x40);
    const VAddr region  = guest_alloc(0x40);
    const VAddr buf_b   = guest_alloc(0x100);
    const VAddr buf     = guest_alloc(0x100);
    const VAddr q_b     = guest_alloc(0x100);
    const VAddr q       = guest_alloc(0x2000);
    const VAddr cb      = guest_alloc(0x100);
    const VAddr handle_slot = guest_alloc(0x40);

    const VAddr tex_storage = guest_alloc(0x100000, 0x10000);
    const VAddr buf_storage = guest_alloc(0x100000, 0x1000);

    call("nvnDeviceBuilderSetDefaults", {dev_b});
    EXPECT_EQ(call("nvnDeviceInitialize", {dev, dev_b}), 1u);

    call("nvnMemoryPoolBuilderSetDevice", {pool_b, dev});
    call("nvnMemoryPoolBuilderSetDefaults", {pool_b});
    call("nvnMemoryPoolBuilderSetFlags", {pool_b, static_cast<u64>(kNvnPoolCpuUncached | kNvnPoolGpuCached)});
    call("nvnMemoryPoolBuilderSetStorage", {pool_b, tex_storage, 0x100000});
    EXPECT_EQ(call("nvnMemoryPoolInitialize", {tex_pool, pool_b}), 1u);

    call("nvnMemoryPoolBuilderSetStorage", {pool_b, buf_storage, 0x100000});
    EXPECT_EQ(call("nvnMemoryPoolInitialize", {buf_pool, pool_b}), 1u);

    call("nvnTextureBuilderSetDevice", {tex_b, dev});
    call("nvnTextureBuilderSetDefaults", {tex_b});
    call("nvnTextureBuilderSetTarget", {tex_b, static_cast<u64>(kNvnTarget2D)});
    call("nvnTextureBuilderSetSize2D", {tex_b, 256, 256});
    call("nvnTextureBuilderSetFormat", {tex_b, static_cast<u64>(nvn_fmt::kRGBA8)});
    call("nvnTextureBuilderSetStorage", {tex_b, tex_pool, 0});
    EXPECT_EQ(call("nvnTextureInitialize", {tex, tex_b}), 1u);

    call("nvnBufferBuilderSetDevice", {buf_b, dev});
    call("nvnBufferBuilderSetDefaults", {buf_b});
    call("nvnBufferBuilderSetStorage", {buf_b, buf_pool, 0x1000, 256ULL * 256ULL * 4ULL + 0x1000ULL});
    EXPECT_EQ(call("nvnBufferInitialize", {buf, buf_b}), 1u);
    const u64 dst_gpu_va = call("nvnBufferGetAddress", {buf});
    EXPECT_EQ(dst_gpu_va, buf_storage + 0x1000);

    call("nvnQueueBuilderSetDevice", {q_b, dev});
    call("nvnQueueBuilderSetDefaults", {q_b});
    EXPECT_EQ(call("nvnQueueInitialize", {q, q_b}), 1u);

    EXPECT_EQ(call("nvnCommandBufferInitialize", {cb, dev}), 1u);
    call("nvnCommandBufferBeginRecording", {cb});
    call("nvnCommandBufferSetCopyRowStride", {cb, 2048});
    call("nvnCommandBufferSetCopyImageStride", {cb, 2048ULL * 256ULL});
    EXPECT_EQ(call("nvnCommandBufferGetCopyRowStride", {cb}), 2048u);
    EXPECT_EQ(call("nvnCommandBufferGetCopyImageStride", {cb}), 2048ULL * 256ULL);

    call("nvnTextureViewSetDefaults", {view});
    call("nvnTextureViewSetLevels", {view, 0, 1});
    call("nvnTextureViewSetLayers", {view, 0, 1});

    mem.Write<i32>(region + 0, 0);
    mem.Write<i32>(region + 4, 0);
    mem.Write<i32>(region + 8, 0);
    mem.Write<i32>(region + 12, 256);
    mem.Write<i32>(region + 16, 256);
    mem.Write<i32>(region + 20, 1);

    call("nvnCommandBufferCopyTextureToBuffer",
         {cb, tex, view, region, dst_gpu_va, static_cast<u64>(kNvnCopyFlagMirrorY)});
    const u64 cmd_handle = call("nvnCommandBufferEndRecording", {cb});
    EXPECT_TRUE(cmd_handle != 0);
    mem.Write<u64>(handle_slot, cmd_handle);

    EXPECT_EQ(disp.Runtime().PendingReadbackCount(), 0u);
    call("nvnQueueSubmitCommands", {q, 1, handle_slot});
    EXPECT_EQ(disp.Runtime().PendingReadbackCount(), 1u);

    PendingGpuReadback job{};
    EXPECT_TRUE(disp.Runtime().PopPendingReadback(job));
    EXPECT_EQ(disp.Runtime().PendingReadbackCount(), 0u);
    EXPECT_EQ(job.tex_id, mem.Read<u32>(tex + nvn_off::kTexHostId));
    EXPECT_EQ(job.x, 0u);
    EXPECT_EQ(job.y, 0u);
    EXPECT_EQ(job.width, 256u);
    EXPECT_EQ(job.height, 256u);
    EXPECT_EQ(job.mip, 0u);
    EXPECT_EQ(job.layer, 0u);
    EXPECT_EQ(job.dst_cpu_va, buf_storage + 0x1000);
    EXPECT_EQ(job.row_stride, 2048u);
    EXPECT_EQ(job.flags, kNvnCopyFlagMirrorY);
    EXPECT_EQ(job.format, static_cast<u32>(GpuFormat::RGBA8Unorm));
    EXPECT_EQ(job.bpp, 4u);

    const std::string json = NvnRuntime::SerializeReadbackToJson(job);
    EXPECT_TRUE(json.find("\"width\":256") != std::string::npos);
    EXPECT_TRUE(json.find("\"height\":256") != std::string::npos);
    EXPECT_TRUE(json.find("\"rowStride\":2048") != std::string::npos);
    EXPECT_TRUE(json.find("\"flags\":8") != std::string::npos);
    std::cout << "  Verified CopyTextureToBuffer readback job JSON: " << json << "\n";
}

// ============================================================================
// Test 5: CPU_NO_ACCESS | SHADER_CODE non-contiguous pool uploads cb1 properly
// ============================================================================
void TestNvnCpuNoAccessShaderPoolCb1Upload() {
    std::cout << "[TEST] NVN CPU_NO_ACCESS | SHADER_CODE cb1 upload & non-contiguous pool guard...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    constexpr VAddr kPoolVa = 0x10200000ULL;
    constexpr u64 kPoolSize = 0x4000ULL;
    FlatGuestMemory ram(8ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    // Simulate scattered/demand-zero physical pages for [kPoolVa, kPoolVa + kPoolSize):
    // page 0 translates to a shared zero-page address, pages 1..3 to separate frames.
    mem.translate_fn = [](void* raw, VAddr va) -> PAddr {
        if (va >= kPoolVa && va < kPoolVa + kPoolSize) {
            const u64 page_idx = (va - kPoolVa) >> 12;
            const u64 in_page = va & 0xFFFULL;
            return (page_idx == 0 ? 0x40E000ULL : (0x600000ULL + page_idx * 0x1000ULL)) + in_page;
        }
        return static_cast<FlatGuestMemory*>(raw)->Callbacks().translate_fn(raw, va);
    };

    NvnDispatcher disp;
    disp.Runtime().EnableUploadStaging(true);
    auto call = [&](const char* name, std::initializer_list<u64> xregs) -> u64 {
        abi::CpuContext ctx{};
        size_t i = 0;
        for (u64 v : xregs) {
            if (i < 8) ctx.x[i++] = v;
        }
        const u32 hook = disp.GetHookId(name);
        EXPECT_TRUE(hook != 0);
        EXPECT_TRUE(disp.Invoke(ctx, mem, hook));
        return ctx.x[0];
    };

    const VAddr dev_b = kRamBase + 0x1000ULL;
    const VAddr dev   = kRamBase + 0x2000ULL;
    const VAddr pool_b= kRamBase + 0x5000ULL;
    const VAddr pool  = kRamBase + 0x5100ULL;
    const VAddr prog  = kRamBase + 0x5200ULL;
    const VAddr ctrl  = kRamBase + 0x6000ULL;
    const VAddr sdata = kRamBase + 0x7000ULL;

    call("nvnDeviceBuilderSetDefaults", {dev_b});
    EXPECT_EQ(call("nvnDeviceInitialize", {dev, dev_b}), 1u);

    call("nvnMemoryPoolBuilderSetDevice", {pool_b, dev});
    call("nvnMemoryPoolBuilderSetDefaults", {pool_b});
    call("nvnMemoryPoolBuilderSetFlags",
         {pool_b, static_cast<u64>(kNvnPoolCpuNoAccess | kNvnPoolGpuCached | kNvnPoolShaderCode)});
    call("nvnMemoryPoolBuilderSetStorage", {pool_b, kPoolVa, kPoolSize});
    EXPECT_EQ(call("nvnMemoryPoolInitialize", {pool, pool_b}), 1u);

    std::vector<u8> fs_sph(kMaxwellSphSize, 0);
    fs_sph[0x00] = 0x02; fs_sph[0x01] = 0x14; fs_sph[0x48] = 0x0F;
    auto fs_bin = PackMaxwellCode({EncMOV32I(0, 0x3F800000u), EncEXIT()}, &fs_sph);
    mem.WriteBytes(kPoolVa + 0x1000, fs_bin.data(), fs_bin.size());

    const f32 cb1_vals[4] = {0.03125f, 0.15f, 0.12f, 0.05f};
    mem.WriteBytes(kPoolVa + 0x2000, cb1_vals, sizeof(cb1_vals));

    mem.WriteZeroes(ctrl, 0x900);
    mem.Write<u32>(ctrl + 0, nvn_off::kControlMagic);
    mem.Write<i32>(ctrl + nvn_off::kControlStage, 4);  // NVN_SHADER_STAGE_FRAGMENT
    mem.Write<u32>(ctrl + nvn_off::kControlProgOffset, 0x1000u);
    mem.Write<u32>(ctrl + nvn_off::kControlConstOffset, 0x2000u);
    mem.Write<u32>(ctrl + nvn_off::kControlConstSize, 16u);
    mem.Write<u64>(sdata + 0, kPoolVa);
    mem.Write<u64>(sdata + 8, ctrl);

    EXPECT_EQ(call("nvnProgramInitialize", {prog, dev}), 1u);
    EXPECT_EQ(call("nvnProgramSetShaders", {prog, 1, sdata}), 1u);

    const std::vector<u8> stream = disp.DrainCommandStream();
    EXPECT_TRUE(stream.size() >= sizeof(GpuCmdStreamHeader));
    GpuCmdStreamHeader shdr{};
    std::memcpy(&shdr, stream.data(), sizeof(shdr));
    bool saw_pool = false;
    bool saw_cb1_upload = false;
    size_t pos = sizeof(GpuCmdStreamHeader);
    for (u32 i = 0; i < shdr.packet_count && pos + sizeof(GpuCmdHeader) <= stream.size(); ++i) {
        GpuCmdHeader ph{};
        std::memcpy(&ph, stream.data() + pos, sizeof(ph));
        const auto op = static_cast<GpuCmdOp>(ph.op);
        if (op == GpuCmdOp::CreateBufferPool) {
            GpuCmdCreateBufferPool p{};
            std::memcpy(&p, stream.data() + pos, sizeof(p));
            saw_pool = true;
            EXPECT_EQ(p.guest_ram_offset, ~0ULL);
        } else if (op == GpuCmdOp::UploadBufferData) {
            GpuCmdUploadBufferData p{};
            std::memcpy(&p, stream.data() + pos, sizeof(p));
            if (p.offset == 0x2000u && p.size == 16u) {
                saw_cb1_upload = true;
                f32 staged[4]{};
                std::memcpy(staged, reinterpret_cast<const void*>(static_cast<uintptr_t>(p.guest_ram_offset)), 16);
                EXPECT_EQ(staged[0], 0.03125f);
                EXPECT_EQ(staged[1], 0.15f);
                EXPECT_EQ(staged[2], 0.12f);
                EXPECT_EQ(staged[3], 0.05f);
            }
        }
        pos += ph.byte_size;
    }
    EXPECT_TRUE(saw_pool);
    EXPECT_TRUE(saw_cb1_upload);
    std::cout << "  Verified non-contiguous CPU_NO_ACCESS pool guard + cb1 PTE-walked upload.\n";
}

void TestBcnTextureRecompression() {
    std::cout << "[TEST] BCn texture recompression (rgbcx BC3 + bc7enc BC7)...\n";
    constexpr u32 kW = 128;
    constexpr u32 kH = 128;
    std::vector<u8> src(kW * kH * 4u);
    for (u32 y = 0; y < kH; ++y) {
        for (u32 x = 0; x < kW; ++x) {
            const size_t i = (y * kW + x) * 4u;
            // Smooth RGB gradient + sharp circular alpha cutout (exercises both Mode 5 and Mode 6)
            const f32 dx = static_cast<f32>(x) - 64.0f;
            const f32 dy = static_cast<f32>(y) - 64.0f;
            const f32 dist = std::sqrt(dx * dx + dy * dy);
            src[i + 0] = static_cast<u8>((x * 2u) & 0xFFu);
            src[i + 1] = static_cast<u8>((y * 2u) & 0xFFu);
            src[i + 2] = static_cast<u8>(((x + y) & 0xFFu));
            src[i + 3] = (dist < 40.0f) ? 255u : ((dist < 52.0f) ? static_cast<u8>(255.0f * (52.0f - dist) / 12.0f) : 0u);
        }
    }

    const u32 expected_bytes = BcnCompressedByteSize(kW, kH);
    EXPECT_EQ(expected_bytes, (kW / 4u) * (kH / 4u) * 16u);
    EXPECT_EQ(expected_bytes * 4u, static_cast<u32>(src.size()));

    std::vector<u8> out_bc3(expected_bytes);
    std::vector<u8> out_bc7_fast(expected_bytes);
    std::vector<u8> out_bc7_hq(expected_bytes);

    InitBcnEncoder();
    auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(EncodeRgba8ToBcn(src.data(), kW, kH, BcnRecompressFormat::Bc3, out_bc3.data(), expected_bytes), expected_bytes);
    auto t1 = std::chrono::steady_clock::now();
    EXPECT_EQ(EncodeRgba8ToBcn(src.data(), kW, kH, BcnRecompressFormat::Bc7Fast, out_bc7_fast.data(), expected_bytes), expected_bytes);
    auto t2 = std::chrono::steady_clock::now();
    EXPECT_EQ(EncodeRgba8ToBcn(src.data(), kW, kH, BcnRecompressFormat::Bc7Quality, out_bc7_hq.data(), expected_bytes), expected_bytes);
    auto t3 = std::chrono::steady_clock::now();

    const double ms_bc3 = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_bc7f = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double ms_bc7q = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // Small non-multiple-of-4 sub-mip edge clamping (2x2 -> 1 block = 16 bytes)
    const u8 mip2x2[16] = {
        255, 0, 0, 255,   0, 255, 0, 200,
        0, 0, 255, 128,   255, 255, 0, 64,
    };
    u8 mip_out[16]{};
    EXPECT_EQ(EncodeRgba8ToBcn(mip2x2, 2, 2, BcnRecompressFormat::Bc7Fast, mip_out, sizeof(mip_out)), 16u);
    EXPECT_EQ(EncodeRgba8ToBcn(mip2x2, 2, 2, BcnRecompressFormat::Bc3, mip_out, sizeof(mip_out)), 16u);
    EXPECT_EQ(EncodeRgba8ToBcn(mip2x2, 2, 2, BcnRecompressFormat::None, mip_out, sizeof(mip_out)), 0u);
    EXPECT_EQ(EncodeRgba8ToBcn(mip2x2, 2, 2, BcnRecompressFormat::Bc3, mip_out, 8u), 0u);

#ifdef WASMNX_HAS_BCN_TESTS
    auto compute_psnr = [&](const std::vector<u8>& decoded) -> double {
        double mse = 0.0;
        for (size_t i = 0; i < src.size(); ++i) {
            const double d = static_cast<double>(src[i]) - static_cast<double>(decoded[i]);
            mse += d * d;
        }
        mse /= static_cast<double>(src.size());
        return (mse <= 1e-9) ? 99.0 : (10.0 * std::log10((255.0 * 255.0) / mse));
    };

    std::vector<u8> dec_bc3(src.size());
    std::vector<u8> dec_bc7_fast(src.size());
    std::vector<u8> dec_bc7_hq(src.size());
    for (u32 by = 0; by < kH / 4u; ++by) {
        for (u32 bx = 0; bx < kW / 4u; ++bx) {
            const size_t blk_off = (by * (kW / 4u) + bx) * 16u;
            u8 p3[64]{};
            rgbcx::unpack_bc3(out_bc3.data() + blk_off, p3, rgbcx::bc1_approx_mode::cBC1Ideal);
            bc7decomp::color_rgba p7f[16]{};
            bc7decomp::color_rgba p7q[16]{};
            EXPECT_TRUE(bc7decomp::unpack_bc7(out_bc7_fast.data() + blk_off, p7f));
            EXPECT_TRUE(bc7decomp::unpack_bc7(out_bc7_hq.data() + blk_off, p7q));
            for (u32 y = 0; y < 4u; ++y) {
                const size_t row_off = ((by * 4u + y) * kW + bx * 4u) * 4u;
                std::memcpy(dec_bc3.data() + row_off, p3 + y * 16u, 16u);
                std::memcpy(dec_bc7_fast.data() + row_off, &p7f[y * 4u], 16u);
                std::memcpy(dec_bc7_hq.data() + row_off, &p7q[y * 4u], 16u);
            }
        }
    }

    const double psnr_bc3 = compute_psnr(dec_bc3);
    const double psnr_bc7f = compute_psnr(dec_bc7_fast);
    const double psnr_bc7q = compute_psnr(dec_bc7_hq);
    std::cout << "  128x128 RGBA8 -> BC3: " << ms_bc3 << " ms (PSNR=" << psnr_bc3
              << " dB) | BC7Fast: " << ms_bc7f << " ms (PSNR=" << psnr_bc7f
              << " dB) | BC7Quality: " << ms_bc7q << " ms (PSNR=" << psnr_bc7q << " dB)\n";
    EXPECT_TRUE(psnr_bc3 > 38.0);
    EXPECT_TRUE(psnr_bc7f > 44.0);
    EXPECT_TRUE(psnr_bc7q >= psnr_bc7f);
#endif
}

void TestBcTranscoding() {
    std::printf("[TEST] BC textures convert for GPUs without BC...\n");
#if defined(WASMNX_HAS_BCN_TESTS)
    // Red to blue, one texel of each of the four colors per row
    const std::array<u8, 8> bc1{0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4};
    std::array<u8, 16> astc{};
    EXPECT_TRUE(TranscodeBcToAstc4x4(bc1.data(), 8, 1, 1, BcSourceFormat::Bc1, 0, astc.data(), 16) == 16);
    EXPECT_TRUE((astc[0] | ((astc[1] & 7) << 8)) == 0x042);  // 4x4 texels, 2-bit weights
    EXPECT_TRUE(((astc[1] >> 5) | ((astc[2] & 1) << 3)) == 8);  // Two RGB endpoints
    EXPECT_TRUE(TranscodeBcToAstc4x4(bc1.data(), 8, 1, 1, BcSourceFormat::Bc1, 0, astc.data(), 15) == 0);
    EXPECT_TRUE(TranscodeBcToAstc4x4(bc1.data(), 4, 1, 1, BcSourceFormat::Bc1, 0, astc.data(), 16) == 0);

    std::array<u8, 16> bc3{};
    bc3[0] = 255;
    bc3[2] = 0x01;  // The first texel is transparent, the others are opaque
    std::copy(bc1.begin(), bc1.end(), bc3.begin() + 8);
    EXPECT_TRUE(TranscodeBcToAstc4x4(bc3.data(), 16, 1, 1, BcSourceFormat::Bc3, 0, astc.data(), 16) == 16);
    EXPECT_TRUE((astc[0] | ((astc[1] & 7) << 8)) == 0x442);  // Alpha has its own weights

    // Signed and unsigned channels unpack to exactly what the hardware reads
    const std::array<u8, 16> bc5{0x81, 0x7F, 0x08, 0, 0, 0, 0, 0, 200, 100, 0x0A, 0, 0, 0, 0, 0};
    std::array<u8, 32> rg{};
    EXPECT_TRUE(UnpackBc4Or5(bc5.data(), 16, 1, 1, 2, true, rg.data(), 32) == 32);
    EXPECT_TRUE(rg[0] == 0x81 && rg[2] == 0x7F && rg[4] == 0x81);
    EXPECT_TRUE(UnpackBc4Or5(bc5.data(), 16, 1, 1, 2, false, rg.data(), 32) == 32);
    EXPECT_TRUE(rg[1] == 186 && rg[3] == 100 && rg[5] == 200);
#endif
}

void TestNvnCommandListReclamation() {
    std::cout << "[TEST] NVN command list reclamation & bounded memory budget...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(8ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev = kRamBase + 0x1000;
    const VAddr dev_b = kRamBase + 0x5000;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x6000;
    const VAddr pool = kRamBase + 0x7000;
    const VAddr pool_storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, pool_storage, 0x40000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr cb = kRamBase + 0x8000;
    const VAddr static_cb = kRamBase + 0x9000;
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, static_cb, dev), 1);

    // Record a reusable static secondary command list in dedicated slice [0x20000, 0x30000)
    const VAddr static_ctrl = kRamBase + 0x20000;
    rt.CommandBufferAddCommandMemory(mem, static_cb, pool, 0x20000, 0x10000);
    rt.CommandBufferAddControlMemory(mem, static_cb, static_ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, static_cb);
    rt.CommandBufferBarrier(mem, static_cb, 1);
    const u64 static_handle = rt.CommandBufferEndRecording(mem, static_cb);
    EXPECT_TRUE(static_handle != 0);

    // Simulate 5,000 frames recycling ring buffer slices [0, 0x8000) and [0x8000, 0x10000)
    const VAddr frame_ctrl = kRamBase + 0x30000;
    const VAddr ubo_data = kRamBase + 0x40000;
    const VAddr call_arr = kRamBase + 0x50000;
    mem.Write<u64>(call_arr, static_handle);
    const u64 gpu_ubo = rt.MemoryPoolGetBufferAddress(mem, pool) + 0x30000;

    for (u32 frame = 0; frame < 5000; ++frame) {
        const u64 ring_off = (frame & 1u) ? 0x8000ULL : 0x0ULL;
        const VAddr ctrl_off = frame_ctrl + ((frame & 1u) ? 0x1000ULL : 0x0ULL);
        rt.CommandBufferAddCommandMemory(mem, cb, pool, ring_off, 0x8000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl_off, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferUpdateUniformBuffer(mem, cb, gpu_ubo, 4096, 0, 4096, ubo_data);
        rt.CommandBufferCallCommands(mem, cb, 1, call_arr);
        const u64 h = rt.CommandBufferEndRecording(mem, cb);
        EXPECT_TRUE(h != 0);
    }

    // Ring recycling must keep live lists tiny (2 frame slices + 1 static secondary list)
    EXPECT_TRUE(rt.RecordedCommandListCount() <= 4);
    EXPECT_TRUE(rt.RecordedCommandListBytes() < 256ULL * 1024);

    // Explicit DeviceFinalizeCommandHandle must reclaim static list in O(1)
    const u64 before_fin = rt.RecordedCommandListCount();
    rt.DeviceFinalizeCommandHandle(static_handle);
    EXPECT_EQ(rt.RecordedCommandListCount(), before_fin - 1);

    // Verify >4096 (e.g. 8000) simultaneously live static command lists survive without premature eviction
    std::vector<u64> many_handles;
    many_handles.reserve(8000);
    for (u32 i = 0; i < 8000; ++i) {
        const u64 cmd_off = 0x10000ULL + static_cast<u64>(i) * 8ULL;
        const VAddr ctrl_va = kRamBase + 0x200000ULL + static_cast<u64>(i) * 8ULL;
        rt.CommandBufferAddCommandMemory(mem, static_cb, pool, cmd_off, 8);
        rt.CommandBufferAddControlMemory(mem, static_cb, ctrl_va, 8);
        rt.CommandBufferBeginRecording(mem, static_cb);
        rt.CommandBufferBarrier(mem, static_cb, 1);
        many_handles.push_back(rt.CommandBufferEndRecording(mem, static_cb));
    }
    EXPECT_TRUE(rt.RecordedCommandListCount() >= 8000);
    for (u64 h : many_handles) {
        rt.DeviceFinalizeCommandHandle(h);
    }
    EXPECT_TRUE(rt.RecordedCommandListCount() <= 4);
    std::cout << "  After 5,000 frames + 8,000 static list roundtrip: live lists="
              << rt.RecordedCommandListCount()
              << ", bytes=" << rt.RecordedCommandListBytes() << " (zero leak).\n";

    // Verify overlapping-slice cache invalidation in EnsureBufferSliceUploaded
    const VAddr q_b = kRamBase + 0xA000;
    const VAddr q = kRamBase + 0xB000;
    const VAddr sub_arr = kRamBase + 0xC000;
    rt.QueueBuilderSetDefaults(mem, q_b);
    rt.QueueBuilderSetDevice(mem, q_b, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, q_b), 1);

    auto count_uploads_in_stream = [&](const std::vector<u8>& stream) -> u32 {
        u32 n = 0;
        if (stream.size() < sizeof(GpuCmdStreamHeader)) return 0;
        size_t off = sizeof(GpuCmdStreamHeader);
        while (off + sizeof(GpuCmdHeader) <= stream.size()) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::UploadBufferData) ++n;
            off += hdr.byte_size;
        }
        return n;
    };

    const u64 ubo_gpu = rt.MemoryPoolGetBufferAddress(mem, pool) + 0x38000;
    const VAddr ubo_cpu = pool_storage + 0x38000;
    auto submit_bind = [&](u64 sz) -> u32 {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, frame_ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferBindUniformBuffer(mem, cb, kNvnStageVertex, 0, ubo_gpu, sz);
        const u64 h = rt.CommandBufferEndRecording(mem, cb);
        mem.Write<u64>(sub_arr, h);
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        rt.DeviceFinalizeCommandHandle(h);
        return count_uploads_in_stream(rt.DrainCommands());
    };

    // Frame 1: bind [0..256) with pattern A -> 1 upload
    std::vector<u8> pat_a(256, 0xAA);
    std::vector<u8> pat_b(512, 0xBB);
    mem.WriteBytes(ubo_cpu, pat_a.data(), pat_a.size());
    EXPECT_EQ(submit_bind(256), 1u);
    // Frame 2: same [0..256) with pattern A -> dedup hit (0 uploads)
    EXPECT_EQ(submit_bind(256), 0u);
    // Frame 3: overlapping [0..512) with pattern B -> 1 upload (invalidates [0..256))
    mem.WriteBytes(ubo_cpu, pat_b.data(), pat_b.size());
    EXPECT_EQ(submit_bind(512), 1u);
    // Frame 4: restore pattern A in [0..256) -> MUST upload (1 upload, not stale hit!)
    mem.WriteBytes(ubo_cpu, pat_a.data(), pat_a.size());
    EXPECT_EQ(submit_bind(256), 1u);

    // Verify linear sub-allocation across a shared command/control arena (agl / nn::gfx pattern):
    // each Begin/End advances Get*MemoryUsed() > 0 and stores only the actually used slice,
    // so subsequent AddCommandMemory(cursor, remaining) calls do NOT erase earlier display lists.
    const u64 arena_cmd_size = 0x10000;
    const u64 arena_ctrl_size = 0x4000;
    const VAddr arena_ctrl_base = kRamBase + 0x300000ULL;
    u64 cmd_cursor = 0x40000;
    u64 ctrl_cursor = 0;
    std::vector<u64> linear_handles;
    for (u32 i = 0; i < 20; ++i) {
        const u64 cmd_rem = arena_cmd_size - (cmd_cursor - 0x40000);
        const u64 ctrl_rem = arena_ctrl_size - ctrl_cursor;
        rt.CommandBufferAddCommandMemory(mem, cb, pool, cmd_cursor, cmd_rem);
        rt.CommandBufferAddControlMemory(mem, cb, arena_ctrl_base + ctrl_cursor, ctrl_rem);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferBindUniformBuffer(mem, cb, kNvnStageVertex, 0, ubo_gpu, 256);
        rt.CommandBufferDrawArrays(mem, cb, 4 /* TRIANGLES */, 0, 3, 0, 1);
        const u64 h = rt.CommandBufferEndRecording(mem, cb);
        EXPECT_TRUE(h != 0);
        const u64 used_cmd = rt.CommandBufferGetCommandMemoryUsed(mem, cb);
        const u64 used_ctrl = rt.CommandBufferGetControlMemoryUsed(mem, cb);
        EXPECT_TRUE(used_cmd >= 4 && (used_cmd % 4) == 0);
        EXPECT_TRUE(used_ctrl >= 8 && (used_ctrl % 8) == 0);
        cmd_cursor += used_cmd;
        ctrl_cursor += used_ctrl;
        linear_handles.push_back(h);
    }
    EXPECT_TRUE(rt.RecordedCommandListCount() >= 20);

    // Submit all 20 sub-allocated display lists and verify every draw survives & executes!
    rt.DrainCommands();
    const VAddr multi_sub_arr = kRamBase + 0xD000;
    for (size_t i = 0; i < linear_handles.size(); ++i) {
        mem.Write<u64>(multi_sub_arr + i * 8, linear_handles[i]);
    }
    rt.QueueSubmitCommands(mem, q, static_cast<i32>(linear_handles.size()), multi_sub_arr);
    {
        const auto stream = rt.DrainCommands();
        u32 draw_count = 0;
        size_t off = sizeof(GpuCmdStreamHeader);
        while (off + sizeof(GpuCmdHeader) <= stream.size()) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::DrawArrays) ++draw_count;
            off += hdr.byte_size;
        }
        EXPECT_EQ(draw_count, 20u);
    }

    // Merely resetting the arena via AddCommandMemory/AddControlMemory must NOT eagerly nuke
    // existing display lists (persistent material lists in the same pool must survive).
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x40000, arena_cmd_size);
    rt.CommandBufferAddControlMemory(mem, cb, arena_ctrl_base, arena_ctrl_size);
    EXPECT_TRUE(rt.RecordedCommandListCount() >= 20);
    // Once subsequent frames advance past the in-flight grace window and overwrite the wrapped
    // slots via EndRecording, the stale lists are reclaimed cleanly without leaking.
    for (u32 f = 0; f < 5; ++f) {
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x40000, arena_cmd_size);
        rt.CommandBufferAddControlMemory(mem, cb, arena_ctrl_base, arena_ctrl_size);
        for (u32 j = 0; j < 20; ++j) {
            rt.CommandBufferBeginRecording(mem, cb);
            rt.CommandBufferDrawArrays(mem, cb, 4 /* TRIANGLES */, 0, 3, 0, 1);
            const u64 h = rt.CommandBufferEndRecording(mem, cb);
            mem.Write<u64>(multi_sub_arr + j * 8, h);
        }
        rt.QueueSubmitCommands(mem, q, 20, multi_sub_arr);
        rt.DrainCommands();
    }
    EXPECT_TRUE(rt.RecordedCommandListCount() <= 104);

    // Verify virtual memory pool textures (storage=0, non-zero offset) NEVER emit UploadTexture from 0x0
    const VAddr vpool_b = kRamBase + 0xE000;
    const VAddr vpool = kRamBase + 0xE100;
    rt.MemoryPoolBuilderSetDefaults(mem, vpool_b);
    rt.MemoryPoolBuilderSetDevice(mem, vpool_b, dev);
    rt.MemoryPoolBuilderSetFlags(mem, vpool_b, kNvnPoolVirtual | kNvnPoolCpuNoAccess | kNvnPoolGpuCached);
    rt.MemoryPoolBuilderSetStorage(mem, vpool_b, 0, 0x1000000);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, vpool, vpool_b), 1);

    const VAddr vtex_b = kRamBase + 0xE200;
    const VAddr vtex = kRamBase + 0xE300;
    rt.TextureBuilderSetDefaults(mem, vtex_b);
    rt.TextureBuilderSetDevice(mem, vtex_b, dev);
    rt.TextureBuilderSetTarget(mem, vtex_b, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, vtex_b, 1280, 720);
    rt.TextureBuilderSetFormat(mem, vtex_b, 53 /* RGBA8 */);
    rt.TextureBuilderSetStorage(mem, vtex_b, vpool, 0x400000);
    EXPECT_EQ(rt.TextureInitialize(mem, vtex, vtex_b), 1);

    rt.DrainCommands();
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, frame_ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    const VAddr vtex_arr = kRamBase + 0xE400;
    mem.Write<u64>(vtex_arr, vtex);
    rt.CommandBufferSetRenderTargets(mem, cb, 1, vtex_arr, 0, 0, 0);
    const u64 vh = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, vh);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);
    rt.DeviceFinalizeCommandHandle(vh);
    {
        const auto stream = rt.DrainCommands();
        u32 tex_uploads = 0;
        size_t off = sizeof(GpuCmdStreamHeader);
        while (off + sizeof(GpuCmdHeader) <= stream.size()) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::UploadTexture) ++tex_uploads;
            off += hdr.byte_size;
        }
        EXPECT_EQ(tex_uploads, 0u);
    }

    // Verify CPU_UNCACHED linear textures written via raw storage pointer WITHOUT calling
    // nvnMemoryPoolMap (e.g. Cave Story+ KAGE procedural minimap) re-upload on content change
    // and deduplicate when bound unchanged.
    const VAddr lin_pool_b = kRamBase + 0xF000;
    const VAddr lin_pool = kRamBase + 0xF100;
    const VAddr lin_storage = kRamBase + 0x380000;
    rt.MemoryPoolBuilderSetDefaults(mem, lin_pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, lin_pool_b, dev);
    rt.MemoryPoolBuilderSetFlags(mem, lin_pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    rt.MemoryPoolBuilderSetStorage(mem, lin_pool_b, lin_storage, 0x20000);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, lin_pool, lin_pool_b), 1);
    // Intentionally do NOT call rt.MemoryPoolMap(mem, lin_pool)

    const VAddr lin_tex_b = kRamBase + 0xF200;
    const VAddr lin_tex = kRamBase + 0xF300;
    rt.TextureBuilderSetDefaults(mem, lin_tex_b);
    rt.TextureBuilderSetDevice(mem, lin_tex_b, dev);
    rt.TextureBuilderSetFlags(mem, lin_tex_b, 0x10 /* kNvnTexFlagLinear */);
    rt.TextureBuilderSetTarget(mem, lin_tex_b, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, lin_tex_b, 32, 32);
    rt.TextureBuilderSetFormat(mem, lin_tex_b, 53 /* RGBA8 */);
    rt.TextureBuilderSetStride(mem, lin_tex_b, 32 * 4);
    rt.TextureBuilderSetStorage(mem, lin_tex_b, lin_pool, 0);
    EXPECT_EQ(rt.TextureInitialize(mem, lin_tex, lin_tex_b), 1);

    const VAddr lin_tpool = kRamBase + 0xF400;
    const VAddr lin_spool = kRamBase + 0xF500;
    EXPECT_EQ(rt.TexturePoolInitialize(mem, lin_tpool, lin_pool, 0x10000, 16), 1);
    EXPECT_EQ(rt.SamplerPoolInitialize(mem, lin_spool, lin_pool, 0x12000, 16), 1);
    rt.TexturePoolRegisterTexture(mem, lin_tpool, 1, lin_tex, 0);
    const u64 lin_handle = rt.DeviceGetTextureHandle(1, 0);

    auto submit_bind_lin_tex = [&]() -> u32 {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, frame_ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferSetTexturePool(mem, cb, lin_tpool);
        rt.CommandBufferSetSamplerPool(mem, cb, lin_spool);
        rt.CommandBufferBindTexture(mem, cb, kNvnStageFragment, 0, lin_handle);
        const u64 h = rt.CommandBufferEndRecording(mem, cb);
        mem.Write<u64>(sub_arr, h);
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        rt.DeviceFinalizeCommandHandle(h);
        const auto stream = rt.DrainCommands();
        u32 n = 0;
        size_t off = sizeof(GpuCmdStreamHeader);
        while (off + sizeof(GpuCmdHeader) <= stream.size()) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::UploadTexture) ++n;
            off += hdr.byte_size;
        }
        return n;
    };

    // Initial bind with all-zero texels skips initial upload
    EXPECT_EQ(submit_bind_lin_tex(), 0u);
    // CPU writes green minimap pixels directly into unmapped CPU_UNCACHED storage -> MUST upload
    mem.Write<u32>(lin_storage + 64, 0xFF00FF00u);
    EXPECT_EQ(submit_bind_lin_tex(), 1u);
    // Next frame unchanged -> deduped (0 uploads)
    EXPECT_EQ(submit_bind_lin_tex(), 0u);
    // CPU updates another minimap pixel -> MUST upload again
    mem.Write<u32>(lin_storage + 68, 0xFF00CC00u);
    EXPECT_EQ(submit_bind_lin_tex(), 1u);

    // Verify ClearColor propagates NVNclearColorMask (e.g. 0x8 alpha-only) and SetRenderTargets
    // forwards NVNtextureView baseMipLevel / baseArrayLayer with mip-scaled RT dimensions.
    const VAddr mip_tex_b = kRamBase + 0xF600;
    const VAddr mip_tex = kRamBase + 0xF700;
    const VAddr mip_view = kRamBase + 0xF800;
    const VAddr rt_colors_arr = kRamBase + 0xF900;
    const VAddr rt_views_arr = kRamBase + 0xF940;
    const VAddr clear_rgba = kRamBase + 0xF980;
    rt.TextureBuilderSetDefaults(mem, mip_tex_b);
    rt.TextureBuilderSetDevice(mem, mip_tex_b, dev);
    rt.TextureBuilderSetTarget(mem, mip_tex_b, kNvnTarget2DArray);
    rt.TextureBuilderSetSize3D(mem, mip_tex_b, 480, 272, 4);
    rt.TextureBuilderSetLevels(mem, mip_tex_b, 5);
    rt.TextureBuilderSetFormat(mem, mip_tex_b, 53 /* RGBA8 */);
    rt.TextureBuilderSetStorage(mem, mip_tex_b, pool, 0x40000);
    EXPECT_EQ(rt.TextureInitialize(mem, mip_tex, mip_tex_b), 1);

    rt.TextureViewSetDefaults(mem, mip_view);
    rt.TextureViewSetLevels(mem, mip_view, 2, 1);
    rt.TextureViewSetLayers(mem, mip_view, 3, 1);
    mem.Write<u64>(rt_colors_arr, mip_tex);
    mem.Write<u64>(rt_views_arr, mip_view);
    mem.Write<f32>(clear_rgba + 0, 0.25f);
    mem.Write<f32>(clear_rgba + 4, 0.50f);
    mem.Write<f32>(clear_rgba + 8, 0.75f);
    mem.Write<f32>(clear_rgba + 12, 0.0f);

    rt.DrainCommands();
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, frame_ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_colors_arr, rt_views_arr, 0, 0);
    rt.CommandBufferClearColor(mem, cb, 0, clear_rgba, 0x8 /* alpha only */);
    const u64 mask_h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, mask_h);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);
    rt.DeviceFinalizeCommandHandle(mask_h);

    const auto mask_stream = rt.DrainCommands();
    bool saw_rt_mip = false;
    bool saw_masked_clear = false;
    size_t m_off = sizeof(GpuCmdStreamHeader);
    while (m_off + sizeof(GpuCmdHeader) <= mask_stream.size()) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, mask_stream.data() + m_off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::SetRenderTargets &&
            hdr.byte_size >= sizeof(GpuCmdSetRenderTargets)) {
            GpuCmdSetRenderTargets pkt{};
            std::memcpy(&pkt, mask_stream.data() + m_off, sizeof(pkt));
            EXPECT_EQ(pkt.width, 120u);
            EXPECT_EQ(pkt.height, 68u);
            EXPECT_EQ(static_cast<u32>(pkt.color_view_mips[0]), 2u);
            EXPECT_EQ(static_cast<u32>(pkt.color_view_layers[0]), 3u);
            saw_rt_mip = true;
        } else if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::ClearColor &&
                   hdr.byte_size >= sizeof(GpuCmdClearColor)) {
            GpuCmdClearColor pkt{};
            std::memcpy(&pkt, mask_stream.data() + m_off, sizeof(pkt));
            EXPECT_EQ(pkt.mask, 0x8u);
            EXPECT_EQ(pkt.rt_index, 0u);
            saw_masked_clear = true;
        }
        m_off += hdr.byte_size;
    }
    EXPECT_TRUE(saw_rt_mip);
    EXPECT_TRUE(saw_masked_clear);

    // Verify NVNtexture POD copy + TextureFinalize(&tmp) does NOT destroy the original live texture,
    // and bitwise move (dst = src; TextureFinalize(&src)) transparently recovers dst on next use.
    const VAddr tmp_tex = kRamBase + 0xFA00;
    const VAddr dst_tex = kRamBase + 0xFB00;
    u8 raw_tex[0x80]{};
    EXPECT_TRUE(mem.ReadBytes(mip_tex, raw_tex, sizeof(raw_tex)));
    mem.WriteBytes(tmp_tex, raw_tex, sizeof(raw_tex));
    rt.DrainCommands();
    rt.TextureFinalize(mem, tmp_tex);
    const auto tmp_fin_stream = rt.DrainCommands();
    u32 tmp_destroys = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= tmp_fin_stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, tmp_fin_stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::DestroyTexture) ++tmp_destroys;
        off += hdr.byte_size;
    }
    EXPECT_EQ(tmp_destroys, 0u);
    EXPECT_EQ(mem.Read<u32>(tmp_tex + nvn_off::kTexHostId), 0u);
    EXPECT_TRUE(mem.Read<u32>(mip_tex + nvn_off::kTexHostId) != 0u);

    // Bitwise move dst = mip_tex, finalize original mip_tex, then bind dst as RT -> must recover same tex_id.
    const u32 orig_id = mem.Read<u32>(mip_tex + nvn_off::kTexHostId);
    mem.WriteBytes(dst_tex, raw_tex, sizeof(raw_tex));
    rt.TextureFinalize(mem, mip_tex);
    rt.DrainCommands();
    mem.Write<u64>(rt_colors_arr, dst_tex);
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, frame_ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_colors_arr, 0, 0, 0);
    const u64 rec_h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, rec_h);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);
    rt.DeviceFinalizeCommandHandle(rec_h);
    const auto rec_stream = rt.DrainCommands();
    u32 rec_creates = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= rec_stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, rec_stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::CreateTexture) ++rec_creates;
        off += hdr.byte_size;
    }
    EXPECT_EQ(rec_creates, 1u);
    EXPECT_EQ(mem.Read<u32>(dst_tex + nvn_off::kTexHostId), orig_id);
}

void TestNvnDeferredAndSeparateBindings() {
    std::cout << "[Test] NVN deferred & separate texture/sampler/UBO bindings..." << std::endl;
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4 * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x2000;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x5000;
    const VAddr pool = kRamBase + 0x5100;
    const VAddr pool_storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, pool_storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);
    const u64 pool_gpu_addr = rt.MemoryPoolGetBufferAddress(mem, pool);

    const VAddr q_b = kRamBase + 0x6000;
    const VAddr q = kRamBase + 0x6100;
    rt.QueueBuilderSetDefaults(mem, q_b);
    rt.QueueBuilderSetDevice(mem, q_b, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, q_b), 1);

    const VAddr tex_pool = kRamBase + 0x7000;
    const VAddr samp_pool = kRamBase + 0x7100;
    EXPECT_EQ(rt.TexturePoolInitialize(mem, tex_pool, pool, 0x10000, 64), 1);
    EXPECT_EQ(rt.SamplerPoolInitialize(mem, samp_pool, pool, 0x20000, 64), 1);

    const VAddr tb = kRamBase + 0x7200;
    const VAddr tex_a = kRamBase + 0x7300;
    const VAddr tex_b = kRamBase + 0x7400;
    for (int i = 0; i < 2; ++i) {
        rt.TextureBuilderSetDefaults(mem, tb);
        rt.TextureBuilderSetDevice(mem, tb, dev);
        rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
        rt.TextureBuilderSetSize2D(mem, tb, 16, 16);
        rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
        rt.TextureBuilderSetStorage(mem, tb, pool, 0x30000 + static_cast<u64>(i) * 0x10000);
        EXPECT_EQ(rt.TextureInitialize(mem, i == 0 ? tex_a : tex_b, tb), 1);
    }
    const u32 tex_a_id = mem.Read<u32>(tex_a + nvn_off::kTexHostId);
    const u32 tex_b_id = mem.Read<u32>(tex_b + nvn_off::kTexHostId);
    rt.TexturePoolRegisterTexture(mem, tex_pool, 2, tex_a, 0);
    rt.TexturePoolRegisterTexture(mem, tex_pool, 3, tex_b, 0);

    const VAddr sb = kRamBase + 0x7500;
    const VAddr samp_a = kRamBase + 0x7600;
    rt.SamplerBuilderSetDefaults(mem, sb);
    rt.SamplerBuilderSetDevice(mem, sb, dev);
    EXPECT_EQ(rt.SamplerInitialize(mem, samp_a, sb), 1);
    const u32 samp_a_id = mem.Read<u32>(samp_a + nvn_off::kSampHostId);
    rt.SamplerPoolRegisterSampler(mem, samp_pool, 5, samp_a);

    const VAddr cb = kRamBase + 0x8000;
    const VAddr ctrl = kRamBase + 0x9000;
    const VAddr def_tex_arr = kRamBase + 0xA000;
    const VAddr def_ubo_arr = kRamBase + 0xA100;
    const VAddr def_sep_tex_arr = kRamBase + 0xA200;
    const VAddr def_sep_samp_arr = kRamBase + 0xA300;
    const VAddr sub_arr = kRamBase + 0xA400;
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    // Record with zeroed deferred arrays so record-time dereference would bind nothing.
    mem.Write<u64>(def_tex_arr, 0);
    mem.Write<u64>(def_ubo_arr, 0);
    mem.Write<u64>(def_ubo_arr + 8, 0);
    mem.Write<u64>(def_sep_tex_arr, 0);
    mem.Write<u64>(def_sep_samp_arr, 0);

    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferSetTexturePool(mem, cb, tex_pool);
    rt.CommandBufferSetSamplerPool(mem, cb, samp_pool);
    rt.CommandBufferBindTexturesDeferred(mem, cb, 1 /* FRAGMENT */, 0, 1, def_tex_arr);
    rt.CommandBufferBindUniformBuffersDeferred(mem, cb, 1 /* FRAGMENT */, 2, 1, def_ubo_arr);
    rt.CommandBufferBindSeparateTexturesDeferred(mem, cb, 1 /* FRAGMENT */, 4, 1, def_sep_tex_arr);
    rt.CommandBufferBindSeparateSamplersDeferred(mem, cb, 1 /* FRAGMENT */, 4, 1, def_sep_samp_arr);
    const u64 cmd_h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, cmd_h);

    auto submit_and_find = [&](u32& out_slot0_tex, u32& out_slot0_samp,
                               u32& out_slot4_tex, u32& out_slot4_samp,
                               u64& out_ubo_off, u64& out_ubo_sz) {
        rt.DrainCommands();
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        const auto stream = rt.DrainCommands();
        out_slot0_tex = out_slot0_samp = out_slot4_tex = out_slot4_samp = 0;
        out_ubo_off = out_ubo_sz = 0;
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::BindTextureSampler &&
                hdr.byte_size >= sizeof(GpuCmdBindTextureSampler)) {
                GpuCmdBindTextureSampler pkt{};
                std::memcpy(&pkt, stream.data() + off, sizeof(pkt));
                if (pkt.slot == 0u) {
                    out_slot0_tex = pkt.tex_id;
                    out_slot0_samp = pkt.sampler_id;
                } else if (pkt.slot == 4u) {
                    out_slot4_tex = pkt.tex_id;
                    out_slot4_samp = pkt.sampler_id;
                }
            } else if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::BindUniformBuffer &&
                       hdr.byte_size >= sizeof(GpuCmdBindBuffer)) {
                GpuCmdBindBuffer pkt{};
                std::memcpy(&pkt, stream.data() + off, sizeof(pkt));
                if (pkt.slot == 5u /* bank 2 + 3 */) {
                    out_ubo_off = pkt.offset;
                    out_ubo_sz = pkt.size;
                }
            }
            off += hdr.byte_size;
        }
    };

    // Submit 1: populate deferred arrays with tex_a / samp_a / UBO @ +0x50000.
    mem.Write<u64>(def_tex_arr, rt.DeviceGetTextureHandle(2, 5));
    mem.Write<u64>(def_ubo_arr, pool_gpu_addr + 0x50000);
    mem.Write<u64>(def_ubo_arr + 8, 256);
    mem.Write<u64>(def_sep_tex_arr, rt.DeviceGetSeparateTextureHandle(3));
    mem.Write<u64>(def_sep_samp_arr, rt.DeviceGetSeparateSamplerHandle(5));

    u32 s0_t = 0, s0_s = 0, s4_t = 0, s4_s = 0;
    u64 ubo_off = 0, ubo_sz = 0;
    submit_and_find(s0_t, s0_s, s4_t, s4_s, ubo_off, ubo_sz);
    EXPECT_EQ(s0_t, tex_a_id);
    EXPECT_EQ(s0_s, samp_a_id);
    EXPECT_EQ(s4_t, tex_b_id);
    EXPECT_EQ(s4_s, samp_a_id);
    EXPECT_EQ(ubo_off, 0x50000ULL);
    EXPECT_EQ(ubo_sz, 256ULL);

    // Submit 2 (same recorded handle): update deferred arrays to tex_b and UBO @ +0x60000.
    mem.Write<u64>(def_tex_arr, rt.DeviceGetTextureHandle(3, 5));
    mem.Write<u64>(def_ubo_arr, pool_gpu_addr + 0x60000);
    mem.Write<u64>(def_ubo_arr + 8, 512);
    submit_and_find(s0_t, s0_s, s4_t, s4_s, ubo_off, ubo_sz);
    EXPECT_EQ(s0_t, tex_b_id);
    EXPECT_EQ(s0_s, samp_a_id);
    EXPECT_EQ(ubo_off, 0x60000ULL);
    EXPECT_EQ(ubo_sz, 512ULL);

    rt.DeviceFinalizeCommandHandle(cmd_h);
}

void TestNvnTextureDeduplicationAndPoolFinalize() {
    std::cout << "[Test] NVN texture deduplication, in-place overwrite, and pool finalize cleanup..." << std::endl;
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4 * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x2000;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x5000;
    const VAddr pool = kRamBase + 0x5100;
    const VAddr pool_storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, pool_storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr tb = kRamBase + 0x6000;
    const VAddr primary_tex = kRamBase + 0x6100;
    const VAddr stack_tex = kRamBase + 0x6200;
    const VAddr qb = kRamBase + 0x8000;
    const VAddr q = kRamBase + 0x8100;
    const VAddr cb = kRamBase + 0x8200;
    const VAddr rt_arr = kRamBase + 0x8300;
    const VAddr sub_arr = kRamBase + 0x8400;
    const VAddr ctrl_mem = kRamBase + 0x9000;

    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    auto init_tex = [&](VAddr obj, u64 off, i32 w, i32 h) {
        rt.TextureBuilderSetDefaults(mem, tb);
        rt.TextureBuilderSetDevice(mem, tb, dev);
        rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
        rt.TextureBuilderSetSize2D(mem, tb, w, h);
        rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
        rt.TextureBuilderSetStorage(mem, tb, pool, off);
        EXPECT_EQ(rt.TextureInitialize(mem, obj, tb), 1);
    };

    auto bind_as_rt = [&](VAddr obj) {
        mem.Write<u64>(rt_arr, obj);
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl_mem, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_arr, 0, 0, 0);
        const u64 h = rt.CommandBufferEndRecording(mem, cb);
        mem.Write<u64>(sub_arr, h);
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        rt.DeviceFinalizeCommandHandle(h);
    };

    auto count_ops = [&](GpuCmdOp target_op) -> u32 {
        const auto stream = rt.DrainCommands();
        u32 n = 0;
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == target_op) ++n;
            off += hdr.byte_size;
        }
        return n;
    };

    rt.DrainCommands();
    init_tex(primary_tex, 0x10000, 1920, 1080);
    const u32 primary_id = mem.Read<u32>(primary_tex + nvn_off::kTexHostId);
    EXPECT_TRUE(primary_id != 0u);
    // Unused textures are lazily materialized only when actually bound on the GPU.
    EXPECT_EQ(count_ops(GpuCmdOp::CreateTexture), 0u);
    bind_as_rt(primary_tex);
    EXPECT_EQ(count_ops(GpuCmdOp::CreateTexture), 1u);

    // 500 transient stack wrappers pointing at the exact same storage must reuse primary_id.
    for (int i = 0; i < 500; ++i) {
        const VAddr transient = stack_tex + static_cast<VAddr>((i & 7) * 0x100);
        init_tex(transient, 0x10000, 1920, 1080);
        EXPECT_EQ(mem.Read<u32>(transient + nvn_off::kTexHostId), primary_id);
        rt.TextureFinalize(mem, transient);
    }
    EXPECT_EQ(count_ops(GpuCmdOp::CreateTexture), 0u);
    // Finalizing transient wrappers must not have destroyed the primary texture.
    EXPECT_EQ(rt.FindTextureIdAtGuestVa(pool_storage + 0x10000), primary_id);

    // Reusing the same stack NVNtexture address for a different texture must NOT destroy
    // primary_id (engines such as nn::gfx copy NVNtexture POD structs by value out of a
    // reused stack temporary).
    init_tex(primary_tex, 0x80000, 512, 512);
    const u32 second_id = mem.Read<u32>(primary_tex + nvn_off::kTexHostId);
    EXPECT_TRUE(second_id != 0u && second_id != primary_id);
    EXPECT_EQ(count_ops(GpuCmdOp::DestroyTexture), 0u);
    EXPECT_EQ(rt.FindTextureIdAtGuestVa(pool_storage + 0x10000), primary_id);
    bind_as_rt(primary_tex);
    EXPECT_EQ(count_ops(GpuCmdOp::CreateTexture), 1u);

    // Finalizing the owning MemoryPool must emit DestroyTexture for both live pool textures.
    rt.MemoryPoolFinalize(mem, pool);
    EXPECT_EQ(count_ops(GpuCmdOp::DestroyTexture), 2u);
}

void TestNvnCopyCommandsFormatsAndScissorClear() {
    std::cout << "[TEST] NVN CopyCommands deep copy, RT view reuse, per-RT write mask, scissor clear, and formats...\n";
    // Format table regressions (MK8DX HDR, NVN LSB->MSB 16-bit packed formats, scaled int-to-float, RGB10A2UI)
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(57)), static_cast<u32>(GpuFormat::ABGR4Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(58)), static_cast<u32>(GpuFormat::A1BGR5Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(59)), static_cast<u32>(GpuFormat::A1BGR5Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(60)), static_cast<u32>(GpuFormat::BGR565Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(64)), static_cast<u32>(GpuFormat::RGB9E5Ufloat));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(62)), static_cast<u32>(GpuFormat::RGB10A2Uint));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(99)), static_cast<u32>(GpuFormat::RGBA8Uscaled));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(102)), static_cast<u32>(GpuFormat::RGBA16Sscaled));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(149)), static_cast<u32>(GpuFormat::RGB565Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(151)), static_cast<u32>(GpuFormat::BGR5A1Unorm));
    EXPECT_EQ(static_cast<u32>(NvnFormatToGpuFormat(152)), static_cast<u32>(GpuFormat::RGB5A1Unorm));

    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(8ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev = kRamBase + 0x1000;
    const VAddr dev_b = kRamBase + 0x1800;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    const VAddr pool_storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, pool_storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr qb = kRamBase + 0x3000;
    const VAddr q = kRamBase + 0x3100;
    const VAddr cb_src = kRamBase + 0x3200;
    const VAddr cb_dst = kRamBase + 0x3300;
    const VAddr tb = kRamBase + 0x3400;
    const VAddr rt_tex = kRamBase + 0x3500;
    const VAddr tpool = kRamBase + 0x3600;
    const VAddr tview = kRamBase + 0x3700;
    const VAddr cmask = kRamBase + 0x3800;
    const VAddr rt_arr = kRamBase + 0x3900;
    const VAddr handle_arr = kRamBase + 0x3A00;
    const VAddr clear_rgba = kRamBase + 0x3B00;
    const VAddr ctrl_src = kRamBase + 0x4000;
    const VAddr ctrl_dst = kRamBase + 0x5000;

    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb_src, dev), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb_dst, dev), 1);

    // Create RT texture and register a swizzled view after marking it as RT: must NOT spawn empty alias
    rt.TextureBuilderSetDefaults(mem, tb);
    rt.TextureBuilderSetDevice(mem, tb, dev);
    rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, tb, 1280, 720);
    rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
    rt.TextureBuilderSetFlags(mem, tb, kNvnTexFlagCompressible);
    rt.TextureBuilderSetStorage(mem, tb, pool, 0x20000);
    EXPECT_EQ(rt.TextureInitialize(mem, rt_tex, tb), 1);
    const u32 rt_id = mem.Read<u32>(rt_tex + nvn_off::kTexHostId);

    EXPECT_EQ(rt.TexturePoolInitialize(mem, tpool, pool, 0x10000, 64), 1);
    rt.TextureViewSetDefaults(mem, tview);
    rt.TextureViewSetSwizzle(mem, tview, 2, 2, 2, 2);
    rt.TexturePoolRegisterTexture(mem, tpool, 5, rt_tex, tview);

    // Record a source command list in [0x0, 0x4000) with SetScissor + ClearColor + per-RT channel mask
    rt.ChannelMaskStateSetDefaults(mem, cmask);
    rt.ChannelMaskStateSetChannelMask(mem, cmask, 0, 1, 1, 0, 0);  // RT0 = RG (0x3)
    rt.ChannelMaskStateSetChannelMask(mem, cmask, 1, 0, 0, 1, 1);  // RT1 = BA (0xC)
    mem.Write<u64>(rt_arr, rt_tex);
    mem.Write<f32>(clear_rgba + 0, 0.25f);
    mem.Write<f32>(clear_rgba + 4, 0.50f);
    mem.Write<f32>(clear_rgba + 8, 0.75f);
    mem.Write<f32>(clear_rgba + 12, 1.0f);

    rt.CommandBufferAddCommandMemory(mem, cb_src, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb_src, ctrl_src, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_src);
    rt.CommandBufferSetRenderTargets(mem, cb_src, 1, rt_arr, 0, 0, 0);
    rt.CommandBufferSetScissor(mem, cb_src, 0, 0, 1280, 720);
    rt.CommandBufferClearColor(mem, cb_src, 0, clear_rgba, 0xF);
    rt.CommandBufferBindChannelMaskState(mem, cb_src, cmask);
    rt.CommandBufferDrawArrays(mem, cb_src, 4 /* TRIANGLES */, 0, 3, 0, 1);
    const u64 src_handle = rt.CommandBufferEndRecording(mem, cb_src);

    // Deep-copy src_handle into cb_dst, then immediately reclaim cb_src's command memory!
    mem.Write<u64>(handle_arr, src_handle);
    rt.CommandBufferAddCommandMemory(mem, cb_dst, pool, 0x4000, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb_dst, ctrl_dst, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_dst);
    rt.CommandBufferCopyCommands(mem, cb_dst, 1, handle_arr);
    const u64 dst_handle = rt.CommandBufferEndRecording(mem, cb_dst);

    // Reclaim cb_src's ring slice (would destroy src_handle if CopyCommands only aliased CallCommands)
    rt.CommandBufferAddCommandMemory(mem, cb_src, pool, 0x0, 0x4000);
    rt.DrainCommands();

    mem.Write<u64>(handle_arr, dst_handle);
    rt.QueueSubmitCommands(mem, q, 1, handle_arr);

    const auto stream = rt.DrainCommands();
    bool saw_scissor_before_clear = false;
    bool saw_clear = false;
    bool saw_per_rt_mask = false;
    u32 create_tex_count = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        const auto op = static_cast<GpuCmdOp>(hdr.op);
        if (op == GpuCmdOp::CreateTexture) {
            ++create_tex_count;
        } else if (op == GpuCmdOp::SetScissor && !saw_clear) {
            GpuCmdSetScissor sc{};
            std::memcpy(&sc, stream.data() + off, sizeof(sc));
            if (sc.w == 1280 && sc.h == 720) saw_scissor_before_clear = true;
        } else if (op == GpuCmdOp::ClearColor) {
            saw_clear = true;
        } else if (op == GpuCmdOp::SetPipelineState) {
            GpuCmdSetPipelineState ps{};
            std::memcpy(&ps, stream.data() + off, sizeof(ps));
            if ((hdr.flags & kGpuPipelineFlagPerRtWriteMask) != 0 &&
                (ps.color_write_mask & 0xFFu) == 0xC3u) {
                saw_per_rt_mask = true;
            }
        }
        off += hdr.byte_size;
    }
    EXPECT_TRUE(saw_scissor_before_clear);
    EXPECT_TRUE(saw_clear);
    EXPECT_TRUE(saw_per_rt_mask);
    // Only the single RT texture should be created (no disconnected empty view alias for slot 5)
    EXPECT_EQ(create_tex_count, 1u);
    EXPECT_EQ(rt.FindTextureIdAtGuestVa(pool_storage + 0x20000), rt_id);

    // CPU_NO_ACCESS BNTX texture registered with a swizzled TextureView and populated via
    // CopyBufferToTexture must keep its view swizzle (never stripped by is_gpu_owned_rt).
    const VAddr gpu_pool = kRamBase + 0x6000;
    const VAddr gpu_pb = kRamBase + 0x6200;
    const VAddr bntx_tex = kRamBase + 0x6400;
    const VAddr bntx_view = kRamBase + 0x6600;
    const VAddr region = kRamBase + 0x6700;
    rt.MemoryPoolBuilderSetDefaults(mem, gpu_pb);
    rt.MemoryPoolBuilderSetDevice(mem, gpu_pb, dev);
    rt.MemoryPoolBuilderSetFlags(mem, gpu_pb, 0x01 /* CPU_NO_ACCESS */ | 0x08 /* GPU_CACHED */);
    rt.MemoryPoolBuilderSetStorage(mem, gpu_pb, kRamBase + 0x200000, 0x100000);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, gpu_pool, gpu_pb), 1);

    rt.TextureBuilderSetDefaults(mem, tb);
    rt.TextureBuilderSetDevice(mem, tb, dev);
    rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, tb, 16, 16);
    rt.TextureBuilderSetFormat(mem, tb, 1 /* R8 */);
    rt.TextureBuilderSetStorage(mem, tb, gpu_pool, 0);
    EXPECT_EQ(rt.TextureInitialize(mem, bntx_tex, tb), 1);

    rt.TextureViewSetDefaults(mem, bntx_view);
    rt.TextureViewSetSwizzle(mem, bntx_view, 1, 1, 1, 2);  // (1, 1, 1, R) white glyph mask
    rt.TexturePoolRegisterTexture(mem, tpool, 6, bntx_tex, bntx_view);

    mem.Write<i32>(region + 0, 0);
    mem.Write<i32>(region + 4, 0);
    mem.Write<i32>(region + 8, 0);
    mem.Write<i32>(region + 12, 16);
    mem.Write<i32>(region + 16, 16);
    mem.Write<i32>(region + 20, 1);
    rt.CommandBufferAddCommandMemory(mem, cb_dst, pool, 0x8000, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb_dst, ctrl_dst, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_dst);
    rt.CommandBufferCopyBufferToTexture(mem, cb_dst, rt.MemoryPoolGetBufferAddress(mem, pool) + 0x30000, bntx_tex, 0, region, 0);
    const u64 cpy_handle = rt.CommandBufferEndRecording(mem, cb_dst);
    mem.Write<u64>(handle_arr, cpy_handle);
    rt.QueueSubmitCommands(mem, q, 1, handle_arr);
    const auto bntx_stream = rt.DrainCommands();
    bool saw_swizzled_bntx = false;
    const u32 bntx_id = mem.Read<u32>(bntx_tex + nvn_off::kTexHostId);
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= bntx_stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, bntx_stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::CreateTexture) {
            GpuCmdCreateTexture ct{};
            std::memcpy(&ct, bntx_stream.data() + off, sizeof(ct));
            if (ct.tex_id == bntx_id) {
                const bool has_sw = (ct.flags & (1u << 31)) != 0;
                const u32 sw0 = (ct.flags >> 16) & 7u;
                const u32 sw3 = (ct.flags >> 25) & 7u;
                if (has_sw && sw0 == 1u && sw3 == 2u) {
                    saw_swizzled_bntx = true;
                }
            }
        }
        off += hdr.byte_size;
    }
    EXPECT_TRUE(saw_swizzled_bntx);

    // TextureFinalize after TexturePoolRegisterTexture must keep the texture alive while still
    // referenced by live TexturePool slots (qlaunch / overlay / agl pattern), then free it once
    // the slot is overwritten or TexturePoolFinalize runs.
    const VAddr pooled_tex = kRamBase + 0x6800;
    rt.TextureBuilderSetDefaults(mem, tb);
    rt.TextureBuilderSetDevice(mem, tb, dev);
    rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, tb, 64, 64);
    rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
    rt.TextureBuilderSetStorage(mem, tb, pool, 0x40000);
    EXPECT_EQ(rt.TextureInitialize(mem, pooled_tex, tb), 1);
    const u32 pooled_id = mem.Read<u32>(pooled_tex + nvn_off::kTexHostId);
    rt.TexturePoolRegisterTexture(mem, tpool, 7, pooled_tex, 0);
    rt.TextureFinalize(mem, pooled_tex);
    // Must STILL be alive because tpool[7] references it!
    EXPECT_EQ(rt.FindTextureIdAtGuestVa(pool_storage + 0x40000), pooled_id);
    // Overwriting tpool[7] with 0 drops the last slot ref and frees the finalized texture.
    rt.TexturePoolRegisterTexture(mem, tpool, 7, 0, 0);
    EXPECT_EQ(rt.FindTextureIdAtGuestVa(pool_storage + 0x40000), 0u);

    // Re-adding a whole command-memory arena [0x9000, 0x9200) and re-recording only the first
    // sub-list must NOT evict adjacent persistent display lists in the same pool.
    rt.CommandBufferAddCommandMemory(mem, cb_src, pool, 0x9000, 0x200);
    rt.CommandBufferAddControlMemory(mem, cb_src, ctrl_src, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_src);
    rt.CommandBufferBarrier(mem, cb_src, 1);
    const u64 sub_h0 = rt.CommandBufferEndRecording(mem, cb_src);
    rt.CommandBufferBeginRecording(mem, cb_src);
    rt.CommandBufferSetScissor(mem, cb_src, 11, 22, 333, 444);
    const u64 sub_h1 = rt.CommandBufferEndRecording(mem, cb_src);
    EXPECT_TRUE(sub_h0 != 0 && sub_h1 != 0);

    // Re-pass entire [0x9000, 0x9200) arena and re-record ONLY sub_h0 at offset 0x9000
    rt.CommandBufferAddCommandMemory(mem, cb_src, pool, 0x9000, 0x200);
    rt.CommandBufferAddControlMemory(mem, cb_src, ctrl_src, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_src);
    rt.CommandBufferBarrier(mem, cb_src, 2);
    const u64 sub_h0_new = rt.CommandBufferEndRecording(mem, cb_src);
    EXPECT_TRUE(sub_h0_new != 0);

    // sub_h1 must still execute cleanly!
    rt.DrainCommands();
    mem.Write<u64>(handle_arr, sub_h1);
    rt.QueueSubmitCommands(mem, q, 1, handle_arr);
    // Flush scissor via ClearColor on cb_dst or verify sub_h1 was executed
    rt.CommandBufferAddCommandMemory(mem, cb_dst, pool, 0xA000, 0x200);
    rt.CommandBufferAddControlMemory(mem, cb_dst, ctrl_dst, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb_dst);
    rt.CommandBufferClearColor(mem, cb_dst, 0, clear_rgba, 0xF);
    const u64 clr_h = rt.CommandBufferEndRecording(mem, cb_dst);
    mem.Write<u64>(handle_arr, clr_h);
    rt.QueueSubmitCommands(mem, q, 1, handle_arr);
    const auto sub_stream = rt.DrainCommands();
    bool saw_sub_h1_scissor = false;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= sub_stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, sub_stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::SetScissor) {
            GpuCmdSetScissor sc{};
            std::memcpy(&sc, sub_stream.data() + off, sizeof(sc));
            if (sc.x == 11 && sc.y == 22 && sc.w == 333 && sc.h == 444) saw_sub_h1_scissor = true;
        }
        off += hdr.byte_size;
    }
    EXPECT_TRUE(saw_sub_h1_scissor);
}

void TestGlesClientStreamsAndFlipY() {
    std::cout << "[TEST] GLES multi-stream client vertex arrays and LowerLeft flipY parity...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(2ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    GlesRuntime gl_rt;

    const u64 dpy = gl_rt.EglGetDisplay(0);
    gl_rt.EglInitialize(mem, dpy, 0, 0);
    const u64 surf = gl_rt.EglCreateWindowSurface(mem, dpy, 1, 0, 0);
    const u64 ctx = gl_rt.EglCreateContext(mem, dpy, 1, 0, 0);
    gl_rt.EglMakeCurrent(dpy, surf, surf, ctx);

    const u32 vs = gl_rt.GlCreateShader(gl::kGlVertexShader);
    const u32 fs = gl_rt.GlCreateShader(gl::kGlFragmentShader);
    const char* vs_src =
        "#version 300 es\n"
        "layout(location=0) in vec4 position;\n"
        "layout(location=1) in vec2 coord;\n"
        "out vec2 v_uv;\n"
        "void main() { gl_Position = position; v_uv = coord; }\n";
    const char* fs_src =
        "#version 300 es\n"
        "precision mediump float;\n"
        "in vec2 v_uv;\n"
        "out vec4 o_color;\n"
        "void main() { o_color = vec4(v_uv, 0.0, 1.0); }\n";
    const VAddr vs_va = kRamBase + 0x1000;
    const VAddr fs_va = kRamBase + 0x2000;
    const VAddr ptr_arr = kRamBase + 0x3000;
    mem.WriteBytes(vs_va, vs_src, std::strlen(vs_src) + 1);
    mem.WriteBytes(fs_va, fs_src, std::strlen(fs_src) + 1);
    mem.Write<u64>(ptr_arr, vs_va);
    gl_rt.GlShaderSource(mem, vs, 1, ptr_arr, 0);
    gl_rt.GlCompileShader(vs);
    mem.Write<u64>(ptr_arr, fs_va);
    gl_rt.GlShaderSource(mem, fs, 1, ptr_arr, 0);
    gl_rt.GlCompileShader(fs);
    const u32 prog = gl_rt.GlCreateProgram();
    gl_rt.GlAttachShader(prog, vs);
    gl_rt.GlAttachShader(prog, fs);
    gl_rt.GlLinkProgram(prog);
    gl_rt.GlUseProgram(prog);

    // Two distinct client-side arrays (buffer=0): positions at 0x10000 and UVs at 0x20000
    const VAddr pos_va = kRamBase + 0x10000;
    const VAddr uv_va = kRamBase + 0x20000;
    const f32 positions[12] = {-1,-1,0,1,  1,-1,0,1,  -1,1,0,1};
    const f32 uvs[6] = {0,0, 1,0, 0,1};
    mem.WriteBytes(pos_va, positions, sizeof(positions));
    mem.WriteBytes(uv_va, uvs, sizeof(uvs));

    gl_rt.GlEnableVertexAttribArray(0);
    gl_rt.GlEnableVertexAttribArray(1);
    gl_rt.GlVertexAttribPointer(0, 4, gl::kGlFloat, 0, 16, pos_va);
    gl_rt.GlVertexAttribPointer(1, 2, gl::kGlFloat, 0, 8, uv_va);
    gl_rt.GlDrawArrays(mem, gl::kGlTriangles, 0, 3);
    gl_rt.EglSwapBuffers(dpy, surf);

    const auto stream = gl_rt.DrainCommands();
    u64 vb0_off = ~0ULL;
    u64 vb1_off = ~0ULL;
    bool vs_flips_y = false;
    bool present_flips_y = false;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        const auto op = static_cast<GpuCmdOp>(hdr.op);
        if (op == GpuCmdOp::CreateShaderModule) {
            GpuCmdCreateShaderModuleHeader sm{};
            std::memcpy(&sm, stream.data() + off, sizeof(sm));
            if (sm.stage == 0u && off + sizeof(sm) + sm.wgsl_byte_len <= stream.size()) {
                std::string_view code(reinterpret_cast<const char*>(stream.data() + off + sizeof(sm)), sm.wgsl_byte_len);
                if (code.find("_out.gl_Position.y = -_out.gl_Position.y;") != std::string_view::npos) {
                    vs_flips_y = true;
                }
            }
        } else if (op == GpuCmdOp::BindVertexBuffer) {
            GpuCmdBindBuffer bb{};
            std::memcpy(&bb, stream.data() + off, sizeof(bb));
            if (bb.slot == 0) vb0_off = bb.offset;
            if (bb.slot == 1) vb1_off = bb.offset;
        } else if (op == GpuCmdOp::Present) {
            if ((hdr.flags & kGpuPresentFlagFlipY) != 0) {
                present_flips_y = true;
            }
        }
        off += hdr.byte_size;
    }
    EXPECT_TRUE(vs_flips_y);
    EXPECT_TRUE(present_flips_y);
    EXPECT_TRUE(vb0_off != ~0ULL && vb1_off != ~0ULL && vb0_off != vb1_off);
}

void TestNvnDrawSuppressionStates() {
    std::cout << "[TEST] NVN cull FRONT_AND_BACK, SetRasterizerDiscard, and SetRenderEnable...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev = kRamBase + 0x1000;
    const VAddr dev_b = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, kRamBase + 0x100000, 0x100000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr qb = kRamBase + 0x3000;
    const VAddr q = kRamBase + 0x3100;
    const VAddr cb = kRamBase + 0x3200;
    const VAddr poly = kRamBase + 0x3300;
    const VAddr handle_arr = kRamBase + 0x3400;
    const VAddr ctrl = kRamBase + 0x4000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);

    rt.CommandBufferBeginRecording(mem, cb);
    // 1. cull=FRONT_AND_BACK (3) must suppress draw
    rt.PolygonStateSetDefaults(mem, poly);
    rt.PolygonStateSetCullFace(mem, poly, 3);
    rt.CommandBufferBindPolygonState(mem, cb, poly);
    rt.CommandBufferDrawArrays(mem, cb, 4 /* TRIANGLES */, 0, 3, 0, 1);
    // 2. cull=BACK (2) + RasterizerDiscard=1 must suppress draw
    rt.PolygonStateSetCullFace(mem, poly, 2);
    rt.CommandBufferBindPolygonState(mem, cb, poly);
    rt.CommandBufferSetRasterizerDiscard(mem, cb, 1);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    // 3. RasterizerDiscard=0 + RenderEnable=0 must suppress draw
    rt.CommandBufferSetRasterizerDiscard(mem, cb, 0);
    rt.CommandBufferSetRenderEnable(mem, cb, 0);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    // 4. RenderEnable=1 must emit exactly 1 DrawArrays
    rt.CommandBufferSetRenderEnable(mem, cb, 1);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    const u64 h = rt.CommandBufferEndRecording(mem, cb);

    mem.Write<u64>(handle_arr, h);
    rt.QueueSubmitCommands(mem, q, 1, handle_arr);
    const auto stream = rt.DrainCommands();
    u32 draw_count = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::DrawArrays) ++draw_count;
        off += hdr.byte_size;
    }
    EXPECT_EQ(draw_count, 1u);
}

void TestNvnClearTextureBlendColorAndSwizzleAliases() {
    std::cout << "[TEST] NVN ClearTexture, SetBlendColor, and same-memory swizzled texture aliases...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, kRamBase + 0x100000, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr tb = kRamBase + 0x3000;
    const VAddr tex_rgba = kRamBase + 0x3100;
    const VAddr tex_gbar = kRamBase + 0x3200;
    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr rt_arr = kRamBase + 0x4300;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr color = kRamBase + 0x4500;
    const VAddr tpool = kRamBase + 0x4600;
    const VAddr spool = kRamBase + 0x4700;
    const VAddr ctrl = kRamBase + 0x5000;

    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    // Two NVN textures over the same memory and layout; only the view swizzle differs.
    auto init_tex = [&](VAddr obj, i32 r, i32 g, i32 b, i32 a) {
        rt.TextureBuilderSetDefaults(mem, tb);
        rt.TextureBuilderSetDevice(mem, tb, dev);
        rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
        rt.TextureBuilderSetSize2D(mem, tb, 64, 32);
        rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
        rt.TextureBuilderSetSwizzle(mem, tb, r, g, b, a);
        rt.TextureBuilderSetStorage(mem, tb, pool, 0x40000);
        EXPECT_EQ(rt.TextureInitialize(mem, obj, tb), 1);
    };
    init_tex(tex_rgba, 2, 3, 4, 5);
    init_tex(tex_gbar, 3, 4, 5, 2);
    const u32 id_rgba = mem.Read<u32>(tex_rgba + nvn_off::kTexHostId);
    const u32 id_gbar = mem.Read<u32>(tex_gbar + nvn_off::kTexHostId);
    EXPECT_TRUE(id_rgba != 0u && id_gbar != 0u && id_rgba != id_gbar);

    EXPECT_EQ(rt.TexturePoolInitialize(mem, tpool, pool, 0x10000, 16), 1);
    EXPECT_EQ(rt.SamplerPoolInitialize(mem, spool, pool, 0x12000, 16), 1);
    rt.TexturePoolRegisterTexture(mem, tpool, 1, tex_gbar, 0);
    const u64 gbar_handle = rt.DeviceGetTextureHandle(1, 0);

    mem.Write<f32>(color + 0, 0.25f);
    mem.Write<f32>(color + 4, 0.5f);
    mem.Write<f32>(color + 8, 0.75f);
    mem.Write<f32>(color + 12, 1.0f);

    rt.DrainCommands();
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferSetBlendColor(mem, cb, color);
    rt.CommandBufferClearTexture(mem, cb, tex_gbar, 0, 0, color, 0xF);
    mem.Write<u64>(rt_arr, tex_gbar);
    rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_arr, 0, 0, 0);
    rt.CommandBufferSetTexturePool(mem, cb, tpool);
    rt.CommandBufferSetSamplerPool(mem, cb, spool);
    rt.CommandBufferBindTexture(mem, cb, kNvnStageFragment, 0, gbar_handle);
    const u64 h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, h);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);
    rt.DeviceFinalizeCommandHandle(h);

    const auto stream = rt.DrainCommands();
    bool saw_blend = false;
    u32 clears = 0;
    u32 rt_sets_to_gbar = 0;
    u32 rt_sets_to_rgba = 0;
    u32 swizzle_copies = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        const auto op = static_cast<GpuCmdOp>(hdr.op);
        if (op == GpuCmdOp::SetBlendConstant) {
            GpuCmdSetBlendConstant p{};
            std::memcpy(&p, stream.data() + off, sizeof(p));
            saw_blend = p.r == 0.25f && p.g == 0.5f && p.b == 0.75f && p.a == 1.0f;
        } else if (op == GpuCmdOp::ClearColor) {
            ++clears;
        } else if (op == GpuCmdOp::SetRenderTargets) {
            GpuCmdSetRenderTargets p{};
            std::memcpy(&p, stream.data() + off, sizeof(p));
            if (p.color_count > 0 && p.color_tex_ids[0] == id_gbar) ++rt_sets_to_gbar;
            if (p.color_count > 0 && p.color_tex_ids[0] == id_rgba) ++rt_sets_to_rgba;
        } else if (op == GpuCmdOp::CopyTextureToTexture) {
            GpuCmdCopyTextureToTexture p{};
            std::memcpy(&p, stream.data() + off, sizeof(p));
            if ((hdr.flags & kGpuCopyFlagApplyDstSwizzle) != 0 && p.src_tex == id_rgba && p.dst_tex == id_gbar) {
                ++swizzle_copies;
            }
        }
        off += hdr.byte_size;
    }
    EXPECT_TRUE(saw_blend);
    EXPECT_EQ(clears, 1u);
    // Rendering and clearing through the swizzled alias land in the identity-swizzled host texture...
    EXPECT_EQ(rt_sets_to_gbar, 0u);
    EXPECT_EQ(rt_sets_to_rgba, 2u);
    // ...and sampling the swizzled alias pulls the rendered data through a swizzling copy.
    EXPECT_EQ(swizzle_copies, 1u);

    // Copying out of the alias needs the rendered data just the same, even if nothing sampled it.
    const VAddr region = kRamBase + 0x4900;
    const i32 region_words[6] = {0, 0, 0, 64, 32, 1};
    for (u32 i = 0; i < 6; ++i) mem.Write<i32>(region + i * 4, region_words[i]);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferClearTexture(mem, cb, tex_rgba, 0, 0, color, 0xF);
    rt.CommandBufferCopyTextureToBuffer(mem, cb, tex_gbar, 0, region, kRamBase + 0x180000, 0);
    const u64 copy_h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, copy_h);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);
    const auto copy_stream = rt.DrainCommands();
    u32 synced = 0;
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= copy_stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, copy_stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::CopyTextureToTexture) {
            GpuCmdCopyTextureToTexture p{};
            std::memcpy(&p, copy_stream.data() + off, sizeof(p));
            if (p.src_tex == id_rgba && p.dst_tex == id_gbar) ++synced;
        }
        off += hdr.byte_size;
    }
    EXPECT_EQ(synced, 1u);
    PendingGpuReadback job{};
    EXPECT_TRUE(rt.PopPendingReadback(job));
    EXPECT_EQ(job.tex_id, id_gbar);
}

void TestNvnMipChainUploadAndPolygonOffset() {
    std::cout << "[TEST] NVN mip chain upload and polygon offset...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    const VAddr storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr tb = kRamBase + 0x3000;
    const VAddr tex = kRamBase + 0x3100;
    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr tpool = kRamBase + 0x4600;
    const VAddr spool = kRamBase + 0x4700;
    const VAddr poly = kRamBase + 0x4800;
    const VAddr ctrl = kRamBase + 0x5000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    constexpr u32 kLevels = 7;
    constexpr u64 kTexOffset = 0x40000;
    rt.TextureBuilderSetDefaults(mem, tb);
    rt.TextureBuilderSetDevice(mem, tb, dev);
    rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, tb, 64, 64);
    rt.TextureBuilderSetLevels(mem, tb, kLevels);
    rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
    rt.TextureBuilderSetStorage(mem, tb, pool, kTexOffset);
    EXPECT_EQ(rt.TextureInitialize(mem, tex, tb), 1);
    EXPECT_EQ(rt.TexturePoolInitialize(mem, tpool, pool, 0x10000, 16), 1);
    EXPECT_EQ(rt.SamplerPoolInitialize(mem, spool, pool, 0x12000, 16), 1);
    rt.TexturePoolRegisterTexture(mem, tpool, 1, tex, 0);
    for (u32 i = 0; i < 0x8000; i += 4) mem.Write<u32>(storage + kTexOffset + i, 0xFF00FF00u + i);

    rt.DrainCommands();
    rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
    rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
    rt.CommandBufferBeginRecording(mem, cb);
    rt.CommandBufferSetTexturePool(mem, cb, tpool);
    rt.CommandBufferSetSamplerPool(mem, cb, spool);
    rt.CommandBufferBindTexture(mem, cb, kNvnStageFragment, 0, rt.DeviceGetTextureHandle(1, 0));
    rt.PolygonStateSetDefaults(mem, poly);
    rt.CommandBufferSetPolygonOffsetClamp(mem, cb, 1.5f, 64.0f, 0.25f);
    rt.CommandBufferBindPolygonState(mem, cb, poly);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    rt.PolygonStateSetPolygonOffsetEnables(mem, poly, static_cast<i32>(nvn_off::kPolyOffsetFillBit));
    rt.CommandBufferBindPolygonState(mem, cb, poly);
    rt.CommandBufferSetDepthClamp(mem, cb, 1);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    rt.CommandBufferDrawArrays(mem, cb, 7 /* quads */, 8, 8, 0, 1);
    rt.CommandBufferDrawArrays(mem, cb, 6 /* triangle fan */, 0, 5, 0, 1);
    const VAddr ds = kRamBase + 0x7000;
    rt.DepthStencilStateSetDefaults(mem, ds);
    rt.DepthStencilStateSetStencilTestEnable(mem, ds, 1);
    rt.DepthStencilStateSetStencilFunc(mem, ds, 1, 3 /* equal */);
    rt.DepthStencilStateSetStencilOp(mem, ds, 2, 1 /* keep */, 4 /* incr */, 3 /* replace */);
    rt.CommandBufferSetStencilRef(mem, cb, 3, 5);
    rt.CommandBufferSetStencilValueMask(mem, cb, 3, 0x0F);
    rt.CommandBufferSetStencilMask(mem, cb, 1, 0xF0);
    rt.CommandBufferBindDepthStencilState(mem, cb, ds);
    rt.CommandBufferDrawArrays(mem, cb, 4, 0, 3, 0, 1);
    const u64 h = rt.CommandBufferEndRecording(mem, cb);
    mem.Write<u64>(sub_arr, h);
    rt.QueueSubmitCommands(mem, q, 1, sub_arr);

    std::vector<GpuCmdUploadTexture> uploads;
    std::vector<GpuCmdDrawElements> expanded;
    std::vector<GpuCmdSetPipelineState> pipelines;
    const auto stream = rt.DrainCommands();
    for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
        GpuCmdHeader hdr{};
        std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
        if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
        if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::UploadTexture) {
            std::memcpy(&uploads.emplace_back(), stream.data() + off, sizeof(GpuCmdUploadTexture));
        } else if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::SetPipelineState) {
            std::memcpy(&pipelines.emplace_back(), stream.data() + off, sizeof(GpuCmdSetPipelineState));
        } else if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::DrawElements) {
            std::memcpy(&expanded.emplace_back(), stream.data() + off, sizeof(GpuCmdDrawElements));
        }
        off += hdr.byte_size;
    }

    // Quads and triangle fans become indexed triangle lists.
    EXPECT_EQ(expanded.size(), size_t{2});
    if (expanded.size() == 2) {
        for (const auto& draw : expanded) {
            EXPECT_EQ(draw.topology, static_cast<u32>(GpuTopology::TriangleList));
        }
        EXPECT_EQ(expanded[0].count, 12u);
        EXPECT_EQ(expanded[0].base_vertex, 8u);
        EXPECT_EQ(expanded[1].count, 9u);
    }

    EXPECT_EQ(uploads.size(), static_cast<size_t>(kLevels));
    if (uploads.size() == kLevels) {
        for (u32 i = 0; i < kLevels; ++i) EXPECT_EQ(uploads[i].mip_level, kLevels - 1 - i);
        const auto& base = uploads.back();
        EXPECT_TRUE(base.byte_size >= 64u * 64u * 4u);
        // Levels are packed back to back, largest first.
        for (u32 i = 1; i < kLevels; ++i) {
            EXPECT_EQ(uploads[i].guest_ram_offset + uploads[i].byte_size, uploads[i - 1].guest_ram_offset);
        }
    }

    EXPECT_EQ(pipelines.size(), size_t{3});
    if (pipelines.size() == 3) {
        EXPECT_EQ(pipelines[1].stencil, 0u);
        EXPECT_EQ(pipelines[2].stencil, 1u | (2u << 1) | (7u << 4) | (3u << 19) | (2u << 22));
        EXPECT_EQ(pipelines[2].stencil_masks, 0xF00Fu);
        EXPECT_EQ(pipelines[2].stencil_ref, 5u);
        // The offset only applies once the polygon state enables it for filled polygons.
        EXPECT_TRUE(pipelines[0].depth_bias == 0.0f && pipelines[0].depth_bias_slope == 0.0f);
        EXPECT_TRUE((pipelines[0].hdr.flags & kGpuPipelineFlagDepthClamp) == 0);
        EXPECT_TRUE((pipelines[1].hdr.flags & kGpuPipelineFlagDepthClamp) != 0);
        EXPECT_TRUE(pipelines[1].depth_bias == 64.0f && pipelines[1].depth_bias_slope == 1.5f &&
                    pipelines[1].depth_bias_clamp == 0.25f);
    }
}

// Programs too big to translate are cut down to the paths their uniforms pick when something is drawn.
void TestNvnLargeShaderVariants() {
    std::cout << "[TEST] NVN large fragment programs...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(8ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    const VAddr storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);
    const u64 pool_gpu = rt.MemoryPoolGetBufferAddress(mem, pool);

    constexpr u64 kUniforms = 0x8000;
    constexpr u64 kProgram = 0x10000;
    constexpr size_t kFiller = 13002;
    std::vector<u64> insns{
        0x4C98078C00070000ULL,  // MOV R0, c[0x3][0x0]
        0x366503800037000FULL,  // ISETP.EQ.AND P1, PT, R0, 0x3, PT
        0,                      // @!P1 BRA to the end
        EncMOV32I(0, 0x3F800000u),
        EncEXIT(),
    };
    insns.insert(insns.end(), kFiller, 0x50B0000000070F00ULL);
    const size_t target = insns.size();
    const auto address = [](size_t index) { return static_cast<u64>(index / 3 * 32 + index % 3 * 8 + 8); };
    insns[2] = 0xE24000000009000FULL | ((address(target) - address(2) - 8) << 20);
    insns.push_back(EncMOV32I(0, 0));
    insns.push_back(EncEXIT());
    insns.push_back(0xE2400FFFFF87000FULL);  // BRA to itself, which ends every program
    std::vector<u8> sph(kMaxwellSphSize, 0);
    sph[0x00] = 0x62; sph[0x01] = 0x14; sph[0x48] = 0x0F;
    const auto code = PackMaxwellCode(insns, &sph);
    EXPECT_TRUE(code.size() > 96 * 1024);
    mem.WriteBytes(storage + kProgram, code.data(), code.size());

    const VAddr prog = kRamBase + 0x5200;
    const VAddr ctrl_data = kRamBase + 0x6000;
    const VAddr sdata = kRamBase + 0x7000;
    mem.WriteZeroes(ctrl_data, 0x900);
    mem.Write<u32>(ctrl_data, nvn_off::kControlMagic);
    mem.Write<i32>(ctrl_data + nvn_off::kControlStage, kNvnStageFragment);
    mem.Write<u32>(ctrl_data + nvn_off::kControlProgOffset, static_cast<u32>(kProgram));
    mem.Write<u64>(sdata, pool_gpu);
    mem.Write<u64>(sdata + 8, ctrl_data);
    EXPECT_EQ(rt.ProgramInitialize(mem, prog, dev), 1);
    EXPECT_EQ(rt.ProgramSetShaders(mem, prog, 1, sdata, 16), 1);

    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr sub_arr = kRamBase + 0x4400;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    // Returns the fragment shader of the draw and how many shaders it had to create
    const auto draw = [&](u32 value) {
        mem.Write<u32>(storage + kUniforms, value);
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, kRamBase + 0x9000, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferBindProgram(mem, cb, prog, 0x1F);
        rt.CommandBufferBindUniformBuffer(mem, cb, kNvnStageFragment, 0, pool_gpu + kUniforms, 256);
        rt.CommandBufferDrawArrays(mem, cb, 4 /* triangles */, 0, 3, 0, 1);
        mem.Write<u64>(sub_arr, rt.CommandBufferEndRecording(mem, cb));
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        std::pair<u32, u32> result{};
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::SetPipelineState) {
                GpuCmdSetPipelineState p{};
                std::memcpy(&p, stream.data() + off, sizeof(p));
                result.first = p.fs_id;
            }
            result.second += static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::CreateShaderModule ? 1 : 0;
            off += hdr.byte_size;
        }
        return result;
    };
    const auto first = draw(3), second = draw(4), again = draw(3), same_path = draw(5);
    EXPECT_TRUE(first.first != 0 && second.first != 0 && first.first != second.first);
    EXPECT_TRUE(first.second == 1 && second.second == 1);
    EXPECT_TRUE(again.first == first.first && again.second == 0);
    EXPECT_TRUE(same_path.first == second.first && same_path.second == 0);
}

// A 4 sample target and an ordinary texture of twice the size can be two views of the same memory.
void TestNvnSampleAliasesAndCounters() {
    std::cout << "[TEST] NVN multisample aliases, downsample and sample counters...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    const VAddr storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr tb = kRamBase + 0x3000;
    const VAddr tex_ms = kRamBase + 0x3100;
    const VAddr tex_wide = kRamBase + 0x3200;
    const VAddr tex_other = kRamBase + 0x3300;
    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr rt_arr = kRamBase + 0x4300;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr tpool = kRamBase + 0x4600;
    const VAddr spool = kRamBase + 0x4700;
    const VAddr ctrl = kRamBase + 0x5000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    const auto init_tex = [&](VAddr obj, i32 w, i32 h, i32 samples, u64 offset) {
        rt.TextureBuilderSetDefaults(mem, tb);
        rt.TextureBuilderSetDevice(mem, tb, dev);
        rt.TextureBuilderSetTarget(mem, tb, samples > 1 ? kNvnTarget2DMultisample : kNvnTarget2D);
        rt.TextureBuilderSetSize2D(mem, tb, w, h);
        rt.TextureBuilderSetSamples(mem, tb, samples);
        rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
        rt.TextureBuilderSetStorage(mem, tb, pool, offset);
        EXPECT_EQ(rt.TextureInitialize(mem, obj, tb), 1);
        return mem.Read<u32>(obj + nvn_off::kTexHostId);
    };
    const u32 id_ms = init_tex(tex_ms, 64, 32, 4, 0x40000);
    const u32 id_wide = init_tex(tex_wide, 128, 64, 0, 0x40000);
    const u32 id_other = init_tex(tex_other, 64, 32, 0, 0x80000);

    EXPECT_EQ(rt.TexturePoolInitialize(mem, tpool, pool, 0x10000, 16), 1);
    EXPECT_EQ(rt.SamplerPoolInitialize(mem, spool, pool, 0x12000, 16), 1);
    rt.TexturePoolRegisterTexture(mem, tpool, 1, tex_wide, 0);
    const u64 wide_handle = rt.DeviceGetTextureHandle(1, 0);

    const auto submit = [&](auto&& record) {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        record();
        mem.Write<u64>(sub_arr, rt.CommandBufferEndRecording(mem, cb));
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        std::vector<GpuCmdCopyTextureToTexture> copies;
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::CopyTextureToTexture) {
                std::memcpy(&copies.emplace_back(), stream.data() + off, sizeof(GpuCmdCopyTextureToTexture));
            }
            off += hdr.byte_size;
        }
        return copies;
    };
    const auto bind_wide = [&] {
        rt.CommandBufferSetTexturePool(mem, cb, tpool);
        rt.CommandBufferSetSamplerPool(mem, cb, spool);
        rt.CommandBufferBindTexture(mem, cb, kNvnStageFragment, 0, wide_handle);
    };

    // What is drawn into the multisample view shows up in the wide one, once per change.
    const auto synced = submit([&] {
        mem.Write<u64>(rt_arr, tex_ms);
        rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_arr, 0, 0, 0);
        bind_wide();
        bind_wide();
    });
    EXPECT_EQ(synced.size(), size_t{1});
    if (synced.size() == 1) {
        EXPECT_TRUE(synced[0].src_tex == id_ms && synced[0].dst_tex == id_wide);
        EXPECT_TRUE(synced[0].width == 64 && synced[0].height == 32);
        EXPECT_TRUE(synced[0].dst_width == 128 && synced[0].dst_height == 64);
    }
    EXPECT_EQ(submit(bind_wide).size(), size_t{0});
    // Draws after that copy count once the target is replaced.
    const auto resynced = submit([&] {
        mem.Write<u64>(rt_arr, tex_other);
        rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_arr, 0, 0, 0);
        bind_wide();
    });
    EXPECT_EQ(resynced.size(), size_t{1});

    const auto resolved = submit([&] { rt.CommandBufferDownsample(mem, cb, tex_ms, tex_other); });
    EXPECT_EQ(resolved.size(), size_t{1});
    if (resolved.size() == 1) {
        EXPECT_TRUE(resolved[0].src_tex == id_ms && resolved[0].dst_tex == id_other);
        EXPECT_TRUE(resolved[0].width == 64 && resolved[0].height == 32 && resolved[0].dst_width == 0);
    }

    // The host counts samples: the stream carries the request, and its answer lands in guest memory.
    constexpr u64 kReport = 0xC0000;
    const u64 report = rt.MemoryPoolGetBufferAddress(mem, pool) + kReport;
    const VAddr sync = kRamBase + 0x7F00;
    EXPECT_EQ(rt.SyncInitialize(mem, sync, dev), 1);
    const auto measure = [&](bool draw) {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferResetCounter(mem, cb, static_cast<i32>(kNvnCounterSamplesPassed));
        if (draw) rt.CommandBufferDrawArrays(mem, cb, 4 /* triangles */, 0, 3, 0, 1);
        rt.CommandBufferReportCounter(mem, cb, static_cast<i32>(kNvnCounterSamplesPassed), report);
        mem.Write<u64>(sub_arr, rt.CommandBufferEndRecording(mem, cb));
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        rt.QueueFenceSync(mem, q, sync, 0, 0);

        GpuCmdReportSamples request{};
        size_t resets = 0;
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::ResetSamples) ++resets;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::ReportSamples) {
                std::memcpy(&request, stream.data() + off, sizeof(request));
            }
            off += hdr.byte_size;
        }
        EXPECT_EQ(resets, size_t{1});
        EXPECT_EQ(request.address, report);
        return request;
    };
    const auto hidden = measure(false);
    EXPECT_EQ(hidden.estimate, 0ull);
    const auto drawn = measure(true);
    EXPECT_TRUE(drawn.estimate > 0);
    EXPECT_EQ(drawn.seq, hidden.seq + 1);

    // Waiting for the fence holds the game until the count is there, and only until then.
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    PendingGpuReadback wait{};
    EXPECT_TRUE(rt.PopPendingReadback(wait) && wait.reports);
    rt.CompleteSampleReport(mem, hidden.address, 0, hidden.seq);
    rt.CompleteSampleReport(mem, drawn.address, 1234, drawn.seq);
    EXPECT_EQ(mem.Read<u64>(storage + kReport), 1234ull);
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    EXPECT_EQ(rt.PendingReadbackCount(), 0u);

    // A count that was just answered may lag behind, unless the game waits for all work.
    measure(true);
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    EXPECT_EQ(rt.PendingReadbackCount(), 0u);
    rt.QueueFinish(mem, q);
    EXPECT_EQ(rt.PendingReadbackCount(), 1u);
}

// Games read what they draw into small linear targets in cached memory without a copy command.
void TestNvnCpuReadTargets() {
    std::cout << "[TEST] NVN render targets read by the CPU...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr storage = kRamBase + 0x100000;
    const auto init_pool = [&](VAddr obj, u64 offset, i32 cpu_access) {
        const VAddr pool_b = kRamBase + 0x2000;
        rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
        rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
        rt.MemoryPoolBuilderSetStorage(mem, pool_b, storage + offset, 0x80000);
        rt.MemoryPoolBuilderSetFlags(mem, pool_b, cpu_access | kNvnPoolGpuCached);
        EXPECT_EQ(rt.MemoryPoolInitialize(mem, obj, pool_b), 1);
        rt.MemoryPoolMap(mem, obj);
    };
    const VAddr cached = kRamBase + 0x2100;
    const VAddr uncached = kRamBase + 0x2300;
    constexpr u64 kUncachedOffset = 0x80000;
    init_pool(cached, 0, kNvnPoolCpuCached);
    init_pool(uncached, kUncachedOffset, kNvnPoolCpuUncached);

    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr rt_arr = kRamBase + 0x4300;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr sync = kRamBase + 0x4500;
    const VAddr ctrl = kRamBase + 0x5000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);
    EXPECT_EQ(rt.SyncInitialize(mem, sync, dev), 1);

    constexpr u64 kTexOffset = 0x40000;
    constexpr u32 kStride = 128;
    const auto init_tex = [&](VAddr obj, VAddr pool, i32 size, i32 stride) {
        const VAddr tb = kRamBase + 0x3000;
        rt.TextureBuilderSetDefaults(mem, tb);
        rt.TextureBuilderSetDevice(mem, tb, dev);
        rt.TextureBuilderSetTarget(mem, tb, kNvnTarget2D);
        rt.TextureBuilderSetSize2D(mem, tb, size, size);
        rt.TextureBuilderSetFormat(mem, tb, 37 /* RGBA8 */);
        rt.TextureBuilderSetFlags(mem, tb, kNvnTexFlagLinearRenderTarget);
        rt.TextureBuilderSetStride(mem, tb, stride);
        rt.TextureBuilderSetStorage(mem, tb, pool, kTexOffset);
        EXPECT_EQ(rt.TextureInitialize(mem, obj, tb), 1);
    };
    const VAddr small = kRamBase + 0x3100;
    const VAddr write_only = kRamBase + 0x3200;
    const VAddr large = kRamBase + 0x3300;
    init_tex(small, cached, 2, kStride);
    init_tex(write_only, uncached, 2, kStride);
    init_tex(large, cached, 200, 1024);

    const auto draw_into = [&](VAddr tex) {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, cached, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        mem.Write<u64>(rt_arr, tex);
        rt.CommandBufferSetRenderTargets(mem, cb, 1, rt_arr, 0, 0, 0);
        rt.CommandBufferDrawArrays(mem, cb, 4 /* triangles */, 0, 3, 0, 1);
        mem.Write<u64>(sub_arr, rt.CommandBufferEndRecording(mem, cb));
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        rt.QueueFenceSync(mem, q, sync, 0, 0);
        std::vector<GpuCmdReadTexture> reads;
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::ReadTexture) {
                std::memcpy(&reads.emplace_back(), stream.data() + off, sizeof(GpuCmdReadTexture));
            }
            off += hdr.byte_size;
        }
        return reads;
    };

    EXPECT_TRUE(draw_into(write_only).empty());
    EXPECT_TRUE(draw_into(large).empty());

    // The first result is waited for: the game may need it only once.
    const auto first = draw_into(small);
    EXPECT_EQ(first.size(), size_t{1});
    if (first.size() != 1) return;
    EXPECT_TRUE(first[0].width == 2 && first[0].height == 2);
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    PendingGpuReadback wait{};
    EXPECT_TRUE(rt.PopPendingReadback(wait) && wait.reports);
    mem.Write<u32>(storage + kTexOffset + 8, 0x55555555u);
    const std::array<u32, 4> pixels{1, 2, 3, 4};
    rt.CompleteTargetRead(mem, first[0].seq, {reinterpret_cast<const u8*>(pixels.data()), sizeof(pixels)});
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset), 1u);
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset + 4), 2u);
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset + 8), 0x55555555u);  // Between the rows
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset + kStride), 3u);
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset + kStride + 4), 4u);
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    EXPECT_EQ(rt.PendingReadbackCount(), 0u);

    // Redrawn right away, it may lag behind. A host without an answer changes nothing.
    const auto second = draw_into(small);
    EXPECT_EQ(second.size(), size_t{1});
    EXPECT_EQ(rt.SyncWait(mem, sync, 0), 0);
    EXPECT_EQ(rt.PendingReadbackCount(), 0u);
    if (second.size() == 1) rt.CompleteTargetRead(mem, second[0].seq, {});
    EXPECT_EQ(mem.Read<u32>(storage + kTexOffset), 1u);
}

// Some engines clear a target only on its first bind: a report in memory says whether that happened.
void TestNvnConditionalClear() {
    std::cout << "[TEST] NVN conditional clears and reports...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    const VAddr storage = kRamBase + 0x100000;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, storage, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);
    const u64 pool_gpu = rt.MemoryPoolGetBufferAddress(mem, pool);

    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr color = kRamBase + 0x4500;
    const VAddr ctrl = kRamBase + 0x5000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);

    constexpr u64 kMarker = 0x40000;
    constexpr u64 kFill = 0x80000;
    constexpr u64 kFillSize = 0x120000;
    const u64 marker = pool_gpu + kMarker;

    const auto submit = [&](auto&& record) {
        rt.DrainCommands();
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        record();
        mem.Write<u64>(sub_arr, rt.CommandBufferEndRecording(mem, cb));
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        size_t clears = 0;
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            if (static_cast<GpuCmdOp>(hdr.op) == GpuCmdOp::ClearColor) ++clears;
            off += hdr.byte_size;
        }
        return clears;
    };
    const auto clear_if = [&](i32 mode) {
        rt.CommandBufferSetRenderEnableConditional(mem, cb, mode, marker);
        rt.CommandBufferClearColor(mem, cb, 0, color, 0xF);
        rt.CommandBufferSetRenderEnable(mem, cb, 1);
    };

    // The first bind clears and resets the marker, the second must keep what was drawn.
    const auto bind = [&] {
        rt.CommandBufferSetRenderEnableConditional(mem, cb, kNvnRenderIfNotEqual, marker);
        rt.CommandBufferReportValue(mem, cb, 0, marker);
        rt.CommandBufferClearColor(mem, cb, 0, color, 0xF);
        rt.CommandBufferSetRenderEnable(mem, cb, 1);
    };
    mem.Write<u64>(storage + kMarker, 1);
    EXPECT_EQ(submit([&] { bind(); bind(); }), size_t{1});
    EXPECT_EQ(mem.Read<u64>(storage + kMarker), 0ull);
    EXPECT_EQ(submit(bind), size_t{0});
    EXPECT_EQ(submit([&] { clear_if(kNvnRenderIfEqual); }), size_t{1});
    EXPECT_EQ(submit([&] { rt.CommandBufferClearColor(mem, cb, 0, color, 0xF); }), size_t{1});

    // Timestamps leave the value at zero. Counters nobody measured never hide anything.
    EXPECT_EQ(submit([&] {
        rt.CommandBufferReportCounter(mem, cb, static_cast<i32>(kNvnCounterTimestamp), marker);
        clear_if(kNvnRenderIfNotEqual);
    }), size_t{0});
    EXPECT_TRUE(mem.Read<u64>(storage + kMarker + 8) != 0);
    EXPECT_EQ(submit([&] {
        rt.CommandBufferReportCounter(mem, cb, 1 /* samples passed */, marker);
        clear_if(kNvnRenderIfNotEqual);
    }), size_t{1});

    // Buffer clears stop at their size.
    mem.Write<u32>(storage + kFill + kFillSize, 0x55u);
    submit([&] { rt.CommandBufferClearBuffer(mem, cb, pool_gpu + kFill, kFillSize, 7); });
    EXPECT_EQ(mem.Read<u32>(storage + kFill), 7u);
    EXPECT_EQ(mem.Read<u32>(storage + kFill + kFillSize - 4), 7u);
    EXPECT_EQ(mem.Read<u32>(storage + kFill + kFillSize), 0x55u);
}

}  // namespace

void TestShaderDump() {
    const std::vector<u8> code{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<u8> constants{9, 10};
    ShaderCompileOptions options{};
    options.stage = GpuShaderStage::Fragment;
    options.flip_y = true;
    options.depth_minus_one_to_one = false;

    ShaderDump dump;
    dump.Add(1, options, code, constants, "");
    EXPECT_TRUE(dump.Take().empty());

    dump.Enable();
    dump.Add(300, options, code, constants, "bad");
    const std::vector<u8> bytes = dump.Take();
    EXPECT_TRUE(bytes.size() == 44 + code.size() + constants.size() + 3);
    EXPECT_TRUE(bytes[0] == 44 && bytes[1] == 1);
    EXPECT_TRUE(bytes[4] == static_cast<u8>(GpuShaderStage::Fragment));
    EXPECT_TRUE(bytes[8] == 1);
    EXPECT_TRUE(bytes[44] == 1 && bytes[52] == 9 && bytes[54] == 'b');
    EXPECT_TRUE(dump.Take().empty());
}

void TestShaderTranslationCache() {
    const auto word = [](std::vector<u8>& out, u64 v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<u8>(v >> (i * 8)));
    };
    constexpr u64 kEnd = 0xE2400FFFFF87000FULL;
    std::vector<u8> code(kMaxwellSphSize, 0);
    word(code, kEnd);  // A scheduling word, not an instruction
    word(code, 1);
    word(code, kEnd);
    const size_t program_size = code.size();
    word(code, 0x1234);
    EXPECT_EQ(FindMaxwellProgramSize(code, GpuShaderStage::Vertex), program_size);
    EXPECT_EQ(FindMaxwellProgramSize(std::span(code).first(program_size - 8), GpuShaderStage::Vertex), 0u);

    // A subroutine behind the end of the main function belongs to the program
    std::vector<u8> with_call;
    word(with_call, 0);
    word(with_call, 0xE260000001000040ULL);  // CAL 0x20
    word(with_call, kEnd);
    word(with_call, 0);
    word(with_call, 0);
    word(with_call, 0xE32000000007000FULL);  // RET
    EXPECT_EQ(FindMaxwellProgramSize(with_call, GpuShaderStage::Compute), 0u);
    word(with_call, kEnd);
    const size_t with_call_size = with_call.size();
    word(with_call, 0x1234);
    EXPECT_EQ(FindMaxwellProgramSize(with_call, GpuShaderStage::Compute), with_call_size);

    const auto key_of = [](std::initializer_list<u8> bytes) {
        ShaderKeyHasher h;
        h.Add(std::span<const u8>(bytes.begin(), bytes.size()));
        return h.Finish();
    };
    EXPECT_TRUE(key_of({1, 2}) == key_of({1, 2}));
    EXPECT_TRUE(!(key_of({1, 2}) == key_of({1, 2, 0})));

    CompiledWgslShader shader{};
    shader.wgsl = "fn a() {}";
    shader.used_cbuf_mask = 5;
    shader.used_ssbo_mask = 2;
    shader.textures.resize(2);
    shader.textures[1].cbuf_offset = 0x28;
    ShaderTranslationCache first;
    first.Add(key_of({1}), shader);
    shader.wgsl = "fn b() {}!";
    first.Add(key_of({2}), shader);
    const std::vector<u8> stored = first.TakePending();
    EXPECT_TRUE(first.TakePending().empty());

    ShaderTranslationCache next;
    next.Load(stored);
    const auto a = next.Take(key_of({1}), GpuShaderStage::Fragment);
    const auto b = next.Take(key_of({2}), GpuShaderStage::Fragment);
    EXPECT_TRUE(a && a->success && a->wgsl == "fn a() {}" && a->used_cbuf_mask == 5 && a->used_ssbo_mask == 2);
    EXPECT_TRUE(a && a->textures.size() == 2 && a->textures[1].cbuf_offset == 0x28 && a->textures[1].is_bindless);
    EXPECT_TRUE(b && b->wgsl == "fn b() {}!" && b->stage == GpuShaderStage::Fragment);
    EXPECT_TRUE(!next.Take(key_of({3}), GpuShaderStage::Fragment));
    EXPECT_TRUE(!next.Take(key_of({1}), GpuShaderStage::Fragment));  // Only once
    next.Load(std::span(stored).first(stored.size() - 1));
    EXPECT_TRUE(next.Take(key_of({1}), GpuShaderStage::Fragment) && !next.Take(key_of({2}), GpuShaderStage::Fragment));

    // Large amounts come in parts that each load on their own
    shader.wgsl.assign(300 << 10, 'x');
    for (u8 i = 0; i < 3; ++i) first.Add(key_of({4, i}), shader);
    ShaderTranslationCache parts;
    size_t count = 0;
    for (std::vector<u8> part; !(part = first.TakePending()).empty(); ++count) parts.Load(part);
    EXPECT_EQ(count, 3u);
    for (u8 i = 0; i < 3; ++i) EXPECT_TRUE(parts.Take(key_of({4, i}), GpuShaderStage::Fragment).has_value());
}

void TestSliceCache() {
    SliceCache cache;
    // Compare with a plain list while slices of all sizes come, go and overlap
    struct Slice { u64 offset, size, hash; };
    std::vector<Slice> expected;
    auto drop_overlaps = [&](u64 offset, u64 size) {
        std::erase_if(expected, [&](const Slice& s) { return s.offset < offset + size && offset < s.offset + s.size; });
    };
    u64 seed = 1;
    auto next = [&](u64 bound) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (seed >> 33) % bound;
    };
    for (u64 step = 0; step < 20000; ++step) {
        const u64 size = 1 + next(1ULL << (1 + next(12)));
        const u64 offset = next(1 << 16);
        drop_overlaps(offset, size);
        if (next(4) == 0) {
            cache.Invalidate(offset, size);
        } else {
            cache.Store(offset, size, {0, step, 0});
            expected.push_back({offset, size, step});
        }
        if (step % 64 != 0) continue;
        bool same = cache.Size() == expected.size();
        for (const Slice& s : expected) {
            const auto* known = cache.Find(s.offset, s.size);
            same = same && known && known->content_hash == s.hash;
        }
        EXPECT_TRUE(same);
    }

    // A full cache drops what has not been used lately and keeps the rest
    SliceCache full;
    for (u64 i = 0; i < SliceCache::kMaxEntries; ++i) full.Store(i * 16, 16, {i % 2 == 0 ? 1000ULL : 1ULL, 0, 0});
    full.Store(1ULL << 30, 16, {1000, 0, 0});
    EXPECT_TRUE(full.Size() == SliceCache::kMaxEntries / 2 + 1);
    EXPECT_TRUE(full.Find(0, 16) && !full.Find(16, 16) && full.Find(1ULL << 30, 16));
}

void TestNvnDeferredSubmits() {
    std::cout << "[TEST] NVN deferred submits and presents...\n";
    constexpr VAddr kRamBase = 0x10000000ULL;
    FlatGuestMemory ram(4ULL * 1024 * 1024, kRamBase);
    GuestMemCallbacks mem = ram.Callbacks();
    NvnRuntime rt;

    const VAddr dev_b = kRamBase + 0x1000;
    const VAddr dev = kRamBase + 0x1200;
    rt.DeviceBuilderSetDefaults(mem, dev_b);
    EXPECT_EQ(rt.DeviceInitialize(mem, dev, dev_b), 1);

    const VAddr pool_b = kRamBase + 0x2000;
    const VAddr pool = kRamBase + 0x2100;
    rt.MemoryPoolBuilderSetDefaults(mem, pool_b);
    rt.MemoryPoolBuilderSetDevice(mem, pool_b, dev);
    rt.MemoryPoolBuilderSetStorage(mem, pool_b, kRamBase + 0x100000, 0x200000);
    rt.MemoryPoolBuilderSetFlags(mem, pool_b, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    EXPECT_EQ(rt.MemoryPoolInitialize(mem, pool, pool_b), 1);

    const VAddr tex_b = kRamBase + 0x3000;
    const VAddr tex = kRamBase + 0x3200;
    rt.TextureBuilderSetDefaults(mem, tex_b);
    rt.TextureBuilderSetDevice(mem, tex_b, dev);
    rt.TextureBuilderSetTarget(mem, tex_b, kNvnTarget2D);
    rt.TextureBuilderSetSize2D(mem, tex_b, 64, 64);
    rt.TextureBuilderSetFormat(mem, tex_b, 53 /* RGBA8 */);
    rt.TextureBuilderSetStorage(mem, tex_b, pool, 0x40000);
    EXPECT_EQ(rt.TextureInitialize(mem, tex, tex_b), 1);

    const VAddr win_b = kRamBase + 0x3400;
    const VAddr win = kRamBase + 0x3600;
    const VAddr tex_arr = kRamBase + 0x3800;
    mem.Write<u64>(tex_arr, tex);
    rt.WindowBuilderSetDefaults(mem, win_b);
    rt.WindowBuilderSetDevice(mem, win_b, dev);
    rt.WindowBuilderSetTextures(mem, win_b, 1, tex_arr);
    EXPECT_EQ(rt.WindowInitialize(mem, win, win_b), 1);

    const VAddr qb = kRamBase + 0x4000;
    const VAddr q = kRamBase + 0x4100;
    const VAddr cb = kRamBase + 0x4200;
    const VAddr sub_arr = kRamBase + 0x4400;
    const VAddr color = kRamBase + 0x4500;
    const VAddr sync = kRamBase + 0x4600;
    const VAddr ctrl = kRamBase + 0x5000;
    rt.QueueBuilderSetDefaults(mem, qb);
    rt.QueueBuilderSetDevice(mem, qb, dev);
    EXPECT_EQ(rt.QueueInitialize(mem, q, qb), 1);
    EXPECT_EQ(rt.CommandBufferInitialize(mem, cb, dev), 1);
    EXPECT_EQ(rt.SyncInitialize(mem, sync, dev), 1);

    const auto drain_ops = [&] {
        std::vector<GpuCmdOp> ops;
        const auto stream = rt.DrainCommands();
        for (size_t off = sizeof(GpuCmdStreamHeader); off + sizeof(GpuCmdHeader) <= stream.size();) {
            GpuCmdHeader hdr{};
            std::memcpy(&hdr, stream.data() + off, sizeof(hdr));
            if (hdr.byte_size < sizeof(GpuCmdHeader)) break;
            ops.push_back(static_cast<GpuCmdOp>(hdr.op));
            off += hdr.byte_size;
        }
        return ops;
    };
    const auto position = [](const std::vector<GpuCmdOp>& ops, GpuCmdOp op) {
        return std::find(ops.begin(), ops.end(), op) - ops.begin();
    };
    const auto submit_clear = [&] {
        rt.CommandBufferAddCommandMemory(mem, cb, pool, 0x0, 0x4000);
        rt.CommandBufferAddControlMemory(mem, cb, ctrl, 0x1000);
        rt.CommandBufferBeginRecording(mem, cb);
        rt.CommandBufferSetRenderTargets(mem, cb, 1, tex_arr, 0, 0, 0);
        rt.CommandBufferClearColor(mem, cb, 0, color, 0xF);
        const u64 handle = rt.CommandBufferEndRecording(mem, cb);
        mem.Write<u64>(sub_arr, handle);
        rt.QueueSubmitCommands(mem, q, 1, sub_arr);
        // The queued submit has to keep its list alive
        rt.DeviceFinalizeCommandHandle(handle);
    };

    // Without deferral a submit is replayed before it returns
    rt.DrainCommands();
    submit_clear();
    EXPECT_TRUE(!rt.HasPendingSubmits());
    auto ops = drain_ops();
    EXPECT_TRUE(position(ops, GpuCmdOp::ClearColor) < std::ssize(ops));

    YieldingMutex mutex;
    std::lock_guard lock(mutex);
    rt.DeferSubmits(mutex);

    // Everything stays queued until the replay, also when the game drops the texture meanwhile
    submit_clear();
    rt.QueueFenceSync(mem, q, sync, 0, 0);
    rt.QueuePresentTexture(mem, q, win, 0);
    rt.TextureFinalize(mem, tex);
    EXPECT_TRUE(rt.HasPendingSubmits());
    EXPECT_EQ(rt.QueuedPresents(), 1u);
    EXPECT_EQ(rt.ReplayedPresents(), 0u);
    EXPECT_EQ(drain_ops().size(), 0u);

    rt.ReplayNextSubmit(mem);
    EXPECT_TRUE(rt.HasPendingSubmits());
    EXPECT_EQ(rt.ReplayedPresents(), 0u);
    rt.ReplayNextSubmit(mem);
    EXPECT_TRUE(!rt.HasPendingSubmits());
    EXPECT_EQ(rt.ReplayedPresents(), 1u);

    ops = drain_ops();
    const auto clear = position(ops, GpuCmdOp::ClearColor);
    const auto fence = position(ops, GpuCmdOp::SignalSync);
    const auto present = position(ops, GpuCmdOp::Present);
    const auto destroy = position(ops, GpuCmdOp::DestroyTexture);
    EXPECT_TRUE(clear < fence);
    EXPECT_TRUE(fence < present);
    EXPECT_TRUE(present < destroy);
    EXPECT_TRUE(destroy < std::ssize(ops));
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-wgsl") == 0) g_dump_wgsl = true;
    }
    TestShaderDump();
    TestShaderTranslationCache();
    TestSliceCache();
    TestBlockLinear();
    TestMaxwellToWgsl();
    TestNvnFullLifecycle();
    TestNvnCopyTextureToBufferReadback();
    TestNvnCpuNoAccessShaderPoolCb1Upload();
    TestBcnTextureRecompression();
    TestBcTranscoding();
    TestNvnCommandListReclamation();
    TestNvnDeferredAndSeparateBindings();
    TestNvnTextureDeduplicationAndPoolFinalize();
    TestNvnCopyCommandsFormatsAndScissorClear();
    TestGlesClientStreamsAndFlipY();
    TestNvnDrawSuppressionStates();
    TestNvnClearTextureBlendColorAndSwizzleAliases();
    TestNvnMipChainUploadAndPolygonOffset();
    TestNvnConditionalClear();
    TestNvnDeferredSubmits();
    TestNvnSampleAliasesAndCounters();
    TestNvnCpuReadTargets();
    TestNvnLargeShaderVariants();

    if (g_failures == 0) {
        std::cout << "ALL GPU TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failures << " TEST FAILURE(S)!\n";
    return 1;
}
