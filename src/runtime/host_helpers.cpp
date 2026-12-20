#include "runtime/host_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>

#include "dynarmic/common/crypto/aes.h"
#include "dynarmic/common/crypto/crc32.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/op.h"
#include "dynarmic/common/fp/process_nan.h"
#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/common/fp/unpacked.h"
#include "runtime/memory.hpp"

namespace wasmnx::runtime {

namespace {

using Dynarmic::FP::FPCR;
using Dynarmic::FP::FPSR;
using Dynarmic::FP::FPInfo;
using Dynarmic::FP::RoundingMode;

inline RoundingMode DecodeRoundingMode(u64 enc, FPCR fpcr) {
    if (enc <= 5) {
        return static_cast<RoundingMode>(enc);
    }
    return fpcr.RMode();
}

template <typename FPT, typename FloatT>
u32 ArmFpCompare(FPT a_bits, FPT b_bits, FPCR fpcr, FPSR& fpsr, bool signal_qnan) {
    auto [t1, s1, v1] = Dynarmic::FP::FPUnpack<FPT>(a_bits, fpcr, fpsr);
    auto [t2, s2, v2] = Dynarmic::FP::FPUnpack<FPT>(b_bits, fpcr, fpsr);
    (void)s1;
    (void)v1;
    (void)s2;
    (void)v2;

    const bool a_nan = (t1 == Dynarmic::FP::FPType::QNaN || t1 == Dynarmic::FP::FPType::SNaN);
    const bool b_nan = (t2 == Dynarmic::FP::FPType::QNaN || t2 == Dynarmic::FP::FPType::SNaN);
    if (a_nan || b_nan) {
        if (signal_qnan || t1 == Dynarmic::FP::FPType::SNaN || t2 == Dynarmic::FP::FPType::SNaN) {
            fpsr.IOC(true);
        }
        return 0x30000000u;  // NZCV = 0011 (Unordered)
    }

    // Flush subnormals to zero if FPCR.FZ is enabled
    FPT fa_bits = (t1 == Dynarmic::FP::FPType::Zero) ? (a_bits & FPInfo<FPT>::sign_mask) : a_bits;
    FPT fb_bits = (t2 == Dynarmic::FP::FPType::Zero) ? (b_bits & FPInfo<FPT>::sign_mask) : b_bits;
    FloatT fa = std::bit_cast<FloatT>(fa_bits);
    FloatT fb = std::bit_cast<FloatT>(fb_bits);

    if (fa == fb) return 0x60000000u;  // Z=1, C=1
    if (fa < fb)  return 0x80000000u;  // N=1
    return 0x20000000u;                // C=1 (GT)
}

template <typename FPT, typename FloatT>
FPT ArmFpMinMax(FPT a_bits, FPT b_bits, FPCR fpcr, FPSR& fpsr, bool is_max, bool numeric) {
    auto [t1, s1, v1] = Dynarmic::FP::FPUnpack<FPT>(a_bits, fpcr, fpsr);
    auto [t2, s2, v2] = Dynarmic::FP::FPUnpack<FPT>(b_bits, fpcr, fpsr);
    (void)s1;
    (void)v1;
    (void)s2;
    (void)v2;

    if (numeric) {
        if (t1 == Dynarmic::FP::FPType::QNaN && t2 != Dynarmic::FP::FPType::QNaN && t2 != Dynarmic::FP::FPType::SNaN) {
            return (t2 == Dynarmic::FP::FPType::Zero) ? (b_bits & FPInfo<FPT>::sign_mask) : b_bits;
        }
        if (t2 == Dynarmic::FP::FPType::QNaN && t1 != Dynarmic::FP::FPType::QNaN && t1 != Dynarmic::FP::FPType::SNaN) {
            return (t1 == Dynarmic::FP::FPType::Zero) ? (a_bits & FPInfo<FPT>::sign_mask) : a_bits;
        }
    }

    if (auto nan = Dynarmic::FP::FPProcessNaNs<FPT>(t1, t2, a_bits, b_bits, fpcr, fpsr)) {
        return *nan;
    }

    FPT fa_bits = (t1 == Dynarmic::FP::FPType::Zero) ? (a_bits & FPInfo<FPT>::sign_mask) : a_bits;
    FPT fb_bits = (t2 == Dynarmic::FP::FPType::Zero) ? (b_bits & FPInfo<FPT>::sign_mask) : b_bits;
    FloatT fa = std::bit_cast<FloatT>(fa_bits);
    FloatT fb = std::bit_cast<FloatT>(fb_bits);

    if (fa == fb) {
        // Distinguish +0.0 vs -0.0
        bool a_neg = (fa_bits & FPInfo<FPT>::sign_mask) != 0;
        if (is_max) {
            return a_neg ? fb_bits : fa_bits;
        }
        return a_neg ? fa_bits : fb_bits;
    }
    if (is_max) {
        return (fa > fb) ? fa_bits : fb_bits;
    }
    return (fa < fb) ? fa_bits : fb_bits;
}

inline u32 Ror32(u32 v, u32 n) {
    return (v >> n) | (v << (32 - n));
}

inline u32 Rol32(u32 v, u32 n) {
    return (v << n) | (v >> (32 - n));
}

inline u32 LoadU32LE(const u8* p) {
    u32 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void StoreU32LE(u8* p, u32 v) {
    std::memcpy(p, &v, sizeof(v));
}

}  // namespace

u64 FpHelper(abi::CpuContext* ctx, u32 op_raw, u64 a, u64 b, u64 c) {
    using Op = abi::FpHelperOp;
    const auto op = static_cast<Op>(op_raw);

    // CRC32 ops don't need FPCR/FPSR
    switch (op) {
        case Op::Crc32B:  return Dynarmic::Common::Crypto::CRC32::ComputeCRC32ISO(static_cast<u32>(a), b, 1);
        case Op::Crc32H:  return Dynarmic::Common::Crypto::CRC32::ComputeCRC32ISO(static_cast<u32>(a), b, 2);
        case Op::Crc32W:  return Dynarmic::Common::Crypto::CRC32::ComputeCRC32ISO(static_cast<u32>(a), b, 4);
        case Op::Crc32X:  return Dynarmic::Common::Crypto::CRC32::ComputeCRC32ISO(static_cast<u32>(a), b, 8);
        case Op::Crc32CB: return Dynarmic::Common::Crypto::CRC32::ComputeCRC32Castagnoli(static_cast<u32>(a), b, 1);
        case Op::Crc32CH: return Dynarmic::Common::Crypto::CRC32::ComputeCRC32Castagnoli(static_cast<u32>(a), b, 2);
        case Op::Crc32CW: return Dynarmic::Common::Crypto::CRC32::ComputeCRC32Castagnoli(static_cast<u32>(a), b, 4);
        case Op::Crc32CX: return Dynarmic::Common::Crypto::CRC32::ComputeCRC32Castagnoli(static_cast<u32>(a), b, 8);
        default:
            break;
    }

    FPCR fpcr{ctx ? ctx->fpcr : 0u};
    FPSR fpsr{ctx ? ctx->fpsr : 0u};
    u64 result = 0;

    switch (op) {
        case Op::F32RecipEstimate:
            result = Dynarmic::FP::FPRecipEstimate<u32>(static_cast<u32>(a), fpcr, fpsr);
            break;
        case Op::F64RecipEstimate:
            result = Dynarmic::FP::FPRecipEstimate<u64>(a, fpcr, fpsr);
            break;
        case Op::F32RecipStepFused:
            result = Dynarmic::FP::FPRecipStepFused<u32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr);
            break;
        case Op::F64RecipStepFused:
            result = Dynarmic::FP::FPRecipStepFused<u64>(a, b, fpcr, fpsr);
            break;
        case Op::F32RSqrtEstimate:
            result = Dynarmic::FP::FPRSqrtEstimate<u32>(static_cast<u32>(a), fpcr, fpsr);
            break;
        case Op::F64RSqrtEstimate:
            result = Dynarmic::FP::FPRSqrtEstimate<u64>(a, fpcr, fpsr);
            break;
        case Op::F32RSqrtStepFused:
            result = Dynarmic::FP::FPRSqrtStepFused<u32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr);
            break;
        case Op::F64RSqrtStepFused:
            result = Dynarmic::FP::FPRSqrtStepFused<u64>(a, b, fpcr, fpsr);
            break;
        case Op::F32RecipExponent:
            result = Dynarmic::FP::FPRecipExponent<u32>(static_cast<u32>(a), fpcr, fpsr);
            break;
        case Op::F64RecipExponent:
            result = Dynarmic::FP::FPRecipExponent<u64>(a, fpcr, fpsr);
            break;
        case Op::F16ToF32:
            result = Dynarmic::FP::FPConvert<u32, u16>(static_cast<u16>(a), fpcr, DecodeRoundingMode(b, fpcr), fpsr);
            break;
        case Op::F32ToF16:
            result = Dynarmic::FP::FPConvert<u16, u32>(static_cast<u32>(a), fpcr, DecodeRoundingMode(b, fpcr), fpsr);
            break;
        case Op::F16ToF64:
            result = Dynarmic::FP::FPConvert<u64, u16>(static_cast<u16>(a), fpcr, DecodeRoundingMode(b, fpcr), fpsr);
            break;
        case Op::F64ToF16:
            result = Dynarmic::FP::FPConvert<u16, u64>(a, fpcr, DecodeRoundingMode(b, fpcr), fpsr);
            break;
        case Op::F32MulAdd:
            result = Dynarmic::FP::FPMulAdd<u32>(static_cast<u32>(a), static_cast<u32>(b), static_cast<u32>(c), fpcr, fpsr);
            break;
        case Op::F64MulAdd:
            result = Dynarmic::FP::FPMulAdd<u64>(a, b, c, fpcr, fpsr);
            break;
        case Op::F32RoundInt:
            result = Dynarmic::FP::FPRoundInt<u32>(static_cast<u32>(a), fpcr, DecodeRoundingMode(b, fpcr), c != 0, fpsr);
            break;
        case Op::F64RoundInt:
            result = Dynarmic::FP::FPRoundInt<u64>(a, fpcr, DecodeRoundingMode(b, fpcr), c != 0, fpsr);
            break;
        case Op::F32ToFixedS32:
            result = Dynarmic::FP::FPToFixed<u32>(32, static_cast<u32>(a), static_cast<std::size_t>(b), false, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F32ToFixedU32:
            result = Dynarmic::FP::FPToFixed<u32>(32, static_cast<u32>(a), static_cast<std::size_t>(b), true, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F32ToFixedS64:
            result = Dynarmic::FP::FPToFixed<u32>(64, static_cast<u32>(a), static_cast<std::size_t>(b), false, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F32ToFixedU64:
            result = Dynarmic::FP::FPToFixed<u32>(64, static_cast<u32>(a), static_cast<std::size_t>(b), true, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F64ToFixedS32:
            result = Dynarmic::FP::FPToFixed<u64>(32, a, static_cast<std::size_t>(b), false, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F64ToFixedU32:
            result = Dynarmic::FP::FPToFixed<u64>(32, a, static_cast<std::size_t>(b), true, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F64ToFixedS64:
            result = Dynarmic::FP::FPToFixed<u64>(64, a, static_cast<std::size_t>(b), false, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F64ToFixedU64:
            result = Dynarmic::FP::FPToFixed<u64>(64, a, static_cast<std::size_t>(b), true, fpcr, DecodeRoundingMode(c, fpcr), fpsr);
            break;
        case Op::F32Compare:
            result = ArmFpCompare<u32, f32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr, c != 0);
            break;
        case Op::F64Compare:
            result = ArmFpCompare<u64, f64>(a, b, fpcr, fpsr, c != 0);
            break;
        case Op::F32Max:
            result = ArmFpMinMax<u32, f32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr, true, false);
            break;
        case Op::F32Min:
            result = ArmFpMinMax<u32, f32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr, false, false);
            break;
        case Op::F64Max:
            result = ArmFpMinMax<u64, f64>(a, b, fpcr, fpsr, true, false);
            break;
        case Op::F64Min:
            result = ArmFpMinMax<u64, f64>(a, b, fpcr, fpsr, false, false);
            break;
        case Op::F32MaxNumeric:
            result = ArmFpMinMax<u32, f32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr, true, true);
            break;
        case Op::F32MinNumeric:
            result = ArmFpMinMax<u32, f32>(static_cast<u32>(a), static_cast<u32>(b), fpcr, fpsr, false, true);
            break;
        case Op::F64MaxNumeric:
            result = ArmFpMinMax<u64, f64>(a, b, fpcr, fpsr, true, true);
            break;
        case Op::F64MinNumeric:
            result = ArmFpMinMax<u64, f64>(a, b, fpcr, fpsr, false, true);
            break;
        default:
            break;
    }

    if (ctx) {
        ctx->fpsr = fpsr.Value();
    }
    return result;
}

void VecHelper(abi::CpuContext* ctx, u32 op_raw, u32 rd, u32 rn, u32 rm, u32 imm) {
    // Allow scratch slots 32..34 in kCpuContextStride (0x350..0x37F) used by EmitVecHelperFallback.
    if (!ctx || rd >= 35 || rn >= 35 || rm >= 35) return;
    const auto op = static_cast<VecHelperOp>(op_raw);

    auto reg_ptr = [&](u32 reg) -> u8* {
        return reinterpret_cast<u8*>(ctx) + abi::kOffV + static_cast<std::size_t>(reg) * 16;
    };
    auto load_state = [&](u32 reg) {
        Dynarmic::Common::Crypto::AES::State s{};
        std::memcpy(s.data(), reg_ptr(reg), 16);
        return s;
    };
    auto store_state = [&](u32 reg, const Dynarmic::Common::Crypto::AES::State& s) {
        std::memcpy(reg_ptr(reg), s.data(), 16);
    };

    switch (op) {
        case VecHelperOp::AesEncryptRound: {
            auto d = load_state(rd);
            auto n = load_state(rn);
            for (std::size_t i = 0; i < 16; ++i) d[i] ^= n[i];
            Dynarmic::Common::Crypto::AES::State out{};
            Dynarmic::Common::Crypto::AES::EncryptSingleRound(out, d);
            store_state(rd, out);
            break;
        }
        case VecHelperOp::AesDecryptRound: {
            auto d = load_state(rd);
            auto n = load_state(rn);
            for (std::size_t i = 0; i < 16; ++i) d[i] ^= n[i];
            Dynarmic::Common::Crypto::AES::State out{};
            Dynarmic::Common::Crypto::AES::DecryptSingleRound(out, d);
            store_state(rd, out);
            break;
        }
        case VecHelperOp::AesMixColumns: {
            auto n = load_state(rn);
            Dynarmic::Common::Crypto::AES::State out{};
            Dynarmic::Common::Crypto::AES::MixColumns(out, n);
            store_state(rd, out);
            break;
        }
        case VecHelperOp::AesInvMixColumns: {
            auto n = load_state(rn);
            Dynarmic::Common::Crypto::AES::State out{};
            Dynarmic::Common::Crypto::AES::InverseMixColumns(out, n);
            store_state(rd, out);
            break;
        }
        case VecHelperOp::Pmul64: {
            u64 a = 0, b = 0;
            const std::size_t lane = (imm & 1u) ? 8 : 0;
            std::memcpy(&a, reg_ptr(rn) + lane, 8);
            std::memcpy(&b, reg_ptr(rm) + lane, 8);
            u64 lo = 0, hi = 0;
            for (u32 bit = 0; bit < 64; ++bit) {
                if ((b >> bit) & 1ULL) {
                    lo ^= (a << bit);
                    if (bit > 0) hi ^= (a >> (64 - bit));
                }
            }
            std::memcpy(reg_ptr(rd), &lo, 8);
            std::memcpy(reg_ptr(rd) + 8, &hi, 8);
            break;
        }
        case VecHelperOp::Sha256H:
        case VecHelperOp::Sha256H2: {
            u32 x[4], y[4], w[4];
            for (int i = 0; i < 4; ++i) {
                x[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                y[i] = LoadU32LE(reg_ptr(rn) + i * 4);
                w[i] = LoadU32LE(reg_ptr(rm) + i * 4);
            }
            const bool is_h = (op == VecHelperOp::Sha256H);
            for (int i = 0; i < 4; ++i) {
                u32 ch = (y[0] & y[1]) ^ (~y[0] & y[2]);
                u32 maj = (x[0] & x[1]) ^ (x[0] & x[2]) ^ (x[1] & x[2]);
                u32 s1 = Ror32(y[0], 6) ^ Ror32(y[0], 11) ^ Ror32(y[0], 25);
                u32 s0 = Ror32(x[0], 2) ^ Ror32(x[0], 13) ^ Ror32(x[0], 22);
                u32 t = ch + s1 + w[i] + y[3];
                u32 t2 = t + maj + s0;
                y[3] = y[2];
                y[2] = y[1];
                y[1] = y[0];
                y[0] = t + x[3];
                x[3] = x[2];
                x[2] = x[1];
                x[1] = x[0];
                x[0] = t2;
            }
            for (int i = 0; i < 4; ++i) {
                StoreU32LE(reg_ptr(rd) + i * 4, is_h ? x[i] : y[i]);
            }
            break;
        }
        case VecHelperOp::Sha256Su0: {
            u32 d[4], n[4], out[4];
            for (int i = 0; i < 4; ++i) {
                d[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                n[i] = LoadU32LE(reg_ptr(rn) + i * 4);
            }
            u32 elt[4] = {d[1], d[2], d[3], n[0]};
            for (int i = 0; i < 4; ++i) {
                u32 sig0 = Ror32(elt[i], 7) ^ Ror32(elt[i], 18) ^ (elt[i] >> 3);
                out[i] = d[i] + sig0;
                StoreU32LE(reg_ptr(rd) + i * 4, out[i]);
            }
            break;
        }
        case VecHelperOp::Sha256Su1: {
            u32 d[4], n[4], m[4];
            for (int i = 0; i < 4; ++i) {
                d[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                n[i] = LoadU32LE(reg_ptr(rn) + i * 4);
                m[i] = LoadU32LE(reg_ptr(rm) + i * 4);
            }
            u32 t0[4] = {n[1], n[2], n[3], m[0]};
            u32 t1[2] = {m[2], m[3]};
            for (int i = 0; i < 2; ++i) {
                u32 sig1 = Ror32(t1[i], 17) ^ Ror32(t1[i], 19) ^ (t1[i] >> 10);
                d[i] += t0[i] + sig1;
            }
            for (int i = 2; i < 4; ++i) {
                u32 sig1 = Ror32(d[i - 2], 17) ^ Ror32(d[i - 2], 19) ^ (d[i - 2] >> 10);
                d[i] += t0[i] + sig1;
            }
            for (int i = 0; i < 4; ++i) {
                StoreU32LE(reg_ptr(rd) + i * 4, d[i]);
            }
            break;
        }
        case VecHelperOp::Sha1H: {
            u32 x = LoadU32LE(reg_ptr(rn));
            std::memset(reg_ptr(rd), 0, 16);
            StoreU32LE(reg_ptr(rd), Rol32(x, 30));
            break;
        }
        case VecHelperOp::Sha1C:
        case VecHelperOp::Sha1P:
        case VecHelperOp::Sha1M: {
            u32 x[4], w[4];
            for (int i = 0; i < 4; ++i) {
                x[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                w[i] = LoadU32LE(reg_ptr(rm) + i * 4);
            }
            u32 y = LoadU32LE(reg_ptr(rn));
            for (int i = 0; i < 4; ++i) {
                u32 f = 0;
                if (op == VecHelperOp::Sha1C) {
                    f = (x[1] & x[2]) ^ (~x[1] & x[3]);
                } else if (op == VecHelperOp::Sha1P) {
                    f = x[1] ^ x[2] ^ x[3];
                } else {
                    f = (x[1] & x[2]) | (x[1] & x[3]) | (x[2] & x[3]);
                }
                u32 t = f + y + Rol32(x[0], 5) + w[i];
                y = x[3];
                x[3] = x[2];
                x[2] = Rol32(x[1], 30);
                x[1] = x[0];
                x[0] = t;
            }
            for (int i = 0; i < 4; ++i) {
                StoreU32LE(reg_ptr(rd) + i * 4, x[i]);
            }
            break;
        }
        case VecHelperOp::Sha1Su0: {
            u32 d[4], n[4], m[4];
            for (int i = 0; i < 4; ++i) {
                d[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                n[i] = LoadU32LE(reg_ptr(rn) + i * 4);
                m[i] = LoadU32LE(reg_ptr(rm) + i * 4);
            }
            u32 t[4] = {d[2], d[3], n[0], n[1]};
            for (int i = 0; i < 4; ++i) {
                StoreU32LE(reg_ptr(rd) + i * 4, d[i] ^ t[i] ^ m[i]);
            }
            break;
        }
        case VecHelperOp::Sha1Su1: {
            u32 d[4], n[4];
            for (int i = 0; i < 4; ++i) {
                d[i] = LoadU32LE(reg_ptr(rd) + i * 4);
                n[i] = LoadU32LE(reg_ptr(rn) + i * 4);
            }
            u32 t0 = d[0] ^ n[1];
            u32 t1 = d[1] ^ n[2];
            u32 t2 = d[2] ^ n[3];
            u32 r0 = Rol32(t0, 1);
            u32 r1 = Rol32(t1, 1);
            u32 r2 = Rol32(t2, 1);
            u32 r3 = Rol32(d[3] ^ r0, 1);
            StoreU32LE(reg_ptr(rd) + 0, r0);
            StoreU32LE(reg_ptr(rd) + 4, r1);
            StoreU32LE(reg_ptr(rd) + 8, r2);
            StoreU32LE(reg_ptr(rd) + 12, r3);
            break;
        }
        default:
            break;
    }
}

u64 GetCntpct() {
    static const auto kStart = std::chrono::steady_clock::now();
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - kStart).count();
    // Switch CNTPCT_EL0 runs at 19.2 MHz (19,200,000 ticks/sec = 192 / 10000 ns)
    // Use 128-bit intermediate to avoid overflow
    const u64 ns = elapsed_ns > 0 ? static_cast<u64>(elapsed_ns) : 0ULL;
    return (ns / 1000000000ULL) * 19200000ULL + ((ns % 1000000000ULL) * 192ULL) / 10000ULL;
}

void DataCacheOp(GuestMemory& mem, abi::CpuContext* ctx, VAddr va, u32 op) {
    // op == 0 => DC ZVA (zero 64-byte block aligned down to 64 bytes)
    if (op == 0) {
        VAddr aligned = va & ~63ULL;
        if (!mem.ZeroBytes(aligned, 64)) {
            if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        }
    }
}

}  // namespace wasmnx::runtime
