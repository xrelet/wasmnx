#include "runtime/host_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#include "dynarmic/common/crypto/aes.h"
#include "dynarmic/common/crypto/crc32.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/op.h"
#include "dynarmic/common/fp/process_nan.h"
#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/common/fp/unpacked.h"
#include "dynarmic/common/math_util.h"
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

using VecBytes = std::array<u8, 16>;

template <typename T, typename Fn>
VecBytes MapLanes(const VecBytes& n, const VecBytes& m, Fn fn) {
    using Lanes = std::array<T, 16 / sizeof(T)>;
    auto a = std::bit_cast<Lanes>(n);
    const auto b = std::bit_cast<Lanes>(m);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = fn(a[i], b[i]);
    return std::bit_cast<VecBytes>(a);
}

template <bool Signed, typename Fn>
VecBytes MapSized(u32 element_bytes, const VecBytes& n, const VecBytes& m, Fn fn) {
    switch (element_bytes) {
    case 1: return MapLanes<std::conditional_t<Signed, i8, u8>>(n, m, fn);
    case 2: return MapLanes<std::conditional_t<Signed, i16, u16>>(n, m, fn);
    case 4: return MapLanes<std::conditional_t<Signed, i32, u32>>(n, m, fn);
    default: return MapLanes<std::conditional_t<Signed, i64, u64>>(n, m, fn);
    }
}

template <typename T>
T Saturate(__int128 value) {
    return static_cast<T>(std::clamp<__int128>(value, std::numeric_limits<T>::min(), std::numeric_limits<T>::max()));
}

// The shift is the signed low byte of the second operand. Negative shifts go right and round.
template <typename T>
T RoundingShiftLeft(T value, T shift_operand) {
    constexpr int kBits = sizeof(T) * 8;
    const int shift = static_cast<i8>(shift_operand);
    if (shift >= kBits) return 0;
    if (shift >= 0) return static_cast<T>(static_cast<std::make_unsigned_t<T>>(value) << shift);
    if (shift < -kBits) return 0;
    const auto wide = static_cast<__int128>(value);
    return static_cast<T>((wide + (static_cast<__int128>(1) << (-shift - 1))) >> -shift);
}

std::pair<u64, u64> CarrylessMultiply(u64 a, u64 b) {
    u64 lo = 0, hi = 0;
    for (u32 bit = 0; bit < 64; ++bit) {
        if (((b >> bit) & 1u) == 0) continue;
        lo ^= a << bit;
        if (bit > 0) hi ^= a >> (64 - bit);
    }
    return {lo, hi};
}

VecBytes PolynomialMultiplyLong(const VecBytes& n, const VecBytes& m, u32 element_bytes) {
    if (element_bytes == 8) {
        const auto a = std::bit_cast<std::array<u64, 2>>(n);
        const auto b = std::bit_cast<std::array<u64, 2>>(m);
        const auto [lo, hi] = CarrylessMultiply(a[0], b[0]);
        return std::bit_cast<VecBytes>(std::array{lo, hi});
    }
    std::array<u16, 8> out{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<u16>(CarrylessMultiply(n[i], m[i]).first);
    return std::bit_cast<VecBytes>(out);
}

template <typename T, typename Wide>
VecBytes DoublingMultiplyLong(const VecBytes& n, const VecBytes& m) {
    const auto a = std::bit_cast<std::array<T, 16 / sizeof(T)>>(n);
    const auto b = std::bit_cast<std::array<T, 16 / sizeof(T)>>(m);
    std::array<Wide, 16 / sizeof(Wide)> out{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = Saturate<Wide>(static_cast<__int128>(a[i]) * b[i] * 2);
    return std::bit_cast<VecBytes>(out);
}

template <typename T>
T FpMultiplyExtended(T a, T b) {
    const bool zero_times_infinity = (a == 0 && std::isinf(b)) || (std::isinf(a) && b == 0);
    if (!zero_times_infinity) return a * b;
    return std::signbit(a) == std::signbit(b) ? T{2} : T{-2};
}

template <typename Step>
VecBytes AesStep(Step step, const VecBytes& state) {
    Dynarmic::Common::Crypto::AES::State in{}, out{};
    std::memcpy(in.data(), state.data(), 16);
    step(out, in);
    return std::bit_cast<VecBytes>(out);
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
    // Slots 32..34 (0x350..0x37F) are the scratch slots the recompiler passes operands in.
    if (!ctx || rd >= 35 || rn >= 35 || rm >= 35) return;
    using Op = abi::VecHelperOp;
    const auto slot = [&](u32 reg) {
        return reinterpret_cast<u8*>(ctx) + abi::kOffV + static_cast<std::size_t>(reg) * 16;
    };
    VecBytes n{}, m{};
    std::memcpy(n.data(), slot(rn), 16);
    std::memcpy(m.data(), slot(rm), 16);
    const auto finish = [&](const VecBytes& out) { std::memcpy(slot(rd), out.data(), 16); };

    switch (static_cast<Op>(op_raw)) {
    case Op::AesEncryptRound: return finish(AesStep(Dynarmic::Common::Crypto::AES::EncryptSingleRound, n));
    case Op::AesDecryptRound: return finish(AesStep(Dynarmic::Common::Crypto::AES::DecryptSingleRound, n));
    case Op::AesMixColumns: return finish(AesStep(Dynarmic::Common::Crypto::AES::MixColumns, n));
    case Op::AesInvMixColumns: return finish(AesStep(Dynarmic::Common::Crypto::AES::InverseMixColumns, n));
    case Op::PolynomialMultiply:
        return finish(MapLanes<u8>(n, m, [](u8 a, u8 b) { return static_cast<u8>(CarrylessMultiply(a, b).first); }));
    case Op::PolynomialMultiplyLong: return finish(PolynomialMultiplyLong(n, m, imm));
    case Op::RoundingShiftLeftSigned:
        return finish(MapSized<true>(imm, n, m, [](auto a, auto b) { return RoundingShiftLeft(a, b); }));
    case Op::RoundingShiftLeftUnsigned:
        return finish(MapSized<false>(imm, n, m, [](auto a, auto b) { return RoundingShiftLeft(a, b); }));
    case Op::AccumulateUnsigned:
        return finish(MapSized<true>(imm, n, m, [](auto a, auto b) {
            using T = decltype(a);
            return Saturate<T>(static_cast<__int128>(b) + static_cast<std::make_unsigned_t<T>>(a));
        }));
    case Op::AccumulateSigned:
        return finish(MapSized<false>(imm, n, m, [](auto a, auto b) {
            using T = decltype(a);
            return Saturate<T>(static_cast<__int128>(b) + static_cast<std::make_signed_t<T>>(a));
        }));
    case Op::DoublingMultiplyLong:
        return finish(imm == 2 ? DoublingMultiplyLong<i16, i32>(n, m) : DoublingMultiplyLong<i32, i64>(n, m));
    case Op::SaturatedAbs64:
        return finish(MapLanes<i64>(n, m, [](i64 a, i64) { return Saturate<i64>(a < 0 ? -static_cast<__int128>(a) : a); }));
    case Op::SaturatedNeg64:
        return finish(MapLanes<i64>(n, m, [](i64 a, i64) { return Saturate<i64>(-static_cast<__int128>(a)); }));
    case Op::RecipEstimate:
        return finish(MapLanes<u32>(n, m, [](u32 a, u32) {
            return a < 0x80000000u ? 0xFFFFFFFFu : (0x100u | Dynarmic::Common::RecipEstimate(a >> 23)) << 23;
        }));
    case Op::RecipSqrtEstimate:
        return finish(MapLanes<u32>(n, m, [](u32 a, u32) {
            return a < 0x40000000u ? 0xFFFFFFFFu : (0x100u | Dynarmic::Common::RecipSqrtEstimate(a >> 23)) << 23;
        }));
    case Op::FpMultiplyExtended:
        if (imm == 4) return finish(MapLanes<f32>(n, m, FpMultiplyExtended<f32>));
        return finish(MapLanes<f64>(n, m, FpMultiplyExtended<f64>));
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
