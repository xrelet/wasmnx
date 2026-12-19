// 01_alu_neon.c - Progressive AArch64 Guest NSO Test #1
// Exercises:
//   - 64-bit & 32-bit ALU, signed/unsigned overflow & carry flags (ADDS/SUBS/ADC/SBC)
//   - Recursive and iterative loops
//   - Dense switch jump table (emits .rodata table + indirect BR)
//   - Indirect function pointer calls (BLR) via global table (tests R_AARCH64_RELATIVE)
//   - NEON SIMD (arm_neon.h): float32x4 dot product & 4x4 matrix-vector multiply + int32x4 ops
// Prints deterministic hex checksum via svcOutputDebugString and returns it in X0.
// Expected deterministic golden checksum: 0xf30f75c2d4072315

#include <arm_neon.h>
#include "switch_min.h"

static inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

// =============================================================================
// 1. 64-bit & 32-bit ALU + Explicit AArch64 Signed/Unsigned NZCV Flags
// =============================================================================
static __attribute__((noinline)) uint64_t test_alu_and_flags(void) {
    uint64_t acc = 0x123456789ABCDEF0ULL;

    // Signed & unsigned overflow/carry checks using AArch64 ADDS/SUBS + CSET
    uint64_t a = 0xFFFFFFFFFFFFFFF0ULL;
    uint64_t b = 0x0000000000000020ULL;
    uint64_t sum64 = 0, carry64 = 0, overflow64 = 0;
    __asm__ volatile(
        "adds %0, %3, %4\n"
        "cset %1, cs\n"
        "cset %2, vs\n"
        : "=&r"(sum64), "=&r"(carry64), "=&r"(overflow64)
        : "r"(a), "r"(b)
        : "cc");
    acc = mix64(acc, sum64);
    acc = mix64(acc, (carry64 << 8) | overflow64);

    // 32-bit signed overflow: 0x7FFFFFF0 + 0x20 -> V=1, N=1, C=0
    uint32_t s32_a = 0x7FFFFFF0u;
    uint32_t s32_b = 0x00000020u;
    uint32_t sum32 = 0, neg32 = 0, ovf32 = 0, slt32 = 0, ult32 = 0;
    __asm__ volatile(
        "adds %w0, %w5, %w6\n"
        "cset %w1, mi\n"
        "cset %w2, vs\n"
        "cmp  %w5, %w0\n"
        "cset %w3, gt\n"  // signed: 0x7FFFFFF0 > (int32_t)0x80000010 -> 1
        "cset %w4, lo\n"  // unsigned: 0x7FFFFFF0 < 0x80000010 -> 1
        : "=&r"(sum32), "=&r"(neg32), "=&r"(ovf32), "=&r"(slt32), "=&r"(ult32)
        : "r"(s32_a), "r"(s32_b)
        : "cc");
    acc = mix64(acc, (uint64_t)sum32);
    acc = mix64(acc, ((uint64_t)neg32 << 12) | ((uint64_t)ovf32 << 8) |
                     ((uint64_t)slt32 << 4) | (uint64_t)ult32);

    // 64-bit & 32-bit shifts, rotates, signed/unsigned division, clz
    uint64_t x = 0xCAFEBABE13579BDFULL;
    for (uint32_t i = 1; i <= 16; ++i) {
        uint64_t rot = (x << (i & 63u)) | (x >> ((64u - i) & 63u));
        int64_t sx = (int64_t)rot;
        int64_t sdiv = sx / (int64_t)(i * 3u + 1u);
        uint64_t udiv = rot / (uint64_t)(i * 5u + 3u);
        uint32_t lz = (uint32_t)__builtin_clzll(rot | 1ULL);
        x = (uint64_t)sdiv ^ udiv ^ ((uint64_t)lz << 17) ^ (rot >> 7);
        acc = mix64(acc, x);
    }

    return acc;
}

// =============================================================================
// 2. Recursive + Iterative Computation
// =============================================================================
static __attribute__((noinline)) uint64_t rec_mix(uint32_t depth, uint64_t seed) {
    if (depth == 0u) {
        return seed ^ 0x55AA55AA55AA55AAULL;
    }
    uint64_t left = rec_mix(depth - 1u, seed * 6364136223846793005ULL + 1442695040888963407ULL);
    if ((depth & 1u) == 0u) {
        uint64_t right = rec_mix(depth - 1u, (seed >> 3) ^ (uint64_t)depth);
        return mix64(left, right);
    }
    return mix64(left, seed + depth);
}

// =============================================================================
// 3. Dense Switch Jump Table (12 cases)
// =============================================================================
static __attribute__((noinline)) uint64_t switch_dispatch(uint32_t op, uint64_t a, uint64_t b) {
    switch (op) {
        case 0:  return a + b + 0x11u;
        case 1:  return a - b + 0x22u;
        case 2:  return (a ^ b) * 3u;
        case 3:  return (a & b) | ((a >> 5) ^ 0x33u);
        case 4:  return (a | b) ^ (b << 7);
        case 5:  return (a * 7u) + (b >> 3);
        case 6:  return ((uint64_t)((int64_t)a >> 4)) ^ b;
        case 7:  return (a << 9) - (b * 5u);
        case 8:  return (~a) + (b ^ 0x8888u);
        case 9:  return (a / ((b & 0xFFu) + 1u)) + (a % ((b & 0x3Fu) + 1u));
        case 10: return ((a << 13) | (a >> 51)) ^ b;
        case 11: return (uint64_t)(uint32_t)a * (uint64_t)(uint32_t)b;
        default: return a ^ b ^ 0xDEADBEEFULL;
    }
}

// =============================================================================
// 4. Indirect Function Pointer Table (BLR + R_AARCH64_RELATIVE relocations!)
// =============================================================================
typedef uint64_t (*AluOpFn)(uint64_t, uint64_t);

static uint64_t fn_xor_rot(uint64_t a, uint64_t b) {
    return ((a << 11) | (a >> 53)) ^ (b + 0x10203040ULL);
}
static uint64_t fn_mul_add(uint64_t a, uint64_t b) {
    return a * 0x2545F4914F6CDD1DULL + (b ^ 0x55555555ULL);
}
static uint64_t fn_bit_mix(uint64_t a, uint64_t b) {
    return ((a & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((b & 0xF0F0F0F0F0F0F0F0ULL) >> 4);
}
static uint64_t fn_sub_fold(uint64_t a, uint64_t b) {
    return (a - b) ^ ((a + b) >> 1);
}

static AluOpFn g_op_table[4] = {
    fn_xor_rot,
    fn_mul_add,
    fn_bit_mix,
    fn_sub_fold,
};

static __attribute__((noinline)) uint64_t test_indirect_calls(void) {
    uint64_t state = 0x0F1E2D3C4B5A6978ULL;
    for (uint32_t i = 0; i < 32u; ++i) {
        AluOpFn fn = g_op_table[(i ^ (uint32_t)(state >> 3)) & 3u];
        state = fn(state, (uint64_t)i * 0x1010101ULL + 7ULL);
    }
    return state;
}

// =============================================================================
// 5. NEON SIMD: float32x4 dot product + 4x4 mat-vec + int32x4 vector arithmetic
// =============================================================================
static __attribute__((noinline)) uint64_t test_neon_simd(void) {
    // Exact binary-representable floats for 100% bit-exact IEEE-754 results.
    // Compiler barriers prevent constant folding so real AArch64 NEON SIMD executes at runtime.
    static const float kVecA[4] = { 1.5f, -2.25f, 3.75f, 0.5f };
    static const float kVecB[4] = { 4.0f,  2.0f, -1.0f,  8.0f };
    static const float kMat[16] = {
        1.0f,  0.5f,  0.0f, -0.25f,
        0.0f,  2.0f, -0.5f,  1.0f,
        0.25f, 0.0f,  1.5f,  0.5f,
       -1.0f,  0.25f, 0.5f,  2.0f,
    };

    const float* p_a = kVecA;
    const float* p_b = kVecB;
    const float* p_m = kMat;
    __asm__ volatile("" : "+r"(p_a), "+r"(p_b), "+r"(p_m) :: "memory");

    float32x4_t va = vld1q_f32(p_a);
    float32x4_t vb = vld1q_f32(p_b);

    // Dot product: 1.5*4 + (-2.25)*2 + 3.75*(-1) + 0.5*8 = 6 - 4.5 - 3.75 + 4 = 1.75f
    float32x4_t prod = vmulq_f32(va, vb);
    float dot = vaddvq_f32(prod);

    // 4x4 column-major matrix-vector multiply using vmlaq_n_f32
    float32x4_t col0 = vld1q_f32(&p_m[0]);
    float32x4_t col1 = vld1q_f32(&p_m[4]);
    float32x4_t col2 = vld1q_f32(&p_m[8]);
    float32x4_t col3 = vld1q_f32(&p_m[12]);

    float32x4_t mv = vmulq_n_f32(col0, vgetq_lane_f32(va, 0));
    mv = vmlaq_n_f32(mv, col1, vgetq_lane_f32(va, 1));
    mv = vmlaq_n_f32(mv, col2, vgetq_lane_f32(va, 2));
    mv = vmlaq_n_f32(mv, col3, vgetq_lane_f32(va, 3));

    uint32_t fbits[5];
    union { float f; uint32_t u; } conv;
    conv.f = dot;
    fbits[0] = conv.u;
    vst1q_u32(&fbits[1], vreinterpretq_u32_f32(mv));

    // int32x4 vector ops: add, sub, mul, xor, shift
    static const int32_t kI0[4] = { 100, -250, 1024, -77 };
    static const int32_t kI1[4] = { 17,   33,  -9,    42 };
    const int32_t* p_i0 = kI0;
    const int32_t* p_i1 = kI1;
    __asm__ volatile("" : "+r"(p_i0), "+r"(p_i1) :: "memory");

    int32x4_t i0 = vld1q_s32(p_i0);
    int32x4_t i1 = vld1q_s32(p_i1);

    int32x4_t v_add = vaddq_s32(i0, i1);
    int32x4_t v_sub = vsubq_s32(i0, i1);
    int32x4_t v_mul = vmulq_s32(v_add, v_sub);
    int32x4_t v_shl = vshlq_n_s32(i1, 3);
    int32x4_t v_res = veorq_s32(v_mul, v_shl);

    uint32_t ibits[4];
    vst1q_u32(ibits, vreinterpretq_u32_s32(v_res));

    uint64_t acc = 0xA5A55A5A11223344ULL;
    for (int i = 0; i < 5; ++i) {
        acc = mix64(acc, (uint64_t)fbits[i]);
    }
    for (int i = 0; i < 4; ++i) {
        acc = mix64(acc, (uint64_t)ibits[i]);
    }
    return acc;
}

uint64_t main(uint64_t arg0, uint64_t arg1) {
    (void)arg0;
    (void)arg1;

    uint64_t c_alu = test_alu_and_flags();
    uint64_t c_rec = rec_mix(6u, 0x3141592653589793ULL);

    uint64_t c_sw = 0x7766554433221100ULL;
    for (uint32_t i = 0; i < 24u; ++i) {
        c_sw = mix64(c_sw, switch_dispatch(i % 13u, c_sw, (uint64_t)i * 0x9E37u + 13u));
    }

    uint64_t c_ind = test_indirect_calls();
    uint64_t c_neon = test_neon_simd();

    uint64_t checksum = 0xFEDCBA9876543210ULL;
    checksum = mix64(checksum, c_alu);
    checksum = mix64(checksum, c_rec);
    checksum = mix64(checksum, c_sw);
    checksum = mix64(checksum, c_ind);
    checksum = mix64(checksum, c_neon);

    char msg[64] = "01_alu_neon: checksum=0x0000000000000000\n";
    char hex[17];
    fmt_hex64(hex, checksum);
    for (int i = 0; i < 16; ++i) {
        msg[24 + i] = hex[i];
    }
    debug_puts(msg);

    return checksum;
}
