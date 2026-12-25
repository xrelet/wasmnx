#include <stdint.h>

typedef float    v4f32 __attribute__((vector_size(16)));
typedef int32_t  v4i32 __attribute__((vector_size(16)));
typedef uint8_t  v16u8 __attribute__((vector_size(16)));

// ============================================================================
// 1. 64-bit & 32-bit Arithmetic, MulHi, Div (incl. div-by-0), Bitwise
// ============================================================================
uint64_t test_arith64(uint64_t a, uint64_t b, int64_t c) {
    uint64_t sum = a + b;
    uint64_t diff = a - b;
    uint64_t prod = a * b;
    __uint128_t wide_u = (__uint128_t)a * (__uint128_t)b;
    __int128 wide_s = (__int128)(int64_t)a * (__int128)c;
    uint64_t mulhi_u = (uint64_t)(wide_u >> 64);
    uint64_t mulhi_s = (uint64_t)((uint64_t)((__uint128_t)wide_s >> 64));
    uint64_t q_u = b ? (a / b) : 0;
    int64_t  q_s = c ? ((int64_t)a / c) : 0;
    uint64_t rot = (a >> (b & 63)) | (a << ((-b) & 63));
    uint64_t clz = a ? (uint64_t)__builtin_clzll(a) : 64;
    uint64_t bswap = __builtin_bswap64(a);
    return (sum ^ diff) + prod + mulhi_u + mulhi_s + q_u + (uint64_t)q_s + rot + clz + bswap;
}

uint32_t test_arith32(uint32_t a, uint32_t b, int32_t c) {
    uint32_t q_u;
    int32_t  q_s;
    // Direct UDIV/SDIV to also verify AArch64 trap-free div-by-0 and INT_MIN/-1!
    __asm__ volatile("udiv %w0, %w1, %w2" : "=r"(q_u) : "r"(a), "r"(b));
    __asm__ volatile("sdiv %w0, %w1, %w2" : "=r"(q_s) : "r"(a), "r"(c));
    uint32_t clz = __builtin_clz(a | 1u);
    uint32_t bswap = __builtin_bswap32(a);
    uint32_t ror = (a >> (b & 31)) | (a << ((-b) & 31));
    return q_u + (uint32_t)q_s + clz + bswap + ror;
}

// ============================================================================
// 2. Signed/Unsigned Flags, Conditional Select, 128-bit ADDS/ADC & SUBS/SBC
// ============================================================================
uint64_t test_flags_csel(int64_t a, int64_t b) {
    uint64_t mask = 0;
    if (a == b) mask |= (1ULL << 0);
    if (a != b) mask |= (1ULL << 1);
    if (a <  b) mask |= (1ULL << 2);
    if (a <= b) mask |= (1ULL << 3);
    if (a >  b) mask |= (1ULL << 4);
    if (a >= b) mask |= (1ULL << 5);
    if ((uint64_t)a <  (uint64_t)b) mask |= (1ULL << 6);
    if ((uint64_t)a <= (uint64_t)b) mask |= (1ULL << 7);
    if ((uint64_t)a >  (uint64_t)b) mask |= (1ULL << 8);
    if ((uint64_t)a >= (uint64_t)b) mask |= (1ULL << 9);
    // Test signed overflow (V flag) via ADDS
    int64_t ov = 0;
    __asm__ volatile(
        "adds xzr, %1, %2\n\t"
        "cset %0, vs\n\t"
        : "=r"(ov) : "r"(a), "r"(b) : "cc");
    if (ov) mask |= (1ULL << 10);
    // Test 128-bit add with carry (ADDS + ADC)
    uint64_t lo, hi;
    __asm__ volatile(
        "adds %0, %2, %3\n\t"
        "adc  %1, xzr, xzr\n\t"
        : "=&r"(lo), "=r"(hi) : "r"(a), "r"(b) : "cc");
    return mask | (hi << 16) | ((lo & 0xFFFFULL) << 32);
}

// ============================================================================
// 3. Loops, Recursion (BL + stack frame), and In-Place Sorting
// ============================================================================
uint64_t test_fib_iter(uint32_t n) {
    uint64_t a = 0, b = 1;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t t = a + b;
        a = b;
        b = t;
    }
    return a;
}

__attribute__((noinline))
uint64_t test_fib_rec(uint32_t n) {
    if (n <= 1) return n;
    return test_fib_rec(n - 1) + test_fib_rec(n - 2);
}

void test_sort_i32(int32_t* arr, uint32_t n) {
    // Insertion sort exercising signed comparisons, loops, and memory R/W
    for (uint32_t i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

// ============================================================================
// 4. Direct BL, Tail Call B, Indirect BLR, and Switch Jump Table BR
// ============================================================================
__attribute__((noinline)) int64_t op_add(int64_t a, int64_t b) { return a + b; }
__attribute__((noinline)) int64_t op_sub(int64_t a, int64_t b) { return a - b; }
__attribute__((noinline)) int64_t op_mul(int64_t a, int64_t b) { return a * b; }
__attribute__((noinline)) int64_t op_xor(int64_t a, int64_t b) { return a ^ b; }

typedef int64_t (*binop_fn)(int64_t, int64_t);

int64_t test_indirect_blr(binop_fn fn, int64_t a, int64_t b) {
    return fn(a, b) + 100;
}

// Forces a tail call `B op_mul` at -O2
__attribute__((noinline))
int64_t test_tail_call(int64_t a, int64_t b) {
    return op_mul(a + 3, b + 5);
}

// 12-case switch compiled with -fPIC -> emits ADR/ADRP + LDRB + ADD + BR jump table!
__attribute__((noinline))
int32_t test_switch_jt(int32_t x, int32_t a, int32_t b) {
    int32_t r = a;
    switch (x) {
        case 0:  r = a + b + 1; break;
        case 1:  r = a - b + 2; break;
        case 2:  r = a * b + 3; break;
        case 3:  r = (a ^ b) + 4; break;
        case 4:  r = (a | b) + 5; break;
        case 5:  r = (a & b) + 6; break;
        case 6:  r = (a << 2) + b + 7; break;
        case 7:  r = (a >> 1) - b + 8; break;
        case 8:  r = a * 3 + b * 5; break;
        case 9:  r = a * 7 - b * 3; break;
        case 10: r = (a + 11) ^ (b + 13); break;
        case 11: r = (a - 17) * (b + 19); break;
        default: r = -1; break;
    }
    return r * 2 + 1;
}

// ============================================================================
// 5. NEON SIMD128 Float4, Int4, FMA, Permute, TBL, Popcnt
// ============================================================================
void test_neon_f32x4(const float* a, const float* b, const float* c, float* out) {
    v4f32 va = *(const v4f32*)a;
    v4f32 vb = *(const v4f32*)b;
    v4f32 vc = *(const v4f32*)c;
    // FMLA: vc + va * vb
    v4f32 acc = vc;
    __asm__("fmla %0.4s, %1.4s, %2.4s" : "+w"(acc) : "w"(va), "w"(vb));
    v4f32 sum = acc + (va - vb);
    *(v4f32*)out = sum;
}

void test_neon_i32x4(const int32_t* a, const int32_t* b, int32_t* out) {
    v4i32 va = *(const v4i32*)a;
    v4i32 vb = *(const v4i32*)b;
    v4i32 prod = va * vb;
    v4i32 sum = (va + vb) ^ prod;
    *(v4i32*)out = sum;
}

// Paired minimum and maximum on 64-bit vectors, as used for rectangle overlap tests, and a halving subtract
void test_neon_paired(const int32_t* a, const int32_t* b, int32_t* out) {
    __asm__ volatile(
        "ldr d0, [%0]\n\t"
        "ldr d1, [%1]\n\t"
        "smaxp v2.2s, v0.2s, v1.2s\n\t"
        "sminp v3.2s, v0.2s, v1.2s\n\t"
        "umaxp v4.2s, v0.2s, v1.2s\n\t"
        "shsub v5.2s, v0.2s, v1.2s\n\t"
        "stp d2, d3, [%2]\n\t"
        "stp d4, d5, [%2, #16]\n\t"
        : : "r"(a), "r"(b), "r"(out) : "v0", "v1", "v2", "v3", "v4", "v5", "memory");
}

void test_neon_bytes(const uint8_t* src, const uint8_t* idx, uint8_t* out) {
    v16u8 vsrc = *(const v16u8*)src;
    v16u8 vidx = *(const v16u8*)idx;
    v16u8 vres;
    // TBL (table lookup) + CNT (popcnt) + ADD
    __asm__(
        "tbl %0.16b, {%1.16b}, %2.16b\n\t"
        "cnt %2.16b, %0.16b\n\t"
        "add %0.16b, %0.16b, %2.16b\n\t"
        : "=&w"(vres), "+w"(vsrc), "+w"(vidx));
    *(v16u8*)out = vres;
}

// ============================================================================
// 6. Scalar Floating Point (F32 + F64, SQRT, FMA, FCMP incl. NaN, FCVT)
// ============================================================================
uint64_t test_fp_math(float fa, float fb, double da, double db, double* out_d) {
    float f_fma, f_sq;
    float c15 = 1.5f;
    float pos_fa = fa > 0.0f ? fa : -fa;
    __asm__("fmadd %s0, %s1, %s2, %s3" : "=w"(f_fma) : "w"(fa), "w"(fb), "w"(c15));
    __asm__("fsqrt %s0, %s1" : "=w"(f_sq) : "w"(pos_fa));
    double d_res = (da * db) + (double)f_fma - (double)f_sq;
    *out_d = d_res;

    uint64_t flags = 0;
    if (fa < fb)  flags |= 1;
    if (fa == fb) flags |= 2;
    if (fa > fb)  flags |= 4;
    if (da != da) flags |= 8;  // NaN unordered test!
    int32_t iv = (int32_t)d_res;
    return flags | ((uint64_t)(uint32_t)iv << 32);
}

// ============================================================================
// 7. Memory Operations (8/16/32/64/128-bit + PageTable aliasing + unaligned)
// ============================================================================
uint64_t test_mem_alias(uint8_t* ptr_a, uint8_t* ptr_b) {
    // Write various widths through ptr_a, read back through aliased ptr_b!
    *(uint8_t*)(ptr_a + 0)  = 0x5Au;
    *(uint16_t*)(ptr_a + 2) = 0xBEEFu;
    *(uint32_t*)(ptr_a + 4) = 0x12345678u;
    *(uint64_t*)(ptr_a + 8) = 0xCAFEBABEDEADBEEFULL;

    uint64_t r8  = *(uint8_t*)(ptr_b + 0);
    uint64_t r16 = *(uint16_t*)(ptr_b + 2);
    uint64_t r32 = *(uint32_t*)(ptr_b + 4);
    uint64_t r64 = *(uint64_t*)(ptr_b + 8);

    // Also test signed loads
    *(int8_t*)(ptr_a + 16)  = -42;
    *(int16_t*)(ptr_a + 18) = -1234;
    int64_t s8  = *(int8_t*)(ptr_b + 16);
    int64_t s16 = *(int16_t*)(ptr_b + 18);

    return r8 + r16 + r32 + r64 + (uint64_t)(s8 + s16);
}

// Cross-page boundary 8-byte write/read (exercises PageTable slow path!)
// The loads around the store use the same address, whose page moves when the store writes to it
uint64_t test_demand_zero(const volatile uint64_t* ptr_a, volatile uint64_t* ptr_b, uint64_t val) {
    uint64_t before = ptr_a[0] + ptr_a[1];
    ptr_b[1] = val;
    return before + ptr_a[1] * 2 + ptr_a[0];
}

uint64_t test_mem_cross_page(uint8_t* boundary_minus_4, uint64_t val) {
    *(volatile uint64_t*)boundary_minus_4 = val;
    return *(volatile uint64_t*)boundary_minus_4;
}

// ============================================================================
// 8. SVC #0x26 + MRS TPIDRRO_EL0
// ============================================================================
uint64_t test_svc_and_tls(uint64_t arg0, uint64_t arg1) {
    register uint64_t x0 __asm__("x0") = arg0;
    register uint64_t x1 __asm__("x1") = arg1;
    __asm__ volatile(
        "svc #0x26\n\t"
        : "+r"(x0), "+r"(x1)
        :
        : "memory");
    uint64_t tls = 0;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(tls));
    return x0 + x1 + tls;
}

// ============================================================================
// 9. Symbol Interposition (nvnBootstrapLoader)
// ============================================================================
__attribute__((noinline))
uint64_t nvnBootstrapLoader(const char* name) {
    // If NOT interposed, returns 0xBAD00000 + first char!
    return 0xBAD00000ULL + (uint64_t)(uint8_t)name[0];
}

__attribute__((noinline))
uint64_t test_call_nvn(const char* name) {
    uint64_t fn_ptr = nvnBootstrapLoader(name);
    return fn_ptr + 0x10ULL;
}

// ============================================================================
// 10. Multi-value register preservation stress test (X0..X3, SP across BL/B/BLR)
// ============================================================================
__attribute__((noinline))
uint64_t mv_leaf(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    return (x0 * 3) + (x1 * 5) + (x2 * 7) + (x3 * 11);
}

__attribute__((noinline))
uint64_t mv_tail(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    return mv_leaf(x0 + 1, x1 + 2, x2 + 3, x3 + 4);
}

uint64_t test_multivalue_chain(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    uint64_t a = mv_leaf(x0, x1, x2, x3);
    uint64_t b = mv_tail(x0, x1, x2, x3);
    return a + b;
}

// ============================================================================
// 11. longjmp out of nested calls, back to a setjmp that already returned
// ============================================================================
typedef uint64_t jump_buffer[13];

__attribute__((naked, noinline, returns_twice))
int setjmp(uint64_t* buffer) {
    __asm__(
        "stp x19, x20, [x0]\n\t"
        "stp x21, x22, [x0, #16]\n\t"
        "stp x23, x24, [x0, #32]\n\t"
        "stp x25, x26, [x0, #48]\n\t"
        "stp x27, x28, [x0, #64]\n\t"
        "stp x29, x30, [x0, #80]\n\t"
        "mov x2, sp\n\t"
        "str x2, [x0, #96]\n\t"
        "mov w0, #0\n\t"
        "ret");
}

__attribute__((naked, noinline, noreturn))
void longjmp(uint64_t* buffer, int value) {
    __asm__(
        "ldp x19, x20, [x0]\n\t"
        "ldp x21, x22, [x0, #16]\n\t"
        "ldp x23, x24, [x0, #32]\n\t"
        "ldp x25, x26, [x0, #48]\n\t"
        "ldp x27, x28, [x0, #64]\n\t"
        "ldp x29, x30, [x0, #80]\n\t"
        "ldr x2, [x0, #96]\n\t"
        "mov sp, x2\n\t"
        "mov w0, w1\n\t"
        "ret");
}

__attribute__((noinline))
uint64_t jump_from_depth(uint64_t* buffer, uint64_t depth, int value) {
    if (depth == 0) {
        if (value != 0) longjmp(buffer, value);
        return 1;
    }
    return jump_from_depth(buffer, depth - 1, value) + 1;
}

// Jumps `count` times, from one call deeper each time, and returns the sum of the values
__attribute__((noinline))
uint64_t test_longjmp(uint64_t count) {
    jump_buffer buffer;
    volatile uint64_t jumps = 0;
    volatile uint64_t sum = 0;
    sum += (uint64_t)setjmp(buffer);
    if (jumps < count) {
        jumps++;
        jump_from_depth(buffer, jumps, (int)jumps * 10);
    }
    return sum * 100 + jump_from_depth(buffer, 4, 0);
}

// A protected call inside a protected call: each jump has to end up in its own one
uint64_t test_nested_longjmp(uint64_t count) {
    jump_buffer buffer;
    volatile uint64_t inner = 0;
    const int value = setjmp(buffer);
    if (value == 0) {
        inner = test_longjmp(count);
        jump_from_depth(buffer, 3, 7);
    }
    return inner * 10 + (uint64_t)value;
}

// Refines the estimate for zero, where infinity times zero must not become NaN
__attribute__((noinline))
uint64_t test_reciprocal_steps(uint64_t inf_bits) {
    uint32_t inf = (uint32_t)inf_bits;
    uint32_t recip, rsqrt;
    __asm__ volatile("fmov s0, %w2\n"
                     "movi v1.2d, #0\n"
                     "frecps s2, s0, s1\n"
                     "fmov %w0, s2\n"
                     "dup v0.4s, v0.s[0]\n"
                     "frsqrts v2.4s, v1.4s, v0.4s\n"
                     "umov %w1, v2.s[3]\n"
                     : "=&r"(recip), "=&r"(rsqrt)
                     : "r"(inf)
                     : "v0", "v1", "v2");
    return ((uint64_t)recip << 32) | rsqrt;
}

// Explicit indirect tail call (BR x4 -> WASM multi-value return_call_indirect!)
__attribute__((noinline))
uint64_t test_indirect_tail_br(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
                               uint64_t (*fn)(uint64_t, uint64_t, uint64_t, uint64_t)) {
    return fn(x0 + 2, x1 + 4, x2 + 6, x3 + 8);
}
