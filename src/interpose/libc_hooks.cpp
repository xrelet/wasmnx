#include "interpose/libc_hooks.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace wasmnx::interpose {

namespace {

inline constexpr u64 kReadPerm  = abi::kPteValid | abi::kPteRead;
inline constexpr u64 kWritePerm = abi::kPteValid | abi::kPteWrite;
inline constexpr std::size_t kStackPageSpanCap = 64;

inline void SignalMemFault(abi::CpuContext& ctx) noexcept {
    ctx.halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
}

inline void WriteI32Result(abi::CpuContext& ctx, int val) noexcept {
    ctx.x[0] = static_cast<u64>(static_cast<u32>(val));
}

inline f32 ReadF32(const abi::CpuContext& ctx, u32 vreg) noexcept {
    f32 val = 0.0f;
    std::memcpy(&val, ctx.v[vreg], sizeof(f32));
    return val;
}

inline void WriteF32(abi::CpuContext& ctx, u32 vreg, f32 val) noexcept {
    std::memset(ctx.v[vreg], 0, 16);
    std::memcpy(ctx.v[vreg], &val, sizeof(f32));
}

inline void CopyNonOverlappingOrMove(u8* dst, const u8* src, std::size_t n) noexcept {
    if (dst == src || n == 0) {
        return;
    }
    const auto d_addr = reinterpret_cast<std::uintptr_t>(dst);
    const auto s_addr = reinterpret_cast<std::uintptr_t>(src);
    if (d_addr + n <= s_addr || s_addr + n <= d_addr) [[likely]] {
        std::memcpy(dst, src, n);
    } else {
        std::memmove(dst, src, n);
    }
}

inline const u8* FastMemchrSlice(const u8* p, u8 needle, std::size_t n) noexcept {
#ifdef __wasm_simd128__
    const v128_t target = wasm_i8x16_splat(static_cast<i8>(needle));
    std::size_t i = 0;
    while (i + 32 <= n) {
        const v128_t v0 = wasm_v128_load(p + i);
        const v128_t v1 = wasm_v128_load(p + i + 16);
        const v128_t eq0 = wasm_i8x16_eq(v0, target);
        const v128_t eq1 = wasm_i8x16_eq(v1, target);
        if (wasm_v128_any_true(wasm_v128_or(eq0, eq1))) [[unlikely]] {
            const u32 m0 = static_cast<u32>(wasm_i8x16_bitmask(eq0));
            if (m0 != 0) {
                return p + i + static_cast<std::size_t>(std::countr_zero(m0));
            }
            const u32 m1 = static_cast<u32>(wasm_i8x16_bitmask(eq1));
            return p + i + 16 + static_cast<std::size_t>(std::countr_zero(m1));
        }
        i += 32;
    }
    if (i + 16 <= n) {
        const v128_t v = wasm_v128_load(p + i);
        const u32 mask = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_eq(v, target)));
        if (mask != 0) {
            return p + i + static_cast<std::size_t>(std::countr_zero(mask));
        }
        i += 16;
    }
    for (; i < n; ++i) {
        if (p[i] == needle) {
            return p + i;
        }
    }
    return nullptr;
#else
    return static_cast<const u8*>(std::memchr(p, needle, n));
#endif
}

inline int FastMemcmpSlice(const u8* a, const u8* b, std::size_t n) noexcept {
    if (a == b || n == 0) {
        return 0;
    }
#ifdef __wasm_simd128__
    std::size_t i = 0;
    while (i + 32 <= n) {
        const v128_t a0 = wasm_v128_load(a + i);
        const v128_t b0 = wasm_v128_load(b + i);
        const v128_t a1 = wasm_v128_load(a + i + 16);
        const v128_t b1 = wasm_v128_load(b + i + 16);
        const v128_t ne0 = wasm_v128_xor(a0, b0);
        const v128_t ne1 = wasm_v128_xor(a1, b1);
        if (wasm_v128_any_true(wasm_v128_or(ne0, ne1))) [[unlikely]] {
            const u32 eq0 = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_eq(a0, b0)));
            const u32 diff0 = (~eq0) & 0xFFFFu;
            if (diff0 != 0) {
                const std::size_t idx = i + static_cast<std::size_t>(std::countr_zero(diff0));
                return static_cast<int>(a[idx]) - static_cast<int>(b[idx]);
            }
            const u32 eq1 = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_eq(a1, b1)));
            const u32 diff1 = (~eq1) & 0xFFFFu;
            const std::size_t idx = i + 16 + static_cast<std::size_t>(std::countr_zero(diff1));
            return static_cast<int>(a[idx]) - static_cast<int>(b[idx]);
        }
        i += 32;
    }
    if (i + 16 <= n) {
        const v128_t va = wasm_v128_load(a + i);
        const v128_t vb = wasm_v128_load(b + i);
        const u32 eq = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_eq(va, vb)));
        const u32 diff = (~eq) & 0xFFFFu;
        if (diff != 0) {
            const std::size_t idx = i + static_cast<std::size_t>(std::countr_zero(diff));
            return static_cast<int>(a[idx]) - static_cast<int>(b[idx]);
        }
        i += 16;
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return static_cast<int>(a[i]) - static_cast<int>(b[i]);
        }
    }
    return 0;
#else
    return std::memcmp(a, b, n);
#endif
}

// Single-pass slice comparison stopping at first difference OR first NUL byte.
// Returns true if comparison finished (result in out_diff), false if all n bytes
// were equal and non-NUL.
inline bool FastStrcmpSlice(const u8* a, const u8* b, std::size_t n, int& out_diff) noexcept {
#ifdef __wasm_simd128__
    const v128_t zero = wasm_i8x16_splat(0);
    std::size_t i = 0;
    while (i + 16 <= n) {
        const v128_t va = wasm_v128_load(a + i);
        const v128_t vb = wasm_v128_load(b + i);
        const v128_t is_nul = wasm_i8x16_eq(va, zero);
        const v128_t is_eq = wasm_i8x16_eq(va, vb);
        const v128_t keep_going = wasm_v128_andnot(is_eq, is_nul);
        if (!wasm_i8x16_all_true(keep_going)) [[unlikely]] {
            const u32 stop_mask = (~static_cast<u32>(wasm_i8x16_bitmask(keep_going))) & 0xFFFFu;
            const std::size_t idx = i + static_cast<std::size_t>(std::countr_zero(stop_mask));
            out_diff = static_cast<int>(a[idx]) - static_cast<int>(b[idx]);
            return true;
        }
        i += 16;
    }
    for (; i < n; ++i) {
        const u8 ca = a[i];
        const u8 cb = b[i];
        if (ca != cb || ca == 0) {
            out_diff = static_cast<int>(ca) - static_cast<int>(cb);
            return true;
        }
    }
    return false;
#else
    const u8* nul = FastMemchrSlice(a, 0, n);
    const std::size_t scan_len = nul ? (static_cast<std::size_t>(nul - a) + 1) : n;
    if (a == b) {
        if (nul != nullptr) {
            out_diff = 0;
            return true;
        }
        return false;
    }
    if (std::memcmp(a, b, scan_len) == 0) {
        if (nul != nullptr) {
            out_diff = 0;
            return true;
        }
        return false;
    }
    for (std::size_t i = 0; i < scan_len; ++i) {
        if (a[i] != b[i]) {
            out_diff = static_cast<int>(a[i]) - static_cast<int>(b[i]);
            return true;
        }
    }
    out_diff = 0;
    return true;
#endif
}

struct PageSpan {
    PAddr page_pa;
    u64 buf_off;
    u16 page_off;
    u16 len;
};

inline bool ValidateAndBoundsRange(const MemoryAccessor& mem, VAddr va, u64 n, u64 perm,
                                   PAddr& out_min_pa, PAddr& out_max_pa, u64& out_page_count) noexcept {
    if (mem.IsFlatMode()) {
        PageSlice s{};
        if (!mem.TranslatePage(va, perm, s) || s.size < n) {
            return false;
        }
        out_min_pa = s.phys_addr & abi::kPteAddrMask;
        out_max_pa = (s.phys_addr + n - 1) & abi::kPteAddrMask;
        out_page_count = 1;
        return true;
    }
    if (va >= abi::kVaSize || n > abi::kVaSize - va) [[unlikely]] {
        return false;
    }
    PAddr min_pa = ~PAddr{0};
    PAddr max_pa = 0;
    u64 pages = 0;
    VAddr cur = va;
    u64 rem = n;
    while (rem > 0) {
        PageSlice s{};
        if (!mem.TranslatePage(cur, perm, s)) [[unlikely]] {
            return false;
        }
        const PAddr page_pa = s.phys_addr & abi::kPteAddrMask;
        if (page_pa < min_pa) min_pa = page_pa;
        if (page_pa > max_pa) max_pa = page_pa;
        const u64 step = s.size < rem ? s.size : rem;
        if (step < abi::kPageSize - (cur & abi::kPageMask) && step < rem) [[unlikely]] {
            return false;
        }
        cur += step;
        rem -= step;
        ++pages;
    }
    out_min_pa = min_pa;
    out_max_pa = max_pa;
    out_page_count = pages;
    return true;
}

inline void CollectPageSpans(const MemoryAccessor& mem, VAddr va, u64 n, u64 perm,
                             PageSpan* out_spans) noexcept {
    VAddr cur = va;
    u64 rem = n;
    u64 buf_off = 0;
    std::size_t idx = 0;
    while (rem > 0) {
        PageSlice s{};
        mem.TranslatePage(cur, perm, s);
        const u64 step = s.size < rem ? s.size : rem;
        out_spans[idx++] = PageSpan{
            s.phys_addr & abi::kPteAddrMask,
            buf_off,
            static_cast<u16>(cur & abi::kPageMask),
            static_cast<u16>(step),
        };
        cur += step;
        rem -= step;
        buf_off += step;
    }
}

inline bool CopyForwardChunked(abi::CpuContext& ctx, MemoryAccessor& mem,
                               VAddr dst, VAddr src, u64 n) noexcept {
    u64 rem = n;
    VAddr cur_dst = dst;
    VAddr cur_src = src;
    while (rem > 0) {
        PageSlice ds{};
        PageSlice ss{};
        if (!mem.TranslatePage(cur_dst, kWritePerm, ds) ||
            !mem.TranslatePage(cur_src, kReadPerm, ss)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        u64 chunk = rem;
        if (ds.size < chunk) chunk = ds.size;
        if (ss.size < chunk) chunk = ss.size;
        CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(chunk));
        cur_dst += chunk;
        cur_src += chunk;
        rem -= chunk;
    }
    return true;
}

inline bool CopyBackwardChunked(abi::CpuContext& ctx, MemoryAccessor& mem,
                                VAddr dst, VAddr src, u64 n) noexcept {
    u64 rem = n;
    while (rem > 0) {
        const VAddr dst_last = dst + rem - 1;
        const VAddr src_last = src + rem - 1;
        const u64 dst_avail = (dst_last & abi::kPageMask) + 1;
        const u64 src_avail = (src_last & abi::kPageMask) + 1;
        u64 chunk = rem;
        if (dst_avail < chunk) chunk = dst_avail;
        if (src_avail < chunk) chunk = src_avail;

        const VAddr dst_va = dst + (rem - chunk);
        const VAddr src_va = src + (rem - chunk);
        PageSlice ds{};
        PageSlice ss{};
        if (!mem.TranslatePage(dst_va, kWritePerm, ds) ||
            !mem.TranslatePage(src_va, kReadPerm, ss) ||
            ds.size < chunk || ss.size < chunk) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(chunk));
        rem -= chunk;
    }
    return true;
}

inline bool CopyViaTempBuffer(abi::CpuContext& ctx, MemoryAccessor& mem,
                              VAddr dst, VAddr src, u64 n) noexcept {
    std::unique_ptr<u8[]> tmp(new (std::nothrow) u8[static_cast<std::size_t>(n)]);
    if (!tmp) [[unlikely]] {
        SignalMemFault(ctx);
        return false;
    }
    u64 rem = n;
    VAddr cur_src = src;
    u64 off = 0;
    while (rem > 0) {
        PageSlice ss{};
        if (!mem.TranslateSpan(cur_src, rem, kReadPerm, ss)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        std::memcpy(tmp.get() + off, ss.data, static_cast<std::size_t>(ss.size));
        cur_src += ss.size;
        off += ss.size;
        rem -= ss.size;
    }
    rem = n;
    VAddr cur_dst = dst;
    off = 0;
    while (rem > 0) {
        PageSlice ds{};
        if (!mem.TranslateSpan(cur_dst, rem, kWritePerm, ds)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        std::memcpy(ds.data, tmp.get() + off, static_cast<std::size_t>(ds.size));
        cur_dst += ds.size;
        off += ds.size;
        rem -= ds.size;
    }
    return true;
}

inline void AnalyzePhysicalOverlap(PageSpan* dst_spans, std::size_t dst_count,
                                   PageSpan* src_spans, std::size_t src_count,
                                   bool& forward_safe, bool& backward_safe,
                                   bool& dst_has_self_alias) noexcept {
    auto by_pa = [](const PageSpan& a, const PageSpan& b) noexcept {
        return a.page_pa < b.page_pa;
    };
    std::sort(dst_spans, dst_spans + dst_count, by_pa);
    std::sort(src_spans, src_spans + src_count, by_pa);

    forward_safe = true;
    backward_safe = true;
    dst_has_self_alias = false;

    for (std::size_t i = 1; i < dst_count; ++i) {
        if (dst_spans[i].page_pa == dst_spans[i - 1].page_pa) {
            dst_has_self_alias = true;
            break;
        }
    }

    std::size_t di = 0;
    std::size_t si = 0;
    while (di < dst_count && si < src_count) {
        const PAddr d_pa = dst_spans[di].page_pa;
        const PAddr s_pa = src_spans[si].page_pa;
        if (d_pa < s_pa) {
            ++di;
            continue;
        }
        if (s_pa < d_pa) {
            ++si;
            continue;
        }

        std::size_t d_end = di + 1;
        while (d_end < dst_count && dst_spans[d_end].page_pa == d_pa) {
            ++d_end;
        }
        std::size_t s_end = si + 1;
        while (s_end < src_count && src_spans[s_end].page_pa == s_pa) {
            ++s_end;
        }

        for (std::size_t a = di; a < d_end; ++a) {
            const PageSpan& d = dst_spans[a];
            const u32 d_hi = static_cast<u32>(d.page_off) + d.len;
            for (std::size_t b = si; b < s_end; ++b) {
                const PageSpan& s = src_spans[b];
                const u32 s_hi = static_cast<u32>(s.page_off) + s.len;
                const u32 lo = d.page_off > s.page_off ? d.page_off : s.page_off;
                const u32 hi = d_hi < s_hi ? d_hi : s_hi;
                if (lo < hi) {
                    const u64 k = d.buf_off + static_cast<u64>(lo - d.page_off);
                    const u64 m = s.buf_off + static_cast<u64>(lo - s.page_off);
                    if (m > k) {
                        forward_safe = false;
                    } else if (m < k) {
                        backward_safe = false;
                    }
                }
            }
        }

        di = d_end;
        si = s_end;
    }
}

}  // namespace

bool HookMemcpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    const VAddr orig_dst = ctx.x[0];
    const VAddr src = ctx.x[1];
    u64 rem = ctx.x[2];
    ctx.x[0] = orig_dst;

    if (rem == 0) {
        return true;
    }

    VAddr cur_dst = orig_dst;
    VAddr cur_src = src;
    while (rem > 0) {
        PageSlice ds{};
        PageSlice ss{};
        if (!mem.TranslateSpan(cur_dst, rem, kWritePerm, ds) ||
            !mem.TranslateSpan(cur_src, rem, kReadPerm, ss)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u64 chunk = ds.size < ss.size ? ds.size : ss.size;
        CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(chunk));
        cur_dst += chunk;
        cur_src += chunk;
        rem -= chunk;
    }
    return true;
}

bool HookMemmove(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    const VAddr dst = ctx.x[0];
    const VAddr src = ctx.x[1];
    const u64 n = ctx.x[2];
    ctx.x[0] = dst;

    if (n == 0) {
        return true;
    }

    // Fast path: entire src and dst reside in single contiguous physical spans
    // (covers all intra-page moves and contiguous heap buffers in one memory.copy).
    PageSlice ds0{};
    PageSlice ss0{};
    if (!mem.TranslateSpan(dst, n, kWritePerm, ds0) ||
        !mem.TranslateSpan(src, n, kReadPerm, ss0)) [[unlikely]] {
        SignalMemFault(ctx);
        return false;
    }
    if (ds0.size >= n && ss0.size >= n) [[likely]] {
        std::memmove(ds0.data, ss0.data, static_cast<std::size_t>(n));
        return true;
    }

    // Multi-page path: validate all pages atomically before mutating memory,
    // and compute physical address bounding boxes to detect aliasing/overlap.
    PAddr dst_min_pa = 0;
    PAddr dst_max_pa = 0;
    PAddr src_min_pa = 0;
    PAddr src_max_pa = 0;
    u64 dst_pages = 0;
    u64 src_pages = 0;
    if (!ValidateAndBoundsRange(mem, dst, n, kWritePerm, dst_min_pa, dst_max_pa, dst_pages) ||
        !ValidateAndBoundsRange(mem, src, n, kReadPerm, src_min_pa, src_max_pa, src_pages)) [[unlikely]] {
        SignalMemFault(ctx);
        return false;
    }

    // Common multi-page case: physical page ranges are completely disjoint.
    if (dst_max_pa < src_min_pa || src_max_pa < dst_min_pa) [[likely]] {
        u64 rem = n;
        VAddr cur_dst = dst;
        VAddr cur_src = src;
        while (rem > 0) {
            PageSlice ds{};
            PageSlice ss{};
            mem.TranslateSpan(cur_dst, rem, kWritePerm, ds);
            mem.TranslateSpan(cur_src, rem, kReadPerm, ss);
            const u64 chunk = ds.size < ss.size ? ds.size : ss.size;
            std::memcpy(ds.data, ss.data, static_cast<std::size_t>(chunk));
            cur_dst += chunk;
            cur_src += chunk;
            rem -= chunk;
        }
        return true;
    }

    // Bounding boxes overlap: analyze exact physical-page dependency graph.
    // Use stack storage for moves spanning <= 64 pages (up to 256 KiB) to avoid heap allocs.
    bool forward_safe = false;
    bool backward_safe = false;
    bool dst_has_self_alias = false;

    if (dst_pages <= kStackPageSpanCap && src_pages <= kStackPageSpanCap) {
        PageSpan dst_buf[kStackPageSpanCap];
        PageSpan src_buf[kStackPageSpanCap];
        CollectPageSpans(mem, dst, n, kWritePerm, dst_buf);
        CollectPageSpans(mem, src, n, kReadPerm, src_buf);
        AnalyzePhysicalOverlap(dst_buf, static_cast<std::size_t>(dst_pages),
                               src_buf, static_cast<std::size_t>(src_pages),
                               forward_safe, backward_safe, dst_has_self_alias);
    } else {
        std::unique_ptr<PageSpan[]> dst_buf(new (std::nothrow) PageSpan[static_cast<std::size_t>(dst_pages)]);
        std::unique_ptr<PageSpan[]> src_buf(new (std::nothrow) PageSpan[static_cast<std::size_t>(src_pages)]);
        if (!dst_buf || !src_buf) [[unlikely]] {
            return CopyViaTempBuffer(ctx, mem, dst, src, n);
        }
        CollectPageSpans(mem, dst, n, kWritePerm, dst_buf.get());
        CollectPageSpans(mem, src, n, kReadPerm, src_buf.get());
        AnalyzePhysicalOverlap(dst_buf.get(), static_cast<std::size_t>(dst_pages),
                               src_buf.get(), static_cast<std::size_t>(src_pages),
                               forward_safe, backward_safe, dst_has_self_alias);
    }

    if (forward_safe) {
        return CopyForwardChunked(ctx, mem, dst, src, n);
    }
    if (backward_safe && !dst_has_self_alias) {
        return CopyBackwardChunked(ctx, mem, dst, src, n);
    }
    return CopyViaTempBuffer(ctx, mem, dst, src, n);
}

bool HookMemset(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    const VAddr orig_dst = ctx.x[0];
    const int ch = static_cast<int>(ctx.x[1] & 0xFFu);
    u64 rem = ctx.x[2];
    ctx.x[0] = orig_dst;

    if (rem == 0) {
        return true;
    }

    VAddr cur = orig_dst;
    while (rem > 0) {
        PageSlice ds{};
        if (!mem.TranslateSpan(cur, rem, kWritePerm, ds)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        std::memset(ds.data, ch, static_cast<std::size_t>(ds.size));
        cur += ds.size;
        rem -= ds.size;
    }
    return true;
}

bool HookMemcmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur_a = ctx.x[0];
    VAddr cur_b = ctx.x[1];
    u64 rem = ctx.x[2];

    if (rem == 0) {
        WriteI32Result(ctx, 0);
        return true;
    }

    while (rem > 0) {
        PageSlice sa{};
        PageSlice sb{};
        if (!mem.TranslatePage(cur_a, kReadPerm, sa) ||
            !mem.TranslatePage(cur_b, kReadPerm, sb)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        u64 chunk = rem;
        if (sa.size < chunk) chunk = sa.size;
        if (sb.size < chunk) chunk = sb.size;
        const int cmp = FastMemcmpSlice(sa.data, sb.data, static_cast<std::size_t>(chunk));
        if (cmp != 0) {
            WriteI32Result(ctx, cmp);
            return true;
        }
        cur_a += chunk;
        cur_b += chunk;
        rem -= chunk;
    }

    WriteI32Result(ctx, 0);
    return true;
}

bool HookStrlen(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur = ctx.x[0];
    u64 len = 0;

    for (;;) {
        PageSlice s{};
        if (!mem.TranslatePage(cur, kReadPerm, s)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u8* nul = FastMemchrSlice(s.data, 0, static_cast<std::size_t>(s.size));
        if (nul != nullptr) {
            len += static_cast<u64>(nul - s.data);
            ctx.x[0] = len;
            return true;
        }
        len += s.size;
        cur += s.size;
    }
}

bool HookStrnlen(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur = ctx.x[0];
    u64 rem = ctx.x[1];
    u64 len = 0;

    while (rem > 0) {
        PageSlice s{};
        if (!mem.TranslatePage(cur, kReadPerm, s)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u64 chunk = s.size < rem ? s.size : rem;
        const u8* nul = FastMemchrSlice(s.data, 0, static_cast<std::size_t>(chunk));
        if (nul != nullptr) {
            len += static_cast<u64>(nul - s.data);
            ctx.x[0] = len;
            return true;
        }
        len += chunk;
        cur += chunk;
        rem -= chunk;
    }

    ctx.x[0] = len;
    return true;
}

bool HookStrcmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur_a = ctx.x[0];
    VAddr cur_b = ctx.x[1];

    for (;;) {
        PageSlice sa{};
        PageSlice sb{};
        if (!mem.TranslatePage(cur_a, kReadPerm, sa) ||
            !mem.TranslatePage(cur_b, kReadPerm, sb)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u64 chunk = sa.size < sb.size ? sa.size : sb.size;
        int diff = 0;
        if (FastStrcmpSlice(sa.data, sb.data, static_cast<std::size_t>(chunk), diff)) {
            WriteI32Result(ctx, diff);
            return true;
        }
        cur_a += chunk;
        cur_b += chunk;
    }
}

bool HookStrncmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur_a = ctx.x[0];
    VAddr cur_b = ctx.x[1];
    u64 rem = ctx.x[2];

    if (rem == 0) {
        WriteI32Result(ctx, 0);
        return true;
    }

    while (rem > 0) {
        PageSlice sa{};
        PageSlice sb{};
        if (!mem.TranslatePage(cur_a, kReadPerm, sa) ||
            !mem.TranslatePage(cur_b, kReadPerm, sb)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        u64 chunk = rem;
        if (sa.size < chunk) chunk = sa.size;
        if (sb.size < chunk) chunk = sb.size;
        int diff = 0;
        if (FastStrcmpSlice(sa.data, sb.data, static_cast<std::size_t>(chunk), diff)) {
            WriteI32Result(ctx, diff);
            return true;
        }
        cur_a += chunk;
        cur_b += chunk;
        rem -= chunk;
    }

    WriteI32Result(ctx, 0);
    return true;
}

bool HookMemchr(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept {
    VAddr cur = ctx.x[0];
    const u8 needle = static_cast<u8>(ctx.x[1] & 0xFFu);
    u64 rem = ctx.x[2];

    while (rem > 0) {
        PageSlice s{};
        if (!mem.TranslatePage(cur, kReadPerm, s)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u64 chunk = s.size < rem ? s.size : rem;
        const u8* hit = FastMemchrSlice(s.data, needle, static_cast<std::size_t>(chunk));
        if (hit != nullptr) {
            ctx.x[0] = cur + static_cast<u64>(hit - s.data);
            return true;
        }
        cur += chunk;
        rem -= chunk;
    }

    ctx.x[0] = 0;
    return true;
}

bool HookStrcpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    const VAddr orig_dst = ctx.x[0];
    VAddr cur_dst = orig_dst;
    VAddr cur_src = ctx.x[1];
    ctx.x[0] = orig_dst;

    for (;;) {
        PageSlice ds{};
        PageSlice ss{};
        if (!mem.TranslatePage(cur_dst, kWritePerm, ds) ||
            !mem.TranslatePage(cur_src, kReadPerm, ss)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        const u64 chunk = ds.size < ss.size ? ds.size : ss.size;
        const u8* nul = FastMemchrSlice(ss.data, 0, static_cast<std::size_t>(chunk));
        if (nul != nullptr) {
            const std::size_t copy_len = static_cast<std::size_t>(nul - ss.data) + 1;
            CopyNonOverlappingOrMove(ds.data, ss.data, copy_len);
            return true;
        }
        CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(chunk));
        cur_dst += chunk;
        cur_src += chunk;
    }
}

bool HookStrncpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    const VAddr orig_dst = ctx.x[0];
    VAddr cur_dst = orig_dst;
    VAddr cur_src = ctx.x[1];
    u64 rem = ctx.x[2];
    ctx.x[0] = orig_dst;

    if (rem == 0) {
        return true;
    }

    // Phase 1: copy bytes up to and including the first NUL or `rem` bytes.
    while (rem > 0) {
        PageSlice ds{};
        PageSlice ss{};
        if (!mem.TranslatePage(cur_dst, kWritePerm, ds) ||
            !mem.TranslatePage(cur_src, kReadPerm, ss)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        u64 chunk = rem;
        if (ds.size < chunk) chunk = ds.size;
        if (ss.size < chunk) chunk = ss.size;

        const u8* nul = FastMemchrSlice(ss.data, 0, static_cast<std::size_t>(chunk));
        if (nul != nullptr) {
            const u64 copy_len = static_cast<u64>(nul - ss.data) + 1;
            CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(copy_len));
            cur_dst += copy_len;
            rem -= copy_len;
            break;
        }
        CopyNonOverlappingOrMove(ds.data, ss.data, static_cast<std::size_t>(chunk));
        cur_dst += chunk;
        cur_src += chunk;
        rem -= chunk;
    }

    // Phase 2: zero-fill remaining destination bytes without touching src.
    while (rem > 0) {
        PageSlice ds{};
        if (!mem.TranslateSpan(cur_dst, rem, kWritePerm, ds)) [[unlikely]] {
            SignalMemFault(ctx);
            return false;
        }
        std::memset(ds.data, 0, static_cast<std::size_t>(ds.size));
        cur_dst += ds.size;
        rem -= ds.size;
    }
    return true;
}

void HookSinf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::sin(ReadF32(ctx, 0)));
}

void HookCosf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::cos(ReadF32(ctx, 0)));
}

void HookTanf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::tan(ReadF32(ctx, 0)));
}

void HookSqrtf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::sqrt(ReadF32(ctx, 0)));
}

void HookPowf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::pow(ReadF32(ctx, 0), ReadF32(ctx, 1)));
}

void HookExpf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::exp(ReadF32(ctx, 0)));
}

void HookLogf(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::log(ReadF32(ctx, 0)));
}

void HookAtan2f(abi::CpuContext& ctx) noexcept {
    WriteF32(ctx, 0, std::atan2(ReadF32(ctx, 0), ReadF32(ctx, 1)));
}

bool DispatchLibc(u32 hook_id, abi::CpuContext& ctx, MemoryAccessor& mem) noexcept {
    switch (hook_id) {
        case kHookLibcMemcpy:  HookMemcpy(ctx, mem);  return true;
        case kHookLibcMemmove: HookMemmove(ctx, mem); return true;
        case kHookLibcMemset:  HookMemset(ctx, mem);  return true;
        case kHookLibcMemcmp:  HookMemcmp(ctx, mem);  return true;
        case kHookLibcStrlen:  HookStrlen(ctx, mem);  return true;
        case kHookLibcStrnlen: HookStrnlen(ctx, mem); return true;
        case kHookLibcStrcmp:  HookStrcmp(ctx, mem);  return true;
        case kHookLibcStrncmp: HookStrncmp(ctx, mem); return true;
        case kHookLibcMemchr:  HookMemchr(ctx, mem);  return true;
        case kHookLibcStrcpy:  HookStrcpy(ctx, mem);  return true;
        case kHookLibcStrncpy: HookStrncpy(ctx, mem); return true;
        case kHookLibmSinf:    HookSinf(ctx);         return true;
        case kHookLibmCosf:    HookCosf(ctx);         return true;
        case kHookLibmTanf:    HookTanf(ctx);         return true;
        case kHookLibmSqrtf:   HookSqrtf(ctx);        return true;
        case kHookLibmPowf:    HookPowf(ctx);         return true;
        case kHookLibmExpf:    HookExpf(ctx);         return true;
        case kHookLibmLogf:    HookLogf(ctx);         return true;
        case kHookLibmAtan2f:  HookAtan2f(ctx);       return true;
        default:
            return false;
    }
}

}  // namespace wasmnx::interpose
