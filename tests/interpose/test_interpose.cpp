#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "common/abi.hpp"
#include "interpose/interpose_registry.hpp"
#include "interpose/libc_hooks.hpp"
#include "interpose/nvn_exports_table.hpp"
#include "runtime/memory.hpp"

using namespace wasmnx;
using namespace wasmnx::interpose;

// Verify compile-time binding compatibility with runtime::GuestMemory without linking wasmnx_runtime.
static_assert(std::is_same_v<decltype(MemoryAccessor::FromGuestMemory(
                                 std::declval<runtime::GuestMemory&>())),
                             MemoryAccessor>);

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL [line " << line << "]: " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) CheckImpl(static_cast<bool>(expr), #expr, __LINE__)

// Compact page-table-backed guest memory fixture for unit testing non-contiguous pages,
// physical aliasing, read-only / inaccessible permissions, and unmapped guard pages.
class TestPageTableMemory {
public:
    static constexpr u64 kNumPhysPages = 256;          // 1 MiB physical RAM
    static constexpr u64 kNumVaPages = 4096;           // 16 MiB VA space for tests
    static constexpr u64 kPermRW = abi::kPteValid | abi::kPteRead | abi::kPteWrite;
    static constexpr u64 kPermRO = abi::kPteValid | abi::kPteRead;
    static constexpr u64 kPermWO = abi::kPteValid | abi::kPteWrite;

    TestPageTableMemory()
        : ram_(kNumPhysPages * abi::kPageSize, 0),
          pt_(kNumVaPages, 0) {}

    MemoryAccessor Accessor() noexcept {
        return MemoryAccessor::FromPageTable(ram_.data(), ram_.size(), pt_.data(), pt_.size());
    }

    void MapPage(VAddr va, u64 phys_page_idx, u64 perm = kPermRW) {
        CHECK((va & abi::kPageMask) == 0);
        const u64 va_idx = va >> abi::kPageShift;
        CHECK(va_idx < pt_.size());
        CHECK(phys_page_idx < kNumPhysPages);
        const PAddr pa = phys_page_idx << abi::kPageShift;
        pt_[va_idx] = (pa & abi::kPteAddrMask) | perm;
    }

    void UnmapPage(VAddr va) {
        const u64 va_idx = va >> abi::kPageShift;
        if (va_idx < pt_.size()) {
            pt_[va_idx] = 0;
        }
    }

    void MapPages(VAddr va_base, const std::vector<u64>& phys_pages, u64 perm = kPermRW) {
        for (std::size_t i = 0; i < phys_pages.size(); ++i) {
            MapPage(va_base + static_cast<VAddr>(i) * abi::kPageSize, phys_pages[i], perm);
        }
    }

    void UnmapPages(VAddr va_base, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            UnmapPage(va_base + static_cast<VAddr>(i) * abi::kPageSize);
        }
    }

    void ClearAll() {
        std::fill(ram_.begin(), ram_.end(), 0);
        std::fill(pt_.begin(), pt_.end(), 0);
    }

    bool WriteHost(VAddr va, const void* src, std::size_t n) {
        const auto* in = static_cast<const u8*>(src);
        auto acc = Accessor();
        for (std::size_t i = 0; i < n; ++i) {
            PageSlice s{};
            if (!acc.TranslatePage(va + i, abi::kPteValid, s)) {
                return false;
            }
            s.data[0] = in[i];
        }
        return true;
    }

    bool ReadHost(VAddr va, void* dst, std::size_t n) const {
        auto* out = static_cast<u8*>(dst);
        auto acc = MemoryAccessor::FromPageTable(const_cast<u8*>(ram_.data()), ram_.size(),
                                                 pt_.data(), pt_.size());
        for (std::size_t i = 0; i < n; ++i) {
            PageSlice s{};
            if (!acc.TranslatePage(va + i, abi::kPteValid, s)) {
                return false;
            }
            out[i] = s.data[0];
        }
        return true;
    }

private:
    std::vector<u8> ram_;
    std::vector<u64> pt_;
};

abi::CpuContext MakeContextWithSentinels() {
    abi::CpuContext ctx{};
    for (u32 i = 19; i <= 30; ++i) {
        ctx.x[i] = 0xCAFE'0000'0000'0000ULL | i;
    }
    ctx.sp = 0x0000'0006'1234'5000ULL;
    ctx.pc = 0x0000'0000'0800'1234ULL;
    ctx.halt_reason = 0;
    return ctx;
}

void VerifyCalleeSavedUntouched(const abi::CpuContext& ctx) {
    for (u32 i = 19; i <= 30; ++i) {
        CHECK(ctx.x[i] == (0xCAFE'0000'0000'0000ULL | i));
    }
    CHECK(ctx.sp == 0x0000'0006'1234'5000ULL);
    CHECK(ctx.pc == 0x0000'0000'0800'1234ULL);
}

f32 ReadV0F32(const abi::CpuContext& ctx) {
    f32 v = 0.0f;
    std::memcpy(&v, ctx.v[0], sizeof(f32));
    return v;
}

void WriteRegF32WithDirtyUpper(abi::CpuContext& ctx, u32 reg, f32 val) {
    std::memset(ctx.v[reg], 0xEE, 16);
    std::memcpy(ctx.v[reg], &val, sizeof(f32));
}

void TestNvnExportsTable() {
    const auto all = AllNvnExports();
    CHECK(all.size() == 535);
    CHECK(all.size() == kNvnExportCount);

    std::set<u32> seen_ids;
    std::set<VAddr> seen_pcs;
    std::vector<std::string_view> blocking_names;
    std::size_t unimplemented_count = 0;

    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto& e = all[i];
        CHECK(e.index == i);
        CHECK(e.name.starts_with("nvn"));
        CHECK(e.synthetic_pc == abi::kInterposeRegionBase + i * 4ULL);
        CHECK(e.arg_count <= kMaxNvnArgs);
        CHECK(e.IntArgCount() <= 8);
        CHECK(e.FloatArgCount() <= 8);
        if (i > 0) {
            CHECK(all[i - 1].name < e.name);
        }

        CHECK(FindNvnExport(e.name) == &kNvnExports[i]);
        CHECK(GetNvnExportById(e.hook_id) == &kNvnExports[i]);
        CHECK(GetNvnExportByIndex(e.index) == &kNvnExports[i]);
        CHECK(GetNvnExportByPc(e.synthetic_pc) == &kNvnExports[i]);
        CHECK(IsNvnHookId(e.hook_id));

        CHECK(seen_ids.insert(e.hook_id).second);
        CHECK(seen_pcs.insert(e.synthetic_pc).second);

        if (e.blocking) {
            blocking_names.push_back(e.name);
        }
        if (!e.implemented) {
            ++unimplemented_count;
        }
    }

    // Verify canonical bootstrap loader ID and slot
    const auto* boot = FindNvnExport("nvnBootstrapLoader");
    CHECK(boot != nullptr);
    CHECK(boot->index == kNvnBootstrapLoaderIndex);
    CHECK(boot->hook_id == abi::kHookNvnBootstrapLoader);
    CHECK(boot->return_type == AbiType::I64);
    CHECK(boot->arg_count == 1);
    CHECK(boot->arg_types[0] == AbiType::I64);
    CHECK(!boot->blocking);
    CHECK(boot->implemented);
    CHECK(GetNvnExportById(abi::kHookNvnBootstrapLoader) == boot);
    CHECK(GetNvnExportById(abi::kHookNvnBase + kNvnBootstrapLoaderIndex) == nullptr);

    // Verify exact set of blocking NVN export functions
    CHECK(blocking_names.size() == 4);
    CHECK(blocking_names[0] == "nvnQueueFinish");
    CHECK(blocking_names[1] == "nvnQueuePresentTexture");
    CHECK(blocking_names[2] == "nvnSyncWait");
    CHECK(blocking_names[3] == "nvnWindowAcquireTexture");
    CHECK(unimplemented_count == 8);

    // Verify specific ABI signatures including F32 arguments/returns and 8-arg functions
    const auto* clear_ds = FindNvnExport("nvnCommandBufferClearDepthStencil");
    CHECK(clear_ds != nullptr);
    CHECK(clear_ds->return_type == AbiType::Void);
    CHECK(clear_ds->arg_count == 5);
    CHECK(clear_ds->arg_types[0] == AbiType::I64);
    CHECK(clear_ds->arg_types[1] == AbiType::F32);
    CHECK(clear_ds->arg_types[2] == AbiType::I32);
    CHECK(clear_ds->arg_types[3] == AbiType::I32);
    CHECK(clear_ds->arg_types[4] == AbiType::I32);
    CHECK(clear_ds->IntArgCount() == 4);
    CHECK(clear_ds->FloatArgCount() == 1);

    const auto* lod_bias = FindNvnExport("nvnSamplerBuilderGetLodBias");
    CHECK(lod_bias != nullptr);
    CHECK(lod_bias->return_type == AbiType::F32);
    CHECK(lod_bias->arg_count == 1);
    CHECK(lod_bias->arg_types[0] == AbiType::I64);

    const auto* poly_offset = FindNvnExport("nvnCommandBufferSetPolygonOffsetClamp");
    CHECK(poly_offset != nullptr);
    CHECK(poly_offset->return_type == AbiType::Void);
    CHECK(poly_offset->arg_count == 4);
    CHECK(poly_offset->IntArgCount() == 1);
    CHECK(poly_offset->FloatArgCount() == 3);

    const auto* copy_tex = FindNvnExport("nvnCommandBufferCopyTextureToTexture");
    CHECK(copy_tex != nullptr);
    CHECK(copy_tex->arg_count == 8);
    CHECK(copy_tex->arg_types[7] == AbiType::I32);

    const auto* multi_draw = FindNvnExport("nvnCommandBufferMultiDrawElementsIndirectCount");
    CHECK(multi_draw != nullptr);
    CHECK(multi_draw->arg_count == 8);
    CHECK(multi_draw->arg_types[0] == AbiType::I64);
    CHECK(multi_draw->arg_types[1] == AbiType::I32);
    CHECK(multi_draw->arg_types[6] == AbiType::I32);
    CHECK(multi_draw->arg_types[7] == AbiType::I64);

    const auto* dbg_marker = FindNvnExport("nvnCommandBufferInsertDebugMarker");
    CHECK(dbg_marker != nullptr);
    CHECK(!dbg_marker->implemented);

    // Negative lookups
    CHECK(FindNvnExport("") == nullptr);
    CHECK(FindNvnExport("nvnNonExistentFunction") == nullptr);
    CHECK(FindNvnExport("nvnBlendStateGetAdvancedMod") == nullptr);
    CHECK(FindNvnExport("nvnWindowSetPresentInterval2") == nullptr);
    CHECK(GetNvnExportById(0) == nullptr);
    CHECK(GetNvnExportById(2) == nullptr);
    CHECK(GetNvnExportById(abi::kHookNvnBase + 535) == nullptr);
    CHECK(GetNvnExportByIndex(535) == nullptr);
    CHECK(GetNvnExportByPc(abi::kInterposeRegionBase - 4) == nullptr);
    CHECK(GetNvnExportByPc(abi::kInterposeRegionBase + 1) == nullptr);
    CHECK(GetNvnExportByPc(abi::kInterposeRegionBase + 535 * 4ULL) == nullptr);

    CHECK(AbiTypeName(AbiType::F64) == "F64");
    CHECK(FormatNvnSignature(*boot) == "nvnBootstrapLoader(I64) -> I64");
}

void TestMemcpy() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    // Zero-length call with invalid pointers must not fault
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0xDEAD'0000;
        ctx.x[1] = 0xBEEF'0000;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcMemcpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0xDEAD'0000);
        VerifyCalleeSavedUntouched(ctx);
    }

    // Contiguous multi-page copy (exercises TranslateSpan coalescing)
    const VAddr kSrcContig = 0x0010'0000;
    const VAddr kDstContig = 0x0020'0000;
    mem.MapPages(kSrcContig, {10, 11, 12, 13});
    mem.MapPages(kDstContig, {20, 21, 22, 23});

    std::vector<u8> pattern(4 * abi::kPageSize);
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<u8>((i * 73 + 19) & 0xFF);
    }
    CHECK(mem.WriteHost(kSrcContig, pattern.data(), pattern.size()));

    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDstContig;
        ctx.x[1] = kSrcContig;
        ctx.x[2] = pattern.size();
        CHECK(DispatchLibc(kHookLibcMemcpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kDstContig);
        VerifyCalleeSavedUntouched(ctx);

        std::vector<u8> got(pattern.size());
        CHECK(mem.ReadHost(kDstContig, got.data(), got.size()));
        CHECK(got == pattern);
    }

    // Non-contiguous shuffled physical pages + unaligned start and length
    const VAddr kSrcFrag = 0x0030'0000;
    const VAddr kDstFrag = 0x0040'0000;
    mem.MapPages(kSrcFrag, {55, 42, 61, 33});
    mem.MapPages(kDstFrag, {78, 64, 90, 71});

    const u64 kUnalignedOffSrc = 13;
    const u64 kUnalignedOffDst = 4093;  // Straddles page boundary after 3 bytes!
    const u64 kUnalignedLen = 11789;
    std::vector<u8> src_bytes(kUnalignedLen);
    for (std::size_t i = 0; i < src_bytes.size(); ++i) {
        src_bytes[i] = static_cast<u8>((i * 131 + 7) & 0xFF);
    }
    CHECK(mem.WriteHost(kSrcFrag + kUnalignedOffSrc, src_bytes.data(), src_bytes.size()));

    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDstFrag + kUnalignedOffDst;
        ctx.x[1] = kSrcFrag + kUnalignedOffSrc;
        ctx.x[2] = kUnalignedLen;
        CHECK(DispatchLibc(kHookLibcMemcpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kDstFrag + kUnalignedOffDst);

        std::vector<u8> got(kUnalignedLen);
        CHECK(mem.ReadHost(kDstFrag + kUnalignedOffDst, got.data(), got.size()));
        CHECK(got == src_bytes);
    }

    // Permission fault: write to read-only page
    const VAddr kRoPage = 0x0050'0000;
    mem.MapPage(kRoPage, 95, TestPageTableMemory::kPermRO);
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kRoPage;
        ctx.x[1] = kSrcContig;
        ctx.x[2] = 64;
        CHECK(!HookMemcpy(ctx, acc));
        CHECK(ctx.halt_reason == static_cast<u32>(abi::HaltReason::MemFault));
    }

    // Permission fault: read from write-only page
    const VAddr kWoPage = 0x0051'0000;
    mem.MapPage(kWoPage, 96, TestPageTableMemory::kPermWO);
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDstContig;
        ctx.x[1] = kWoPage;
        ctx.x[2] = 64;
        CHECK(!HookMemcpy(ctx, acc));
        CHECK(ctx.halt_reason == static_cast<u32>(abi::HaltReason::MemFault));
    }

    // Flat buffer direct mode test
    {
        std::vector<u8> flat(256, 0);
        for (std::size_t i = 0; i < 100; ++i) {
            flat[i] = static_cast<u8>(i ^ 0x5A);
        }
        auto flat_acc = MemoryAccessor::FromFlatBuffer(flat.data(), flat.size(), 0x10000);
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0x10000 + 128;
        ctx.x[1] = 0x10000 + 0;
        ctx.x[2] = 100;
        CHECK(DispatchLibc(kHookLibcMemcpy, ctx, flat_acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(std::memcmp(flat.data(), flat.data() + 128, 100) == 0);
    }
}

void TestMemmove() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    // Zero-length with unmapped pointers
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }

    // 1) Forward & backward overlap across non-contiguous reversed physical pages
    const VAddr kBuf = 0x0010'0000;
    const std::vector<u64> kFragPages = {44, 17, 63, 29};  // 4 non-contiguous pages (16 KiB)
    mem.MapPages(kBuf, kFragPages);

    auto run_overlap_case = [&](u64 dst_off, u64 src_off, u64 len) {
        std::vector<u8> initial(kFragPages.size() * abi::kPageSize);
        for (std::size_t i = 0; i < initial.size(); ++i) {
            initial[i] = static_cast<u8>((i * 53 + 11) & 0xFF);
        }
        CHECK(mem.WriteHost(kBuf, initial.data(), initial.size()));

        std::vector<u8> expected = initial;
        std::memmove(expected.data() + dst_off, expected.data() + src_off, static_cast<std::size_t>(len));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBuf + dst_off;
        ctx.x[1] = kBuf + src_off;
        ctx.x[2] = len;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kBuf + dst_off);
        VerifyCalleeSavedUntouched(ctx);

        std::vector<u8> actual(initial.size());
        CHECK(mem.ReadHost(kBuf, actual.data(), actual.size()));
        CHECK(actual == expected);
    };

    // Single-page overlaps (forward, backward, identical)
    run_overlap_case(17, 3, 2048);
    run_overlap_case(3, 17, 2048);
    run_overlap_case(100, 100, 500);
    // Cross-page backward shift (src < dst < src + len) across non-contiguous pages
    run_overlap_case(777, 37, 11111);
    run_overlap_case(4096, 0, 8192);
    run_overlap_case(4097, 4095, 8192);
    // Cross-page forward shift (dst < src < dst + len) across non-contiguous pages
    run_overlap_case(37, 777, 11111);
    run_overlap_case(0, 4096, 8192);
    run_overlap_case(4095, 4097, 8192);

    // 2) Aliased overlap where VA_alias < VA_orig (opposite VA order to physical overlap!)
    const VAddr kAliasLow = 0x0002'0000;   // Lower VA
    const VAddr kOrigHigh = 0x0060'0000;   // Higher VA
    mem.MapPages(kAliasLow, {80, 85, 82, 88});
    mem.MapPages(kOrigHigh, {80, 85, 82, 88});  // Identical physical backing!

    {
        std::vector<u8> init(4 * abi::kPageSize);
        for (std::size_t i = 0; i < init.size(); ++i) {
            init[i] = static_cast<u8>((i * 29 + 3) & 0xFF);
        }
        CHECK(mem.WriteHost(kOrigHigh, init.data(), init.size()));

        // dst = kAliasLow + 1500 < src = kOrigHigh + 0 in VA space,
        // yet physically dst is AHEAD of src by +1500 bytes (requires BACKWARD copy!).
        const u64 kShift = 1500;
        const u64 kLen = 10500;
        std::vector<u8> expected = init;
        std::memmove(expected.data() + kShift, expected.data(), kLen);

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kAliasLow + kShift;
        ctx.x[1] = kOrigHigh;
        ctx.x[2] = kLen;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kAliasLow + kShift);

        std::vector<u8> actual(init.size());
        CHECK(mem.ReadHost(kOrigHigh, actual.data(), actual.size()));
        CHECK(actual == expected);
    }

    // Reverse alias direction: dst = kOrigHigh > src = kAliasLow + 1500 in VA, physically forward
    {
        std::vector<u8> init(4 * abi::kPageSize);
        for (std::size_t i = 0; i < init.size(); ++i) {
            init[i] = static_cast<u8>((i * 41 + 9) & 0xFF);
        }
        CHECK(mem.WriteHost(kOrigHigh, init.data(), init.size()));

        const u64 kShift = 1500;
        const u64 kLen = 10500;
        std::vector<u8> expected = init;
        std::memmove(expected.data(), expected.data() + kShift, kLen);

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kOrigHigh;
        ctx.x[1] = kAliasLow + kShift;
        ctx.x[2] = kLen;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);

        std::vector<u8> actual(init.size());
        CHECK(mem.ReadHost(kAliasLow, actual.data(), actual.size()));
        CHECK(actual == expected);
    }

    // 3) Cyclic / reversed-page physical aliasing: dst maps [P92, P91, P90], src maps [P90, P91, P92]
    const VAddr kCyclicSrc = 0x0070'0000;
    const VAddr kCyclicDst = 0x0072'0000;
    mem.MapPages(kCyclicSrc, {90, 91, 92});
    mem.MapPages(kCyclicDst, {92, 91, 90});

    {
        const u64 kTotal = 3 * abi::kPageSize;
        std::vector<u8> init_src(kTotal);
        for (std::size_t i = 0; i < kTotal; ++i) {
            init_src[i] = static_cast<u8>((i * 17 + (i >> 12) * 71) & 0xFF);
        }
        CHECK(mem.WriteHost(kCyclicSrc, init_src.data(), kTotal));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kCyclicDst;
        ctx.x[1] = kCyclicSrc;
        ctx.x[2] = kTotal;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);

        // After move, reading kCyclicDst must equal original kCyclicSrc snapshot!
        std::vector<u8> got_dst(kTotal);
        CHECK(mem.ReadHost(kCyclicDst, got_dst.data(), kTotal));
        CHECK(got_dst == init_src);
    }

    // 4) Self-aliased destination: dst maps [P94, P94], src maps [P95, P94]
    const VAddr kSelfSrc = 0x0074'0000;
    const VAddr kSelfDst = 0x0075'0000;
    mem.MapPages(kSelfSrc, {95, 94});
    mem.MapPages(kSelfDst, {94, 94});
    {
        std::vector<u8> p95(abi::kPageSize, 0xAA);
        std::vector<u8> p94(abi::kPageSize, 0x55);
        CHECK(mem.WriteHost(kSelfSrc, p95.data(), p95.size()));
        CHECK(mem.WriteHost(kSelfSrc + abi::kPageSize, p94.data(), p94.size()));

        // Snapshot of src is [0xAA..., 0x55...]. Writing to dst[0..4096) then dst[4096..8192)
        // must leave P94 with 0x55 (NOT 0xAA!).
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kSelfDst;
        ctx.x[1] = kSelfSrc;
        ctx.x[2] = 2 * abi::kPageSize;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);

        std::vector<u8> got_p94(abi::kPageSize);
        CHECK(mem.ReadHost(kSelfDst, got_p94.data(), got_p94.size()));
        CHECK(got_p94 == p94);
    }

    // 5) Large (> 64 pages) non-contiguous overlapping move (exercises heap PageSpan path)
    const VAddr kBigVa = 0x0080'0000;
    std::vector<u64> big_pages;
    for (u64 i = 0; i < 72; ++i) {
        big_pages.push_back(120 + ((i * 19) % 72));  // Permutation of 72 non-contiguous pages
    }
    mem.MapPages(kBigVa, big_pages);
    {
        const u64 kTotal = big_pages.size() * abi::kPageSize;
        std::vector<u8> init(kTotal);
        for (std::size_t i = 0; i < kTotal; ++i) {
            init[i] = static_cast<u8>((i * 13 + (i >> 8)) & 0xFF);
        }
        CHECK(mem.WriteHost(kBigVa, init.data(), kTotal));

        const u64 kShift = 513;
        const u64 kLen = 70 * abi::kPageSize;
        std::vector<u8> expected = init;
        std::memmove(expected.data() + kShift, expected.data(), kLen);

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBigVa + kShift;
        ctx.x[1] = kBigVa;
        ctx.x[2] = kLen;
        CHECK(DispatchLibc(kHookLibcMemmove, ctx, acc));
        CHECK(ctx.halt_reason == 0);

        std::vector<u8> actual(kTotal);
        CHECK(mem.ReadHost(kBigVa, actual.data(), kTotal));
        CHECK(actual == expected);
    }

    // 6) Atomic fault behavior: destination crosses into read-only page 1 -> page 0 untouched!
    const VAddr kFaultSrc = 0x0090'0000;
    const VAddr kFaultDst = 0x0092'0000;
    mem.MapPages(kFaultSrc, {200, 201});
    mem.MapPage(kFaultDst, 202, TestPageTableMemory::kPermRW);
    mem.MapPage(kFaultDst + abi::kPageSize, 203, TestPageTableMemory::kPermRO);
    {
        std::vector<u8> src_fill(2 * abi::kPageSize, 0xCC);
        std::vector<u8> dst_orig(abi::kPageSize, 0x11);
        CHECK(mem.WriteHost(kFaultSrc, src_fill.data(), src_fill.size()));
        CHECK(mem.WriteHost(kFaultDst, dst_orig.data(), dst_orig.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kFaultDst;
        ctx.x[1] = kFaultSrc;
        ctx.x[2] = 2 * abi::kPageSize;
        CHECK(!HookMemmove(ctx, acc));
        CHECK(ctx.halt_reason == static_cast<u32>(abi::HaltReason::MemFault));

        std::vector<u8> dst_after(abi::kPageSize);
        CHECK(mem.ReadHost(kFaultDst, dst_after.data(), dst_after.size()));
        CHECK(dst_after == dst_orig);
    }
}

void TestMemset() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    // Zero-length on null pointer
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0xAA;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcMemset, ctx, acc));
        CHECK(ctx.halt_reason == 0);
    }

    const VAddr kDst = 0x0010'0000;
    mem.MapPages(kDst, {12, 5, 19});  // Non-contiguous 3 pages

    const u64 kOff = 7;
    const u64 kLen = 2 * abi::kPageSize + 100;
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDst + kOff;
        ctx.x[1] = 0x1234'5678'0000'00A5ULL;  // Upper bits must be masked to 0xA5
        ctx.x[2] = kLen;
        CHECK(DispatchLibc(kHookLibcMemset, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kDst + kOff);
        VerifyCalleeSavedUntouched(ctx);

        std::vector<u8> got(3 * abi::kPageSize);
        CHECK(mem.ReadHost(kDst, got.data(), got.size()));
        for (std::size_t i = 0; i < got.size(); ++i) {
            const u8 expect = (i >= kOff && i < kOff + kLen) ? 0xA5 : 0x00;
            if (got[i] != expect) {
                CHECK(got[i] == expect);
                break;
            }
        }
    }

    // Read-only fault
    const VAddr kRo = 0x0020'0000;
    mem.MapPage(kRo, 30, TestPageTableMemory::kPermRO);
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kRo;
        ctx.x[1] = 0xFF;
        ctx.x[2] = 16;
        CHECK(!HookMemset(ctx, acc));
        CHECK(ctx.halt_reason == static_cast<u32>(abi::HaltReason::MemFault));
    }
}

void TestMemcmp() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    // Zero length
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcMemcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }

    const VAddr kA = 0x0010'0000;
    const VAddr kB = 0x0020'0000;
    mem.MapPages(kA, {10, 15});  // 2 pages; page 2 is UNMAPPED guard!
    mem.MapPages(kB, {20, 25});

    std::vector<u8> buf(2 * abi::kPageSize);
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<u8>((i * 37 + 1) & 0xFF);
    }
    CHECK(mem.WriteHost(kA, buf.data(), buf.size()));
    CHECK(mem.WriteHost(kB, buf.data(), buf.size()));

    // Full 2-page equal
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = buf.size();
        CHECK(DispatchLibc(kHookLibcMemcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }

    // Test mismatch at every offset 0..36 (covers SIMD128 32-byte, 16-byte, and scalar tail)
    for (u64 pos = 0; pos <= 36; ++pos) {
        std::vector<u8> b2 = buf;
        b2[pos] = static_cast<u8>(b2[pos] ^ 0x80);
        CHECK(mem.WriteHost(kB, b2.data(), 64));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = 64;
        CHECK(DispatchLibc(kHookLibcMemcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK((ctx.x[0] >> 32) == 0);  // W0 zero-extended to X0
        const i32 got = static_cast<i32>(ctx.x[0]);
        const int expect = static_cast<int>(buf[pos]) - static_cast<int>(b2[pos]);
        CHECK((got < 0 && expect < 0) || (got > 0 && expect > 0));
    }

    // Unsigned byte ordering (0x80 > 0x7F)
    {
        const u8 a_byte = 0x80;
        const u8 b_byte = 0x7F;
        CHECK(mem.WriteHost(kA, &a_byte, 1));
        CHECK(mem.WriteHost(kB, &b_byte, 1));
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = 1;
        CHECK(DispatchLibc(kHookLibcMemcmp, ctx, acc));
        CHECK(static_cast<i32>(ctx.x[0]) > 0);
        CHECK((ctx.x[0] >> 32) == 0);
    }

    // Early mismatch on page 1 must NOT fault even if n extends into unmapped page 2
    {
        CHECK(mem.WriteHost(kA, buf.data(), buf.size()));
        CHECK(mem.WriteHost(kB, buf.data(), buf.size()));
        const u8 diff_byte = static_cast<u8>(buf[buf.size() - 1] ^ 0x01);
        CHECK(mem.WriteHost(kB + buf.size() - 1, &diff_byte, 1));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = buf.size() + abi::kPageSize;  // Reaches into unmapped guard page!
        CHECK(DispatchLibc(kHookLibcMemcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(static_cast<i32>(ctx.x[0]) != 0);
    }
}

void TestStrlenStrnlen() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    const VAddr kBase = 0x0010'0000;
    mem.MapPages(kBase, {30, 12, 45});  // 3 non-contiguous pages; page 3 is UNMAPPED guard!

    // Sweep every string length 0..70 (hits 32-byte SIMD, 16-byte SIMD, and scalar tails)
    for (std::size_t len = 0; len <= 70; ++len) {
        std::vector<u8> s(len + 1, 'X');
        s[len] = '\0';
        CHECK(mem.WriteHost(kBase + 3, s.data(), s.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase + 3;
        CHECK(DispatchLibc(kHookLibcStrlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == len);
    }

    // Multi-page string with NUL at the VERY LAST BYTE (0xFFF) right before unmapped guard page!
    {
        const u64 kTotal = 3 * abi::kPageSize;
        std::vector<u8> big(kTotal, 'A');
        big[kTotal - 1] = '\0';
        CHECK(mem.WriteHost(kBase, big.data(), big.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        CHECK(DispatchLibc(kHookLibcStrlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kTotal - 1);
        VerifyCalleeSavedUntouched(ctx);

        // strnlen with maxlen == kTotal + 500 must also stop at NUL and NOT fault!
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        ctx.x[1] = kTotal + 500;
        CHECK(DispatchLibc(kHookLibcStrnlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kTotal - 1);

        // strnlen with maxlen == kTotal - 10 must stop at maxlen
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        ctx.x[1] = kTotal - 10;
        CHECK(DispatchLibc(kHookLibcStrnlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kTotal - 10);

        // Overwrite final NUL with 'Z': strnlen(base, kTotal) must NOT cross into unmapped page!
        const u8 z = 'Z';
        CHECK(mem.WriteHost(kBase + kTotal - 1, &z, 1));
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        ctx.x[1] = kTotal;
        CHECK(DispatchLibc(kHookLibcStrnlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kTotal);

        // But strlen (unbounded) MUST fault cleanly at the guard page!
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        CHECK(!HookStrlen(ctx, acc));
        CHECK(ctx.halt_reason == static_cast<u32>(abi::HaltReason::MemFault));
    }

    // strnlen with maxlen == 0 on null pointer must not fault
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0;
        CHECK(DispatchLibc(kHookLibcStrnlen, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }
}

void TestStrcmpStrncmp() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    const VAddr kA = 0x0010'0000;
    const VAddr kB = 0x0020'0000;
    mem.MapPages(kA, {10, 14});  // Page 2 is unmapped guard
    mem.MapPages(kB, {20, 24});

    // Strings ending with NUL followed by differing garbage INSIDE the same 16-byte SIMD lane
    {
        const u8 a[32] = {'h','e','l','l','o','\0','A','A','A','A','A','A','A','A','A','A',
                          '1','2','3','4','5','6','7','8','9','0','1','2','3','4','5','6'};
        const u8 b[32] = {'h','e','l','l','o','\0','Z','Z','Z','Z','Z','Z','Z','Z','Z','Z',
                          'x','x','x','x','x','x','x','x','x','x','x','x','x','x','x','x'};
        CHECK(mem.WriteHost(kA, a, sizeof(a)));
        CHECK(mem.WriteHost(kB, b, sizeof(b)));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        CHECK(DispatchLibc(kHookLibcStrcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);

        ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = 32;
        CHECK(DispatchLibc(kHookLibcStrncmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }

    // Mismatch at every offset 0..35
    for (std::size_t pos = 0; pos <= 35; ++pos) {
        std::vector<u8> sa(48, 'm');
        std::vector<u8> sb(48, 'm');
        sa[47] = '\0';
        sb[47] = '\0';
        sa[pos] = 0xFE;
        sb[pos] = 0x02;
        CHECK(mem.WriteHost(kA, sa.data(), sa.size()));
        CHECK(mem.WriteHost(kB, sb.data(), sb.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        CHECK(DispatchLibc(kHookLibcStrcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(static_cast<i32>(ctx.x[0]) == 0xFE - 0x02);
        CHECK((ctx.x[0] >> 32) == 0);

        // Reverse arguments -> negative diff
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kB;
        ctx.x[1] = kA;
        CHECK(DispatchLibc(kHookLibcStrcmp, ctx, acc));
        CHECK(static_cast<i32>(ctx.x[0]) == 0x02 - 0xFE);
        CHECK((ctx.x[0] >> 32) == 0);

        // strncmp stopping strictly before pos -> 0
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB;
        ctx.x[2] = pos;
        CHECK(DispatchLibc(kHookLibcStrncmp, ctx, acc));
        CHECK(ctx.x[0] == 0);
    }

    // Cross-page strings with differing page offsets and NUL right at guard boundary (0xFFF)
    {
        const u64 kLenA = 2 * abi::kPageSize - 1;  // NUL at 0x1FFF (guard page at 0x2000!)
        std::vector<u8> s(kLenA + 1, 'k');
        s[kLenA] = '\0';
        CHECK(mem.WriteHost(kA, s.data(), s.size()));

        // Map 3 pages for B and offset B by +13 so page boundaries never align with A!
        mem.MapPage(kB + 2 * abi::kPageSize, 26);
        CHECK(mem.WriteHost(kB + 13, s.data(), s.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB + 13;
        CHECK(DispatchLibc(kHookLibcStrcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);

        // Now make B longer by 1 char ('!') right where A has NUL at 0x1FFF -> A < B, no fault!
        const u8 tail[2] = {'!', '\0'};
        CHECK(mem.WriteHost(kB + 13 + kLenA, tail, 2));
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kA;
        ctx.x[1] = kB + 13;
        CHECK(DispatchLibc(kHookLibcStrcmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(static_cast<i32>(ctx.x[0]) == -static_cast<i32>('!'));
    }

    // strncmp n == 0 with null pointers must not fault
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcStrncmp, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }
}

void TestMemchr() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    const VAddr kBase = 0x0010'0000;
    mem.MapPages(kBase, {40, 22});  // Page 2 is unmapped guard!

    // n == 0 on null pointer
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0x42;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcMemchr, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }

    // Sweep needle positions 0..70
    for (std::size_t pos = 0; pos <= 70; ++pos) {
        std::vector<u8> buf(80, 0x11);
        buf[pos] = 0xAB;
        CHECK(mem.WriteHost(kBase + 5, buf.data(), buf.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase + 5;
        ctx.x[1] = 0x3AB;  // Upper bits must be ignored
        ctx.x[2] = buf.size();
        CHECK(DispatchLibc(kHookLibcMemchr, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kBase + 5 + pos);
    }

    // Found at exact last byte (0x1FFF) before unmapped guard page even when n > 2 pages!
    {
        const u64 kTwoPages = 2 * abi::kPageSize;
        std::vector<u8> buf(kTwoPages, 0x22);
        buf[kTwoPages - 1] = 0x99;
        CHECK(mem.WriteHost(kBase, buf.data(), buf.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        ctx.x[1] = 0x99;
        ctx.x[2] = kTwoPages + 4096;  // Extends into guard page, but match stops before it!
        CHECK(DispatchLibc(kHookLibcMemchr, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kBase + kTwoPages - 1);

        // Not found within 2 pages -> returns 0
        ctx = MakeContextWithSentinels();
        ctx.x[0] = kBase;
        ctx.x[1] = 0x77;
        ctx.x[2] = kTwoPages;
        CHECK(DispatchLibc(kHookLibcMemchr, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == 0);
    }
}

void TestStrcpyStrncpy() {
    TestPageTableMemory mem;
    auto acc = mem.Accessor();

    const VAddr kSrc = 0x0010'0000;
    const VAddr kDst = 0x0020'0000;
    mem.MapPages(kSrc, {11, 27});      // 2 pages; page 2 is unmapped guard!
    mem.MapPages(kDst, {31, 14, 52});  // 3 pages

    // Cross-page strcpy where src NUL sits at 0x1FFF right before unmapped guard page
    {
        const u64 kStrLen = 2 * abi::kPageSize - 1;
        std::vector<u8> src(kStrLen + 1);
        for (std::size_t i = 0; i < kStrLen; ++i) {
            src[i] = static_cast<u8>('a' + (i % 26));
        }
        src[kStrLen] = '\0';
        CHECK(mem.WriteHost(kSrc, src.data(), src.size()));

        std::vector<u8> sentinel(3 * abi::kPageSize, 0xEE);
        CHECK(mem.WriteHost(kDst, sentinel.data(), sentinel.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDst + 19;
        ctx.x[1] = kSrc;
        CHECK(DispatchLibc(kHookLibcStrcpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kDst + 19);

        std::vector<u8> got(src.size());
        CHECK(mem.ReadHost(kDst + 19, got.data(), got.size()));
        CHECK(got == src);

        // Byte right after copied NUL must remain sentinel 0xEE
        u8 after = 0;
        CHECK(mem.ReadHost(kDst + 19 + src.size(), &after, 1));
        CHECK(after == 0xEE);
    }

    // strncpy: src shorter than n, src ends right before guard page, zero-pads across multiple pages
    {
        const VAddr kSrcShort = kSrc + 2 * abi::kPageSize - 6;  // "hello\0" ending at 0x1FFF!
        const char kHello[] = "hello";
        CHECK(mem.WriteHost(kSrcShort, kHello, 6));

        std::vector<u8> dirty(3 * abi::kPageSize, 0xDD);
        CHECK(mem.WriteHost(kDst, dirty.data(), dirty.size()));

        const u64 kPadN = 9000;
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDst + 5;
        ctx.x[1] = kSrcShort;
        ctx.x[2] = kPadN;
        CHECK(DispatchLibc(kHookLibcStrncpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
        CHECK(ctx.x[0] == kDst + 5);

        std::vector<u8> got(kPadN + 1);
        CHECK(mem.ReadHost(kDst + 5, got.data(), got.size()));
        CHECK(std::memcmp(got.data(), "hello", 5) == 0);
        for (u64 i = 5; i < kPadN; ++i) {
            if (got[i] != 0) {
                CHECK(got[i] == 0);
                break;
            }
        }
        CHECK(got[kPadN] == 0xDD);  // Must not overwrite byte past n
    }

    // strncpy: src longer than n (truncates without appending NUL)
    {
        const char kLong[] = "0123456789ABCDEF";
        CHECK(mem.WriteHost(kSrc, kLong, sizeof(kLong)));
        std::vector<u8> dirty(32, 0xCC);
        CHECK(mem.WriteHost(kDst, dirty.data(), dirty.size()));

        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = kDst;
        ctx.x[1] = kSrc;
        ctx.x[2] = 8;
        CHECK(DispatchLibc(kHookLibcStrncpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);

        std::vector<u8> got(10);
        CHECK(mem.ReadHost(kDst, got.data(), got.size()));
        CHECK(std::memcmp(got.data(), "01234567", 8) == 0);
        CHECK(got[8] == 0xCC);
    }

    // strncpy n == 0 with null pointers must not fault
    {
        auto ctx = MakeContextWithSentinels();
        ctx.x[0] = 0;
        ctx.x[1] = 0;
        ctx.x[2] = 0;
        CHECK(DispatchLibc(kHookLibcStrncpy, ctx, acc));
        CHECK(ctx.halt_reason == 0);
    }
}

void TestLibmHooks() {
    MemoryAccessor dummy_mem{};

    auto check_unary = [&](u32 hook_id, f32 x, f32 expected, f32 tol = 1e-6f) {
        auto ctx = MakeContextWithSentinels();
        WriteRegF32WithDirtyUpper(ctx, 0, x);
        WriteRegF32WithDirtyUpper(ctx, 1, 123.5f);
        u8 v1_before[16];
        std::memcpy(v1_before, ctx.v[1], 16);

        CHECK(DispatchLibc(hook_id, ctx, dummy_mem));
        CHECK(ctx.halt_reason == 0);
        const f32 got = ReadV0F32(ctx);
        CHECK(std::fabs(got - expected) <= tol);
        // Upper 96 bits of V0 must be zeroed per AArch64 scalar S0 write semantics
        for (int b = 4; b < 16; ++b) {
            CHECK(ctx.v[0][b] == 0);
        }
        // V1 must be completely preserved
        CHECK(std::memcmp(ctx.v[1], v1_before, 16) == 0);
        VerifyCalleeSavedUntouched(ctx);
    };

    auto check_binary = [&](u32 hook_id, f32 a, f32 b, f32 expected, f32 tol = 1e-6f) {
        auto ctx = MakeContextWithSentinels();
        WriteRegF32WithDirtyUpper(ctx, 0, a);
        WriteRegF32WithDirtyUpper(ctx, 1, b);
        u8 v1_before[16];
        std::memcpy(v1_before, ctx.v[1], 16);

        CHECK(DispatchLibc(hook_id, ctx, dummy_mem));
        CHECK(ctx.halt_reason == 0);
        const f32 got = ReadV0F32(ctx);
        CHECK(std::fabs(got - expected) <= tol);
        for (int b_idx = 4; b_idx < 16; ++b_idx) {
            CHECK(ctx.v[0][b_idx] == 0);
        }
        CHECK(std::memcmp(ctx.v[1], v1_before, 16) == 0);
        VerifyCalleeSavedUntouched(ctx);
    };

    constexpr f32 kPi = 3.14159265358979323846f;
    check_unary(kHookLibmSinf, 0.0f, 0.0f);
    check_unary(kHookLibmSinf, kPi * 0.5f, 1.0f);
    check_unary(kHookLibmSinf, -kPi * 0.25f, std::sin(-kPi * 0.25f));

    check_unary(kHookLibmCosf, 0.0f, 1.0f);
    check_unary(kHookLibmCosf, kPi, -1.0f);
    check_unary(kHookLibmCosf, 1.2345f, std::cos(1.2345f));

    check_unary(kHookLibmTanf, 0.0f, 0.0f);
    check_unary(kHookLibmTanf, kPi * 0.25f, 1.0f);

    check_unary(kHookLibmSqrtf, 0.0f, 0.0f);
    check_unary(kHookLibmSqrtf, 2.0f, std::sqrt(2.0f));
    check_unary(kHookLibmSqrtf, 144.0f, 12.0f);

    check_binary(kHookLibmPowf, 2.0f, 10.0f, 1024.0f);
    check_binary(kHookLibmPowf, 9.0f, 0.5f, 3.0f);
    check_binary(kHookLibmPowf, 3.5f, -2.0f, std::pow(3.5f, -2.0f));

    check_unary(kHookLibmExpf, 0.0f, 1.0f);
    check_unary(kHookLibmExpf, 1.0f, std::exp(1.0f));
    check_unary(kHookLibmExpf, -2.5f, std::exp(-2.5f));

    check_unary(kHookLibmLogf, 1.0f, 0.0f);
    check_unary(kHookLibmLogf, std::exp(3.0f), 3.0f);

    // atan2f(y, x) argument order check (v[0] = y, v[1] = x)
    check_binary(kHookLibmAtan2f, 1.0f, 1.0f, kPi * 0.25f);
    check_binary(kHookLibmAtan2f, 1.0f, 0.0f, kPi * 0.5f);
    check_binary(kHookLibmAtan2f, 0.0f, -1.0f, kPi);
    check_binary(kHookLibmAtan2f, -1.0f, -1.0f, -3.0f * kPi * 0.25f);
}

void TestInterposeRegistry() {
    CHECK(NvnHookDescriptors().size() == 535);
    CHECK(LibcHookDescriptors().size() == 19);
    CHECK(EglGlesHookDescriptors().size() >= 200);
    CHECK(VulkanHookDescriptors().size() >= 80);
    CHECK(TotalRegisteredHookCount() ==
          NvnHookDescriptors().size() + LibcHookDescriptors().size() +
              EglGlesHookDescriptors().size() + VulkanHookDescriptors().size());

    std::set<u32> all_ids;
    std::set<VAddr> all_pcs;
    auto verify_span = [&](std::span<const HookDescriptor> span) {
        for (const auto& d : span) {
            CHECK(LookupSymbol(d.name) == &d);
            CHECK(LookupByHookId(d.hook_id) == &d);
            CHECK(LookupBySyntheticPc(d.synthetic_pc) == &d);
            CHECK(d.synthetic_pc >= abi::kInterposeRegionBase);
            CHECK(d.synthetic_pc < abi::kInterposeRegionBase + abi::kInterposeRegionSize);
            CHECK((d.synthetic_pc & 3ULL) == 0);
            CHECK(all_ids.insert(d.hook_id).second);
            CHECK(all_pcs.insert(d.synthetic_pc).second);
        }
    };
    verify_span(NvnHookDescriptors());
    verify_span(LibcHookDescriptors());
    verify_span(EglGlesHookDescriptors());
    verify_span(VulkanHookDescriptors());

    // Spot check categories and defaults
    const auto* boot = LookupSymbol("nvnBootstrapLoader");
    CHECK(boot != nullptr);
    CHECK(boot->hook_id == abi::kHookNvnBootstrapLoader);
    CHECK(boot->category == HookCategory::NvnBootstrap);
    CHECK(boot->enabled_by_default);

    const auto* dev_init = LookupSymbol("nvnDeviceInitialize");
    CHECK(dev_init != nullptr);
    CHECK(dev_init->category == HookCategory::NvnProc);
    CHECK(dev_init->enabled_by_default);

    const auto* h_memcpy = LookupSymbol("memcpy");
    CHECK(h_memcpy != nullptr);
    CHECK(h_memcpy->hook_id == kHookLibcMemcpy);
    CHECK(h_memcpy->category == HookCategory::LibcMemory);
    CHECK(h_memcpy->enabled_by_default);

    const auto* h_strlen = LookupSymbol("strlen");
    CHECK(h_strlen != nullptr);
    CHECK(h_strlen->hook_id == kHookLibcStrlen);
    CHECK(h_strlen->category == HookCategory::LibcString);
    CHECK(h_strlen->enabled_by_default);

    const auto* h_atan2f = LookupSymbol("atan2f");
    CHECK(h_atan2f != nullptr);
    CHECK(h_atan2f->hook_id == kHookLibmAtan2f);
    CHECK(h_atan2f->category == HookCategory::LibmMath);
    CHECK(h_atan2f->enabled_by_default);

    const auto* h_egl = LookupSymbol("eglGetProcAddress");
    CHECK(h_egl != nullptr);
    CHECK(h_egl->category == HookCategory::EglGlesShim);
    CHECK(!h_egl->enabled_by_default);
    CHECK(FindEglGlesHookId("eglGetProcAddress").value_or(0) == h_egl->hook_id);
    CHECK(GetEglGlesSymbolName(h_egl->hook_id) == "eglGetProcAddress");

    const auto* h_gl = LookupSymbol("glDrawArrays");
    CHECK(h_gl != nullptr);
    CHECK(h_gl->category == HookCategory::EglGlesShim);
    CHECK(!h_gl->enabled_by_default);
    CHECK(FindEglGlesHookId("glMapBufferRange").has_value());
    CHECK(FindEglGlesHookId("glBlitFramebuffer").has_value());
    CHECK(FindEglGlesHookId("glDrawElementsBaseVertex").has_value());
    CHECK(FindEglGlesHookId("glUniformBlockBinding").has_value());

    const auto* h_vk = LookupSymbol("vkGetInstanceProcAddr");
    CHECK(h_vk != nullptr);
    CHECK(h_vk->category == HookCategory::VulkanShim);
    CHECK(!h_vk->enabled_by_default);
    CHECK(FindVulkanHookId("vkGetInstanceProcAddr").value_or(0) == h_vk->hook_id);
    CHECK(GetVulkanSymbolName(h_vk->hook_id) == "vkGetInstanceProcAddr");
    CHECK(LookupSymbol("vkCreateViSurfaceNN") != nullptr);
    CHECK(LookupSymbol("vkQueuePresentKHR") != nullptr);

    CHECK(IsLikelyEglGlesSymbol("eglGetProcAddress"));
    CHECK(IsLikelyEglGlesSymbol("glDrawElementsBaseVertexEXT"));
    CHECK(IsLikelyEglGlesSymbol("eglCreateImageKHR"));
    CHECK(!IsLikelyEglGlesSymbol("global_state"));
    CHECK(!IsLikelyEglGlesSymbol("memcpy"));
    CHECK(!IsLikelyEglGlesSymbol("nvnDeviceInitialize"));

    CHECK(IsLikelyVulkanSymbol("vkCreateInstance"));
    CHECK(IsLikelyVulkanSymbol("vkCreateViSurfaceNN"));
    CHECK(IsLikelyVulkanSymbol("vkCmdDrawMeshTasksEXT"));
    CHECK(!IsLikelyVulkanSymbol("vk_internal_helper"));
    CHECK(!IsLikelyVulkanSymbol("glDrawArrays"));

    CHECK(LookupSymbol("") == nullptr);
    CHECK(LookupSymbol("malloc") == nullptr);
    CHECK(LookupByHookId(abi::kHookLibcBase + 11) == nullptr);
    CHECK(LookupBySyntheticPc(kInterposeLibcPcBase + 11 * 4ULL) == nullptr);

    CHECK(HookCategoryName(HookCategory::NvnBootstrap) == "NvnBootstrap");
    CHECK(HookCategoryName(HookCategory::EglGlesShim) == "EglGlesShim");
    CHECK(HookCategoryName(HookCategory::VulkanShim) == "VulkanShim");

    // Configurable InterposeRegistry policy behavior
    InterposeRegistry reg;
    CHECK(reg.ResolveSymbol("nvnBootstrapLoader") != nullptr);
    CHECK(reg.ResolveSymbol("memcpy") != nullptr);
    CHECK(reg.ResolveSymbol("sinf") != nullptr);
    CHECK(reg.ResolveSymbol("eglGetProcAddress") == nullptr);  // Disabled by default
    CHECK(reg.ResolveSymbol("vkCreateInstance") == nullptr);   // Disabled by default

    // Enable EGL/GLES and Vulkan shim categories
    reg.SetCategoryEnabled(HookCategory::EglGlesShim, true);
    CHECK(reg.ResolveSymbol("eglGetProcAddress") == h_egl);
    CHECK(reg.ResolveSyntheticPc(h_egl->synthetic_pc) == h_egl);

    reg.SetCategoryEnabled(HookCategory::VulkanShim, true);
    CHECK(reg.ResolveSymbol("vkGetInstanceProcAddr") == h_vk);
    CHECK(reg.ResolveSyntheticPc(h_vk->synthetic_pc) == h_vk);

    // Disable single hook override
    reg.SetHookEnabled(kHookLibcMemcpy, false);
    CHECK(reg.ResolveSymbol("memcpy") == nullptr);
    CHECK(reg.ResolveSymbol("memset") != nullptr);

    std::vector<u8> flat(64, 0);
    auto flat_acc = MemoryAccessor::FromFlatBuffer(flat.data(), flat.size());
    abi::CpuContext ctx{};
    ctx.x[0] = 0;
    ctx.x[1] = 16;
    ctx.x[2] = 8;
    CHECK(!reg.DispatchLibc(kHookLibcMemcpy, ctx, flat_acc));  // Disabled by override!
    CHECK(reg.DispatchLibc(kHookLibcMemset, ctx, flat_acc));   // Still enabled!
    CHECK(!reg.DispatchLibc(abi::kHookNvnBootstrapLoader, ctx, flat_acc));
    CHECK(!reg.DispatchLibc(h_egl->hook_id, ctx, flat_acc));
    CHECK(!reg.DispatchLibc(h_vk->hook_id, ctx, flat_acc));

    reg.ClearHookOverride(kHookLibcMemcpy);
    CHECK(reg.ResolveSymbol("memcpy") == h_memcpy);
    CHECK(reg.DispatchLibc(kHookLibcMemcpy, ctx, flat_acc));
}

}  // namespace

int main() {
    TestNvnExportsTable();
    TestMemcpy();
    TestMemmove();
    TestMemset();
    TestMemcmp();
    TestStrlenStrnlen();
    TestStrcmpStrncmp();
    TestMemchr();
    TestStrcpyStrncpy();
    TestLibmHooks();
    TestInterposeRegistry();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed\n";
        return 1;
    }

#ifdef __wasm_simd128__
    std::cout << "PASS: wasmnx_interpose tests (WASM64 + SIMD128, "
              << TotalRegisteredHookCount() << " hooks verified)\n";
#else
    std::cout << "PASS: wasmnx_interpose tests (native, "
              << TotalRegisteredHookCount() << " hooks verified)\n";
#endif
    return 0;
}
