#include <array>
#include <bit>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/abi.hpp"
#include "common/nso_format.hpp"
#include "runtime/fs/crypto.hpp"
#include "runtime/fs/keystore.hpp"
#include "runtime/fs/nca.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/fs/pfs0.hpp"
#include "runtime/fs/romfs.hpp"
#include "runtime/host_helpers.hpp"
#include "runtime/ipc/ipc_message.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/ldn/virtual_network.hpp"
#include "runtime/services/friend_service.hpp"
#include "runtime/memory.hpp"
#include "runtime/process_loader.hpp"
#include "runtime/services/default_avatar_jpeg.hpp"
#include "runtime/services/icon_resize.hpp"
#include "runtime/services/services.hpp"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <opus.h>
#include <opus_multistream.h>

using namespace wasmnx;
using namespace wasmnx::runtime;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

// Helper to invoke a CMIF/TIPC request over svcSendSyncRequest using thread 0 TLS
bool SendIpc(HorizonKernel& kernel, abi::CpuContext* ctx, Handle session,
             const IpcRequestBuilder& builder, ParsedIpcResponse& out_resp,
             bool is_domain = false, bool is_tipc = false) {
    u8 msg[0x100]{};
    CHECK(builder.Build(msg, sizeof(msg)));
    CHECK(kernel.Memory().WriteBytes(ctx->tpidrro_el0, msg, sizeof(msg)));

    ctx->x[0] = session;
    kernel.DispatchSvc(ctx, 0x21);  // svcSendSyncRequest
    if (ctx->x[0] != 0) return false;

    u8 reply[0x100]{};
    CHECK(kernel.Memory().ReadBytes(ctx->tpidrro_el0, reply, sizeof(reply)));
    return ParsedIpcResponse::Parse(reply, sizeof(reply), is_domain, is_tipc, out_resp);
}

Handle ConnectSm(HorizonKernel& kernel, abi::CpuContext* ctx) {
    VAddr name_va = abi::kHeapRegionBase;
    CHECK(kernel.Memory().WriteBytes(name_va, "sm:", 4));
    ctx->x[1] = name_va;
    kernel.DispatchSvc(ctx, 0x1F);  // svcConnectToNamedPort
    CHECK(ctx->x[0] == 0);
    Handle sm_h = static_cast<Handle>(ctx->x[1]);
    CHECK(sm_h != kInvalidHandle);

    // RegisterClient (cmd 0 with SendPid)
    ParsedIpcResponse resp{};
    IpcRequestBuilder b;
    b.SetCommand(0).SetSendPid(true).Push<u64>(0);
    CHECK(SendIpc(kernel, ctx, sm_h, b, resp));
    CHECK(resp.result.IsSuccess());
    return sm_h;
}

Handle GetService(HorizonKernel& kernel, abi::CpuContext* ctx, Handle sm_h, const char* name, bool use_tipc = false) {
    u8 name8[8]{};
    std::memcpy(name8, name, std::min<std::size_t>(std::strlen(name), 8));
    u64 packed = 0;
    std::memcpy(&packed, name8, 8);

    ParsedIpcResponse resp{};
    IpcRequestBuilder b;
    b.SetCommand(1).SetTipc(use_tipc).Push<u64>(packed);
    CHECK(SendIpc(kernel, ctx, sm_h, b, resp, false, use_tipc));
    CHECK(resp.result.IsSuccess());
    CHECK(resp.move_handles.size() == 1);
    return resp.move_handles[0];
}

// ============================================================================
// Test 1: GuestMemory, PageTable, svcMapMemory aliasing, svcQueryMemory, Excl
// ============================================================================
void TestGuestMemoryAndAliasing() {
    std::printf("[Test 1] GuestMemory + PageTable + Aliasing + QueryMemory + Excl...\n");
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x01009AA000FAA000ULL);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    CHECK(ctx != nullptr);
    CHECK(ctx->tpidrro_el0 == abi::kTlsRegionBase);

    // svcSetHeapSize(4 MiB)
    ctx->x[1] = 0x400000ULL;
    kernel.DispatchSvc(ctx, 0x01);
    CHECK(ctx->x[0] == 0);
    VAddr heap_base = ctx->x[1];
    CHECK(heap_base == abi::kHeapRegionBase);

    // HashBytes notices every change, also paired sign flips, and rejects unmapped memory
    {
        std::vector<u8> bytes(0x2345);
        for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(i * 7);
        const VAddr at = heap_base + 0xFF3;
        CHECK(mem.WriteBytes(at, bytes.data(), bytes.size()));
        u64 before = 0, after = 0;
        CHECK(mem.HashBytes(at, bytes.size(), before));
        CHECK(mem.HashBytes(at, bytes.size(), after) && after == before);
        for (const std::size_t pos : {std::size_t{0}, std::size_t{0x1000}, bytes.size() - 1}) {
            CHECK(mem.Write<u8>(at + pos, static_cast<u8>(bytes[pos] ^ 1)));
            CHECK(mem.HashBytes(at, bytes.size(), after) && after != before);
            CHECK(mem.Write<u8>(at + pos, bytes[pos]));
        }
        for (const std::size_t pos : {std::size_t{0x100C}, std::size_t{0x102C}}) {
            const u8 top = mem.ReadOr<u8>(at + pos + 8, 0);
            CHECK(mem.Write<u8>(at + pos + 8, static_cast<u8>(top ^ 0x80)));
        }
        CHECK(mem.HashBytes(at, bytes.size(), after) && after != before);
        CHECK(!mem.HashBytes(0x10, 0x20, after));
    }

    // svcMapPhysicalMemory fills the gaps of a partly mapped range and keeps existing pages
    auto map_physical = [&](VAddr va, u64 size) {
        ctx->x[0] = va;
        ctx->x[1] = size;
        kernel.DispatchSvc(ctx, 0x2C);
        return ctx->x[0];
    };
    const VAddr phys = abi::kAliasRegionBase + 0x4000'0000ULL;
    CHECK(map_physical(phys + 0x2000, 0x2000) == 0);
    CHECK(mem.Write<u64>(phys + 0x2000, 0x1234));
    CHECK(map_physical(phys, 0x6000) == 0);
    CHECK(mem.ReadOr<u64>(phys + 0x2000) == 0x1234);
    CHECK(mem.Write<u64>(phys, 1) && mem.Write<u64>(phys + 0x5000, 1));
    CHECK(map_physical(phys, 0x6000) == 0);
    CHECK(map_physical(heap_base, 0x1000) == svc_result::kInvalidMemoryRegion.raw);
    // Games reserve 12 GiB of addresses, then map most of the console's memory without touching it all
    VAddr reserved = 0;
    CHECK(mem.FindFreeRange(abi::kAliasRegionBase, abi::kAliasRegionSize, 0x3'0000'0000ULL, 0x200000, reserved)
              .IsSuccess());
    CHECK(map_physical(reserved, 0xC0000000ULL) == 0);
    CHECK(mem.Write<u64>(reserved + 0xBFFFF000ULL, 7) && mem.ReadOr<u64>(reserved + 0xBFFFF000ULL) == 7);
    CHECK(map_physical(reserved + 0xC0000000ULL, 0x40000000ULL) == svc_result::kOutOfMemory.raw);
    CHECK(mem.UnmapPages(reserved, 0xC0000000ULL).IsSuccess());
    // Thread stacks can be mapped from it like from the heap
    const VAddr stack = abi::kStackRegionBase + 0x100000;
    CHECK(mem.MapMemory(stack, phys + 0x2000, 0x1000).IsSuccess());
    CHECK(mem.ReadOr<u64>(stack) == 0x1234);
    CHECK(mem.UnmapMemory(stack, phys + 0x2000, 0x1000).IsSuccess());

    // svcSetThreadActivity + svcGetThreadContext3
    Handle worker_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase + 0x100, 0x55, abi::kStackRegionBase + 0x20000, 44, 1, worker_h)
              .IsSuccess());
    const u32 worker_slot = 1;
    auto thread_svc = [&](u32 svc, u64 x0, u64 x1) {
        ctx->x[0] = x0;
        ctx->x[1] = x1;
        kernel.DispatchSvc(ctx, svc);
        return ctx->x[0];
    };
    CHECK(thread_svc(0x33, heap_base, worker_h) == svc_result::kInvalidState.raw);
    CHECK(thread_svc(0x32, main_h, 1) == svc_result::kBusy.raw);
    CHECK(thread_svc(0x32, worker_h, 1) == 0);
    CHECK(kernel.IsThreadPaused(worker_slot));
    CHECK(thread_svc(0x32, worker_h, 1) == svc_result::kInvalidState.raw);
    CHECK(thread_svc(0x33, heap_base, worker_h) == 0);
    CHECK(mem.ReadOr<u64>(heap_base) == 0x55);
    CHECK(mem.ReadOr<u64>(heap_base + 0xF8) == abi::kStackRegionBase + 0x20000);
    CHECK(mem.ReadOr<u64>(heap_base + 0x100) == abi::kCodeRegionBase + 0x100);
    CHECK(thread_svc(0x32, worker_h, 0) == 0);
    CHECK(!kernel.IsThreadPaused(worker_slot));

    // Cross-page write & read at page boundary (heap_base + 0xFFC)
    const u64 magic = 0xDEADBEEFCAFEBABEULL;
    CHECK(mem.Write<u64>(heap_base + 0xFFC, magic));
    CHECK(mem.ReadOr<u64>(heap_base + 0xFFC) == magic);

    // Check PTE bits in Memory 1 ("pt")
    u64 pte0 = mem.ReadPte(heap_base);
    CHECK((pte0 & (abi::kPteValid | abi::kPteRead | abi::kPteWrite)) == (abi::kPteValid | abi::kPteRead | abi::kPteWrite));
    CHECK((pte0 & abi::kPteExec) == 0);

    // True physical aliasing into AliasRegion via svcMapMemory
    VAddr src_va = heap_base + 0x10000;
    VAddr alias_va = abi::kAliasRegionBase + 0x20000;
    CHECK(mem.Write<u64>(src_va + 0x100, 0x1122334455667788ULL));

    ctx->x[0] = alias_va;
    ctx->x[1] = src_va;
    ctx->x[2] = 0x4000;  // 4 pages
    kernel.DispatchSvc(ctx, 0x04);  // svcMapMemory
    CHECK(ctx->x[0] == 0);

    // Verify exact physical page sharing in Memory 1 ("pt")
    CHECK((mem.ReadPte(alias_va) & abi::kPteAddrMask) == (mem.ReadPte(src_va) & abi::kPteAddrMask));
    // Verify live read through alias sees value written to src
    CHECK(mem.ReadOr<u64>(alias_va + 0x100) == 0x1122334455667788ULL);
    // Write through alias -> immediately visible through src!
    CHECK(mem.Write<u64>(alias_va + 0x100, 0xAABBCCDDEEFF0011ULL));
    CHECK(mem.ReadOr<u64>(src_va + 0x100) == 0xAABBCCDDEEFF0011ULL);

    // svcQueryMemory on alias_va
    VAddr qbuf = heap_base + 0x2000;
    ctx->x[0] = qbuf;
    ctx->x[2] = alias_va + 0x500;
    kernel.DispatchSvc(ctx, 0x06);  // svcQueryMemory
    CHECK(ctx->x[0] == 0);
    CHECK(ctx->x[1] == 0);  // PageInfo = 0
    MemoryInfo mi{};
    CHECK(mem.Read(qbuf, mi));
    CHECK(mi.base_address == alias_va);
    CHECK(mi.size == 0x4000);
    CHECK(mi.state == static_cast<u32>(MemoryState::Alias));
    CHECK(mi.permission == static_cast<u32>(MemoryPermission::ReadWrite));

    // svcUnmapMemory restores src cleanly
    ctx->x[0] = alias_va;
    ctx->x[1] = src_va;
    ctx->x[2] = 0x4000;
    kernel.DispatchSvc(ctx, 0x05);  // svcUnmapMemory
    CHECK(ctx->x[0] == 0);
    CHECK(mem.ReadPte(alias_va) == 0);
    CHECK(mem.ReadOr<u64>(src_va + 0x100) == 0xAABBCCDDEEFF0011ULL);

    // svcQueryMemory on Free gap & Inaccessible (> 32 GiB)
    ctx->x[0] = qbuf;
    ctx->x[2] = alias_va;
    kernel.DispatchSvc(ctx, 0x06);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.Read(qbuf, mi));
    CHECK(mi.state == static_cast<u32>(MemoryState::Free));

    ctx->x[0] = qbuf;
    ctx->x[2] = abi::kVaSize + 0x1000;
    kernel.DispatchSvc(ctx, 0x06);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.Read(qbuf, mi));
    CHECK(mi.state == static_cast<u32>(MemoryState::Inaccessible));

    // StackRegion aliasing (standard Horizon svcMapMemory for thread stacks: locks & unmaps src)
    VAddr stack_src = heap_base + 0x30000;
    VAddr stack_dst = abi::kStackRegionBase + 0x40000;
    CHECK(mem.Write<u32>(stack_src, 0xCAFE1234u));
    ctx->x[0] = stack_dst;
    ctx->x[1] = stack_src;
    ctx->x[2] = 0x2000;
    kernel.DispatchSvc(ctx, 0x04);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.ReadOr<u32>(stack_dst) == 0xCAFE1234u);
    CHECK(mem.Write<u32>(stack_dst, 0x99887766u));
    // Source is locked & Permission::None while aliased into Stack
    ctx->x[0] = qbuf;
    ctx->x[2] = stack_src;
    kernel.DispatchSvc(ctx, 0x06);
    CHECK(mem.Read(qbuf, mi));
    CHECK((mi.attribute & static_cast<u32>(MemoryAttribute::Locked)) != 0);
    CHECK(mi.permission == static_cast<u32>(MemoryPermission::None));
    // Unmap restores source with new value!
    ctx->x[0] = stack_dst;
    ctx->x[1] = stack_src;
    ctx->x[2] = 0x2000;
    kernel.DispatchSvc(ctx, 0x05);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.ReadOr<u32>(stack_src) == 0x99887766u);

    // 36-bit ASLR/AliasCode stack aliasing (SDK 1.x-3.x titles such as Cave Story+)
    VAddr aslr_dst = abi::kCodeRegionBase + 0x20000000ULL;
    ctx->x[0] = aslr_dst;
    ctx->x[1] = stack_src;
    ctx->x[2] = 0x2000;
    kernel.DispatchSvc(ctx, 0x04);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.ReadOr<u32>(aslr_dst) == 0x99887766u);
    CHECK(mem.Write<u32>(aslr_dst, 0x11223344u));
    ctx->x[0] = aslr_dst;
    ctx->x[1] = stack_src;
    ctx->x[2] = 0x2000;
    kernel.DispatchSvc(ctx, 0x05);
    CHECK(ctx->x[0] == 0);
    CHECK(mem.ReadOr<u32>(stack_src) == 0x11223344u);

    // Exclusive monitor (LDXR / STXR)
    VAddr atom_va = heap_base + 0x5000;
    CHECK(mem.Write<u32>(atom_va, 10));
    u64 old = mem.ExclRead(ctx, atom_va, 4);
    CHECK(old == 10);
    CHECK(mem.ExclWrite(ctx, atom_va, 11, 4) == 0);  // succeeds
    CHECK(mem.ReadOr<u32>(atom_va) == 11);
    // Contended write fails
    CHECK(mem.ExclRead(ctx, atom_va, 4) == 11);
    CHECK(mem.Write<u32>(atom_va, 99));  // concurrent writer
    CHECK(mem.ExclWrite(ctx, atom_va, 12, 4) == 1);  // fails!
    CHECK(mem.ReadOr<u32>(atom_va) == 99);

    std::printf("  PASS\n");
}

// ============================================================================
// Test 2: HostHelpers (Dynarmic FP, CRC32, AES, SHA256, DC ZVA)
// ============================================================================
void TestHostHelpers() {
    std::printf("[Test 2] HostHelpers (FpHelper, VecHelper, DataCacheOp)...\n");
    GuestMemory mem(16ULL * 1024 * 1024);
    abi::CpuContext ctx{};

    // CRC32W ISO & Castagnoli
    u64 c_iso = FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::Crc32W), 0xFFFFFFFFu, 0x34333231u, 0);
    u64 c_c   = FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::Crc32CW), 0xFFFFFFFFu, 0x34333231u, 0);
    CHECK(c_iso != 0 && c_c != 0 && c_iso != c_c);

    // F32 <-> F16
    u32 f32_one_half = std::bit_cast<u32>(1.5f);
    u64 f16_val = FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::F32ToF16), f32_one_half, 0, 0);
    CHECK(f16_val == 0x3E00u);
    u64 roundtrip = FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::F16ToF32), f16_val, 0, 0);
    CHECK(roundtrip == f32_one_half);

    // F32MulAdd: 2.0 + 3.0 * 4.0 = 14.0
    u64 fma = FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::F32MulAdd),
                       std::bit_cast<u32>(2.0f), std::bit_cast<u32>(3.0f), std::bit_cast<u32>(4.0f));
    CHECK(std::bit_cast<f32>(static_cast<u32>(fma)) == 14.0f);

    // F32Compare
    CHECK(FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::F32Compare),
                   std::bit_cast<u32>(1.0f), std::bit_cast<u32>(2.0f), 0) == 0x80000000u);  // LT
    CHECK(FpHelper(&ctx, static_cast<u32>(abi::FpHelperOp::F32Compare),
                   std::bit_cast<u32>(2.0f), std::bit_cast<u32>(2.0f), 0) == 0x60000000u);  // EQ

    using VecOp = abi::VecHelperOp;
    const auto vec = [&](VecOp op, std::array<u8, 16> n, std::array<u8, 16> m, u32 element_bytes) {
        std::memcpy(ctx.v[1], n.data(), 16);
        std::memcpy(ctx.v[2], m.data(), 16);
        VecHelper(&ctx, static_cast<u32>(op), 0, 1, 2, element_bytes);
        std::array<u8, 16> out;
        std::memcpy(out.data(), ctx.v[0], 16);
        return out;
    };
    const auto lanes32 = [](u32 a, u32 b, u32 c, u32 d) { return std::bit_cast<std::array<u8, 16>>(std::array{a, b, c, d}); };

    // First round of the FIPS-197 appendix B example, up to the round key
    const std::array<u8, 16> state{0x19, 0x3D, 0xE3, 0xBE, 0xA0, 0xF4, 0xE2, 0x2B, 0x9A, 0xC6, 0x8D, 0x2A, 0xE9, 0xF8, 0x48, 0x08};
    const std::array<u8, 16> shifted{0xD4, 0xBF, 0x5D, 0x30, 0xE0, 0xB4, 0x52, 0xAE, 0xB8, 0x41, 0x11, 0xF1, 0x1E, 0x27, 0x98, 0xE5};
    const std::array<u8, 16> mixed{0x04, 0x66, 0x81, 0xE5, 0xE0, 0xCB, 0x19, 0x9A, 0x48, 0xF8, 0xD3, 0x7A, 0x28, 0x06, 0x26, 0x4C};
    CHECK(vec(VecOp::AesEncryptRound, state, {}, 0) == shifted);
    CHECK(vec(VecOp::AesMixColumns, shifted, {}, 0) == mixed);
    CHECK(vec(VecOp::AesInvMixColumns, mixed, {}, 0) == shifted);
    CHECK(vec(VecOp::AesDecryptRound, shifted, {}, 0) == state);

    // Shift counts are signed bytes, right shifts round and results saturate where the name says so
    CHECK(vec(VecOp::RoundingShiftLeftSigned, lanes32(5, 0xFFFFFFFBu, 1, 0x7FFFFFFF), lanes32(0xFF, 0xFF, 4, 0xE0), 4) ==
          lanes32(3, 0xFFFFFFFEu, 16, 0));
    CHECK(vec(VecOp::AccumulateUnsigned, lanes32(3, 1, 0xFFFFFFFFu, 7), lanes32(0xFFFFFFFFu, 0x7FFFFFFF, 0, 0), 4) ==
          lanes32(2, 0x7FFFFFFF, 0x7FFFFFFF, 7));
    CHECK(vec(VecOp::DoublingMultiplyLong, lanes32(0x80000000u, 3, 0, 0), lanes32(0x80000000u, 0xFFFFFFFFu, 0, 0), 4) ==
          lanes32(0xFFFFFFFFu, 0x7FFFFFFF, 0xFFFFFFFAu, 0xFFFFFFFFu));

    // DC ZVA zeroes 64 bytes
    CHECK(mem.MapPages(abi::kHeapRegionBase, 0x1000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
    u8 ones[64];
    std::memset(ones, 0xFF, 64);
    CHECK(mem.WriteBytes(abi::kHeapRegionBase + 64, ones, 64));
    DataCacheOp(mem, &ctx, abi::kHeapRegionBase + 75, 0);
    u8 verify[64];
    CHECK(mem.ReadBytes(abi::kHeapRegionBase + 64, verify, 64));
    for (u8 b : verify) CHECK(b == 0);

    std::printf("  PASS\n");
}

// ============================================================================
// Test 3 & 4: Kernel SVCs + Full Horizon Services CMIF / Domain / TIPC Roundtrip
// ============================================================================
void TestKernelAndServices() {
    std::printf("[Test 3] Horizon Kernel SVCs & Full CMIF/Domain/TIPC Services Roundtrip...\n");
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x01009AA000FAA000ULL);
    HorizonServices services(kernel);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0x1234, abi::kStackRegionBase + 0x20000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);

    // Allocate 4 MiB heap for IPC buffers & scratch
    ctx->x[1] = 0x400000ULL;
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize
    CHECK(ctx->x[0] == 0);
    VAddr scratch = abi::kHeapRegionBase + 0x10000;

    // Test svcGetInfo (ProgramId, HeapRegion, AliasRegion, StackRegion, CoreMask, RandomEntropy)
    auto get_info = [&](u32 type, u64 sub = 0) -> u64 {
        ctx->x[1] = type;
        ctx->x[2] = kCurrentProcessHandle;
        ctx->x[3] = sub;
        kernel.DispatchSvc(ctx, 0x29);
        CHECK(ctx->x[0] == 0);
        return ctx->x[1];
    };
    CHECK(get_info(0) == 0x7);  // CoreMask
    CHECK(get_info(2) == abi::kAliasRegionBase);
    CHECK(get_info(3) == abi::kAliasRegionSize);
    CHECK(get_info(4) == abi::kHeapRegionBase);
    CHECK(get_info(5) == abi::kHeapRegionSize);
    CHECK(get_info(12) == abi::kCodeRegionBase);
    CHECK(get_info(14) == abi::kStackRegionBase);
    CHECK(get_info(18) == 0x01009AA000FAA000ULL);  // ProgramId
    CHECK(get_info(11, 0) != get_info(11, 1));     // RandomEntropy

    // Test CreateThread, GetThreadId, SetThreadPriority, GetThreadCoreMask
    ctx->x[1] = abi::kCodeRegionBase + 0x100;
    ctx->x[2] = 0x5555;
    ctx->x[3] = abi::kStackRegionBase + 0x40000;
    ctx->x[4] = 32;
    ctx->x[5] = 1;
    kernel.DispatchSvc(ctx, 0x08);  // svcCreateThread
    CHECK(ctx->x[0] == 0);
    Handle worker_h = static_cast<Handle>(ctx->x[1]);
    CHECK(worker_h != kInvalidHandle);

    ctx->x[1] = worker_h;
    kernel.DispatchSvc(ctx, 0x0C);  // svcGetThreadPriority
    CHECK(ctx->x[0] == 0 && ctx->x[1] == 32);

    ctx->x[0] = worker_h;
    ctx->x[1] = 28;
    kernel.DispatchSvc(ctx, 0x0D);  // svcSetThreadPriority
    CHECK(ctx->x[0] == 0);
    ctx->x[1] = worker_h;
    kernel.DispatchSvc(ctx, 0x0C);
    CHECK(ctx->x[1] == 28);

    ctx->x[2] = worker_h;
    kernel.DispatchSvc(ctx, 0x0E);  // svcGetThreadCoreMask
    CHECK(ctx->x[0] == 0 && ctx->x[1] == 1 && ctx->x[2] == 0x7);

    // OutputDebugString
    CHECK(mem.WriteBytes(scratch, "hello-wasmnx", 12));
    ctx->x[0] = scratch;
    ctx->x[1] = 12;
    kernel.DispatchSvc(ctx, 0x27);
    CHECK(ctx->x[0] == 0);
    CHECK(!kernel.Logs().empty() && kernel.Logs().back() == "hello-wasmnx");

    // CreateTransferMemory + QueryMemory + CloseHandle (unlocks region)
    VAddr tmem_va = abi::kHeapRegionBase + 0x80000;
    ctx->x[1] = tmem_va;
    ctx->x[2] = 0x10000;
    ctx->x[3] = static_cast<u32>(MemoryPermission::Read);
    kernel.DispatchSvc(ctx, 0x15);  // svcCreateTransferMemory
    CHECK(ctx->x[0] == 0);
    Handle tmem_h = static_cast<Handle>(ctx->x[1]);
    CHECK(tmem_h != kInvalidHandle);
    MemoryInfo tmi{};
    u32 tpi = 0;
    CHECK(mem.QueryMemory(tmem_va, tmi, tpi).IsSuccess());
    CHECK(tmi.state == static_cast<u32>(MemoryState::Transfered));
    CHECK(tmi.permission == static_cast<u32>(MemoryPermission::Read));
    ctx->x[0] = tmem_h;
    kernel.DispatchSvc(ctx, 0x16);  // svcCloseHandle
    CHECK(ctx->x[0] == 0);
    CHECK(mem.QueryMemory(tmem_va, tmi, tpi).IsSuccess());
    CHECK(tmi.state == static_cast<u32>(MemoryState::Normal));
    CHECK(tmi.permission == static_cast<u32>(MemoryPermission::ReadWrite));

    // ArbitrateLock / ArbitrateUnlock + CancelSynchronization
    VAddr mtx_va = scratch + 0x100;
    CHECK(mem.Write<u32>(mtx_va, main_h));
    ctx->x[0] = main_h;
    ctx->x[1] = mtx_va;
    ctx->x[2] = main_h;
    kernel.DispatchSvc(ctx, 0x1A);  // ArbitrateLock (not wait-masked -> immediate success)
    CHECK(ctx->x[0] == 0);
    ctx->x[0] = mtx_va;
    kernel.DispatchSvc(ctx, 0x1B);  // ArbitrateUnlock -> clears mutex word to 0
    CHECK(ctx->x[0] == 0 && mem.ReadOr<u32>(mtx_va) == 0);

    // Connect to sm:
    Handle sm_h = ConnectSm(kernel, ctx);

    // 1. set (test TIPC on sm: too!) and verify privileged services (vi:m, set:sys, appletAE) are gated off in Application profile
    Handle set_h = GetService(kernel, ctx, sm_h, "set", true);
    {
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess());
        u64 lang = 0;
        CHECK(resp.ReadOut(0, lang));
        CHECK(std::memcmp(&lang, "en-US", 5) == 0);
    }
    // Privileged non-application services should NOT be registered in default Application profile
    {
        ParsedIpcResponse resp{};
        u64 svc_name = 0;
        std::memcpy(&svc_name, "vi:m", 4);
        CHECK(SendIpc(kernel, ctx, sm_h, IpcRequestBuilder().SetCommand(1).Push<u64>(svc_name), resp));
        CHECK(resp.result.IsFailure());
        svc_name = 0;
        std::memcpy(&svc_name, "set:sys", 7);
        CHECK(SendIpc(kernel, ctx, sm_h, IpcRequestBuilder().SetCommand(1).Push<u64>(svc_name), resp));
        CHECK(resp.result.IsFailure());
    }

    // 2. time:u -> GetStandardUserSystemClock -> GetCurrentTime & GetTimeZoneService -> ToCalendarTimeWithMyRule
    Handle time_h = GetService(kernel, ctx, sm_h, "time:u");
    {
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, time_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle clk_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, clk_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess());
        i64 posix_now = 0;
        CHECK(resp.ReadOut(0, posix_now));
        CHECK(posix_now > 1700000000LL);

        CHECK(SendIpc(kernel, ctx, time_h, IpcRequestBuilder().SetCommand(3), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle tz_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, tz_h, IpcRequestBuilder().SetCommand(101).Push<i64>(1704067200LL), resp));  // 2024-01-01 00:00:00 UTC
        CHECK(resp.result.IsSuccess());
        i16 year = 0;
        CHECK(resp.ReadOut(0, year));
        CHECK(year == 2024);
    }

    // 3. am (appletOE -> OpenApplicationProxy -> CommonStateGetter + WindowController + ApplicationFunctions)
    Handle am_h = GetService(kernel, ctx, sm_h, "appletOE");
    {
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, am_h,
                      IpcRequestBuilder().SetCommand(0).SetSendPid(true).AddCopyHandle(kCurrentProcessHandle).Push<u64>(0),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle proxy_h = resp.move_handles[0];

        // CommonStateGetter (cmd 0)
        CHECK(SendIpc(kernel, ctx, proxy_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle csg_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(9), resp));  // GetCurrentFocusState
        u8 focus = 0;
        CHECK(resp.ReadOut(0, focus) && focus == 1);
        // Verify initial ChangeIntoForeground (1), FocusStateChanged (15), and StartupLogoDisappeared (95)
        u32 msg = 0;
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, msg) && msg == 0x01u);
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, msg) && msg == 0x0Fu);
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(130), resp));  // EnableStartupLogoDisappearedMessage
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, msg) && msg == 95u);

        // Verify TIPC sm: GetService error always includes 1 null move handle so Result sits at word 4
        {
            u8 tipc_buf[0x40]{};
            u32 w0 = 17u;  // TipcMethodIdOffset (16) + cmd 1 (GetService)
            u32 w1 = 2u;   // 2 data words (8-byte service name)
            std::memcpy(tipc_buf + 0, &w0, 4);
            std::memcpy(tipc_buf + 4, &w1, 4);
            std::memcpy(tipc_buf + 8, "vi:m", 4);
            CHECK(mem.WriteBytes(ctx->tpidrro_el0, tipc_buf, sizeof(tipc_buf)));
            ctx->x[0] = sm_h;
            kernel.DispatchSvc(ctx, 0x21);
            CHECK(ctx->x[0] == 0);
            u8 reply[0x20]{};
            CHECK(mem.ReadBytes(ctx->tpidrro_el0, reply, sizeof(reply)));
            u32 rw1 = 0, rspec = 0, rhandle = 0xFFFFFFFFu, rres = 0;
            std::memcpy(&rw1, reply + 4, 4);
            std::memcpy(&rspec, reply + 8, 4);
            std::memcpy(&rhandle, reply + 12, 4);
            std::memcpy(&rres, reply + 16, 4);
            CHECK((rw1 & (1u << 31)) != 0);
            CHECK(((rspec >> 5) & 0xFu) == 1u);
            CHECK(rhandle == 0u);
            CHECK(rres == sm_result::kNotAllowed.raw);
        }

        // ApplicationFunctions (cmd 20) -> PopLaunchParameter(2 = PreselectedUser) -> IStorage -> Open -> Read AccountPreselectedUser
        CHECK(SendIpc(kernel, ctx, proxy_h, IpcRequestBuilder().SetCommand(20), resp));
        Handle appfn_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, appfn_h, IpcRequestBuilder().SetCommand(1).Push<u32>(2), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle st_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, st_h, IpcRequestBuilder().SetCommand(0), resp));
        Handle acc_h = resp.move_handles[0];
        VAddr lp_buf = scratch + 0x2000;
        CHECK(SendIpc(kernel, ctx, acc_h,
                      IpcRequestBuilder().SetCommand(11).Push<i64>(0).AddRecvBuffer(lp_buf, 0x88), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<u32>(lp_buf) == 0xC79497CAu);  // AccountPreselectedUser magic!
    }

    // 4. hid -> CreateAppletResource -> GetSharedMemoryHandle -> MapSharedMemory -> live button injection!
    Handle hid_h = GetService(kernel, ctx, sm_h, "hid");
    {
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, hid_h,
                      IpcRequestBuilder().SetCommand(0).SetSendPid(true).Push<u64>(0x80), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle res_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, res_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        Handle shmem_h = resp.copy_handles[0];

        // Map HID SharedMemory at AliasRegionBase + 0x100000
        VAddr hid_va = abi::kAliasRegionBase + 0x100000;
        ctx->x[0] = shmem_h;
        ctx->x[1] = hid_va;
        ctx->x[2] = 0x40000;
        ctx->x[3] = static_cast<u32>(MemoryPermission::Read);
        kernel.DispatchSvc(ctx, 0x13);  // svcMapSharedMemory
        CHECK(ctx->x[0] == 0);

        // Inject Player 1 Button A (0x1) + Right Stick X = 12345
        services.SetPadInput(0, HidPadInput{0x1ULL, 5000, -5000, 12345, 0});
        // Read Player 1 FullKey ring tail & current entry directly from mapped guest VA!
        u64 npad0_ring = hid_va + 0x9A00 + 0x28;
        u64 tail = mem.ReadOr<u64>(npad0_ring + 0x10);
        u64 entry_va = npad0_ring + 0x20 + tail * 0x30;
        CHECK(mem.ReadOr<u64>(entry_va + 0x10) == 0x1ULL);      // buttons == A
        CHECK(mem.ReadOr<i32>(entry_va + 0x18) == 5000);        // lstick_x
        CHECK(mem.ReadOr<i32>(entry_va + 0x20) == 12345);       // rstick_x
    }

    // 5. vi:u -> GetDisplayService -> OpenDisplay -> OpenLayer -> GetDisplayVsyncEvent -> IHOSBinderDriver Parcel roundtrip
    Handle viu_h = GetService(kernel, ctx, sm_h, "vi:u");
    {
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, viu_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0), resp));
        Handle disp_svc = resp.move_handles[0];

        // OpenDefaultDisplay (1011)
        CHECK(SendIpc(kernel, ctx, disp_svc, IpcRequestBuilder().SetCommand(1011), resp));
        u64 disp_id = 0;
        CHECK(resp.ReadOut(0, disp_id) && disp_id == 1);

        // OpenLayer (2020) -> Android NativeWindow Parcel containing "dispdrv"
        VAddr parcel_va = scratch + 0x3000;
        CHECK(SendIpc(kernel, ctx, disp_svc,
                      IpcRequestBuilder().SetCommand(2020).AddRecvBuffer(parcel_va, 0x100), resp));
        u64 parcel_sz = 0;
        CHECK(resp.ReadOut(0, parcel_sz) && parcel_sz >= 0x38);
        char drv_name[8]{};
        CHECK(mem.ReadBytes(parcel_va + 0x10 + 0x18, drv_name, 8));
        CHECK(std::strcmp(drv_name, "dispdrv") == 0);

        // GetDisplayVsyncEvent (5202) -> WaitSynchronization returns immediately!
        CHECK(SendIpc(kernel, ctx, disp_svc, IpcRequestBuilder().SetCommand(5202).Push<u64>(disp_id), resp));
        CHECK(resp.copy_handles.size() == 1);
        Handle vsync_h = resp.copy_handles[0];
        CHECK(mem.Write<Handle>(scratch + 0x3200, vsync_h));
        ctx->x[1] = scratch + 0x3200;
        ctx->x[2] = 1;
        ctx->x[3] = 0;
        kernel.DispatchSvc(ctx, 0x18);  // svcWaitSynchronization
        CHECK(ctx->x[0] == 0 && ctx->x[1] == 0);

        // GetRelayService (100) -> IHOSBinderDriver -> CONNECT (10) + DEQUEUE_BUFFER (3) + QUEUE_BUFFER (7)
        CHECK(SendIpc(kernel, ctx, disp_svc, IpcRequestBuilder().SetCommand(100), resp));
        Handle binder_h = resp.move_handles[0];

        // Build minimal Android Parcel input for CONNECT (code=10)
        VAddr in_p = scratch + 0x3400;
        VAddr out_p = scratch + 0x3600;
        u32 connect_parcel[12]{};
        connect_parcel[0] = 0x20;  // payload_size
        connect_parcel[1] = 0x10;  // payload_offset
        connect_parcel[2] = 0;     // objects_size
        connect_parcel[3] = 0x30;  // objects_offset
        connect_parcel[4] = 0;     // strict policy
        connect_parcel[5] = 0;     // empty token str16 len (4 bytes NUL)
        connect_parcel[6] = 0;     // NUL char
        connect_parcel[7] = 0;     // has_listener = false
        connect_parcel[8] = 2;     // api = NATIVE_WINDOW_API_EGL
        connect_parcel[9] = 1;     // producerControlledByApp
        CHECK(mem.WriteBytes(in_p, connect_parcel, sizeof(connect_parcel)));
        CHECK(SendIpc(kernel, ctx, binder_h,
                      IpcRequestBuilder()
                          .SetCommand(0)
                          .Push<i32>(1).Push<u32>(10).Push<u32>(0)
                          .AddSendBuffer(in_p, sizeof(connect_parcel))
                          .AddRecvBuffer(out_p, 0x100),
                      resp));
        CHECK(resp.result.IsSuccess());
        // Output parcel payload starts at +0x10: width(1280), height(720), transform(0), pending(0), status(0)
        CHECK(mem.ReadOr<u32>(out_p + 0x10) == 1280);
        CHECK(mem.ReadOr<u32>(out_p + 0x14) == 720);
        CHECK(mem.ReadOr<i32>(out_p + 0x20) == 0);
    }

    // 6. fsp-srv in DOMAIN mode (ConvertCurrentObjectToDomain -> OpenSaveDataFileSystem -> Create/Write/Read file!)
    Handle fsp_h = GetService(kernel, ctx, sm_h, "fsp-srv");
    {
        // Convert fsp_h session to Horizon Domain via Control command 0!
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetControl(true).SetCommand(0), resp));
        CHECK(resp.result.IsSuccess());
        u32 root_oid = 0;
        CHECK(resp.ReadOut(0, root_oid) && root_oid == 1);

        // OpenSaveDataFileSystem (cmd 51) in Domain mode!
        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder().SetDomainObject(root_oid).SetCommand(51).Push<u64>(0),
                      resp, true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 save_oid = resp.out_object_ids[0];
        CHECK(save_oid >= 2);

        // CreateFile("/save.bin", size=16)
        VAddr path_va = scratch + 0x4000;
        CHECK(mem.WriteBytes(path_va, "/save.bin", 10));
        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder()
                          .SetDomainObject(save_oid)
                          .SetCommand(0)
                          .Push<u32>(0).Push<u32>(0).Push<i64>(16)
                          .AddSendStatic(path_va, 0x301, 0),
                      resp, true));
        CHECK(resp.result.IsSuccess());

        // OpenFile("/save.bin")
        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder()
                          .SetDomainObject(save_oid)
                          .SetCommand(8)
                          .Push<u32>(3)
                          .AddSendStatic(path_va, 0x301, 0),
                      resp, true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 file_oid = resp.out_object_ids[0];

        // Write & Read back "SONICMANIA123456"
        VAddr wbuf = scratch + 0x4400;
        VAddr rbuf = scratch + 0x4500;
        CHECK(mem.WriteBytes(wbuf, "SONICMANIA123456", 16));
        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder()
                          .SetDomainObject(file_oid)
                          .SetCommand(1)
                          .Push<u32>(0).Push<u32>(0).Push<i64>(0).Push<i64>(16)
                          .AddSendBuffer(wbuf, 16),
                      resp, true));
        CHECK(resp.result.IsSuccess());

        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder()
                          .SetDomainObject(file_oid)
                          .SetCommand(0)
                          .Push<u32>(0).Push<u32>(0).Push<i64>(0).Push<i64>(16)
                          .AddRecvBuffer(rbuf, 16),
                      resp, true));
        CHECK(resp.result.IsSuccess());
        char got[17]{};
        CHECK(mem.ReadBytes(rbuf, got, 16));
        CHECK(std::strcmp(got, "SONICMANIA123456") == 0);
    }

    // 7. audren:u (OpenAudioRenderer -> Start -> RequestUpdate with PCM16 voice -> AudioRingBuffer!)
    Handle aud_h = GetService(kernel, ctx, sm_h, "audren:u");
    {
        struct AudCfg {
            u32 sample_rate = 48000;
            u32 sample_count = 240;
            u32 mix_bufs = 24;
            u32 sub_mix = 0;
            u32 voices = 1;
            u32 sinks = 1;
            u32 effects = 0;
            u32 perf = 0;
            u8 drop = 0, pad = 0, dev = 0, mode = 0;
            u32 split = 0;
            i32 split_dest = 0;
            u32 ext_ctx = 0;
            u32 rev = 0x31564552u;
        } cfg{};
        static_assert(sizeof(AudCfg) == 0x34);

        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, aud_h, IpcRequestBuilder().SetCommand(1).Push(cfg), resp));
        i64 work_sz = 0;
        CHECK(resp.ReadOut(0, work_sz) && work_sz >= 0x10000);

        CHECK(SendIpc(kernel, ctx, aud_h, IpcRequestBuilder().SetCommand(0).Push(cfg), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ren_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, ren_h, IpcRequestBuilder().SetCommand(5), resp));  // Start
        CHECK(resp.result.IsSuccess());

        // Write 240 PCM16 mono samples (constant 16384 = +0.5) in guest memory
        VAddr pcm_va = scratch + 0x8000;
        std::vector<i16> pcm(240, 16384);
        CHECK(mem.WriteBytes(pcm_va, pcm.data(), pcm.size() * 2));

        // Build UpdateDataHeader (0x40) + 2 MemoryPoolInParam (0x40) + 1 VoiceInParam (0x170)
        std::vector<u8> upd_in(0x40 + 0x40 + 0x170, 0);
        u32 rev = 0x31564552u;
        u32 mempool_sz = 0x40;
        u32 voices_sz = 0x170;
        u32 total_sz = static_cast<u32>(upd_in.size());
        std::memcpy(upd_in.data() + 0x00, &rev, 4);
        std::memcpy(upd_in.data() + 0x08, &mempool_sz, 4);
        std::memcpy(upd_in.data() + 0x0C, &voices_sz, 4);
        std::memcpy(upd_in.data() + 0x3C, &total_sz, 4);

        // Pool 0: RequestAttach (4) -> Attached (5); Pool 1: RequestDetach (2) -> Detached (3)
        u32 st_attach = 4, st_detach = 2;
        std::memcpy(upd_in.data() + 0x40 + 0x10, &st_attach, 4);
        std::memcpy(upd_in.data() + 0x60 + 0x10, &st_detach, 4);

        u8* vp = upd_in.data() + 0x80;
        vp[8] = 1;   // is_new
        vp[9] = 1;   // in_use
        vp[10] = 0;  // play_state = Started
        vp[11] = 2;  // sample_format = PcmInt16
        u32 sr = 48000, ch = 1;
        f32 pitch = 1.0f, vol = 1.0f;
        std::memcpy(vp + 12, &sr, 4);
        std::memcpy(vp + 24, &ch, 4);
        std::memcpy(vp + 28, &pitch, 4);
        std::memcpy(vp + 32, &vol, 4);
        u32 wb_cnt = 1;
        std::memcpy(vp + 0x3C, &wb_cnt, 4);
        // WaveBuffer[0] at vp + 0x60
        u64 wb_addr = pcm_va;
        u64 wb_size = pcm.size() * 2;
        i32 start_s = 0, end_s = 240;
        std::memcpy(vp + 0x60 + 0, &wb_addr, 8);
        std::memcpy(vp + 0x60 + 8, &wb_size, 8);
        std::memcpy(vp + 0x60 + 16, &start_s, 4);
        std::memcpy(vp + 0x60 + 20, &end_s, 4);

        VAddr upd_in_va = scratch + 0x9000;
        VAddr upd_out_va = scratch + 0xA000;
        CHECK(mem.WriteBytes(upd_in_va, upd_in.data(), upd_in.size()));
        CHECK(SendIpc(kernel, ctx, ren_h,
                      IpcRequestBuilder()
                          .SetCommand(4)
                          .AddSendBuffer(upd_in_va, upd_in.size())
                          .AddRecvBuffer(upd_out_va, 0x1000),
                      resp));
        CHECK(resp.result.IsSuccess());
        // Verify MemoryPoolOutStatus transitions: 4 -> 5 (Attached), 2 -> 3 (Detached)
        CHECK(mem.ReadOr<u32>(upd_out_va + 0x40) == 5u);
        CHECK(mem.ReadOr<u32>(upd_out_va + 0x50) == 3u);
        CHECK(services.AudioRing().AvailableReadFrames() == 240);
        std::vector<f32> mixed(240 * 2, 0.0f);
        CHECK(services.AudioRing().PopFramesF32(mixed.data(), 240) == 240);
        CHECK(std::fabs(mixed[0] - 0.5f) < 0.01f);
        CHECK(std::fabs(mixed[1] - 0.5f) < 0.01f);
    }

    // 8. lm, nvdrv, acc:u0, apm, aoc:u, pctl:a, friend:u, prepo:u
    {
        Handle lm_h = GetService(kernel, ctx, sm_h, "lm");
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, lm_h, IpcRequestBuilder().SetCommand(0).SetSendPid(true).Push<u64>(0), resp));
        Handle logger_h = resp.move_handles[0];
        // Build nn::diag TLV log packet: 24-byte header + chunk(key=2, len=8, "Boot OK!")
        std::vector<u8> pkt(24 + 2 + 8, 0);
        pkt[24] = 2;
        pkt[25] = 8;
        std::memcpy(pkt.data() + 26, "Boot OK!", 8);
        VAddr pkt_va = scratch + 0xB000;
        CHECK(mem.WriteBytes(pkt_va, pkt.data(), pkt.size()));
        CHECK(SendIpc(kernel, ctx, logger_h,
                      IpcRequestBuilder().SetCommand(0).AddSendBuffer(pkt_va, pkt.size()), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(kernel.Logs().back().find("Boot OK!") != std::string::npos);

        Handle nv_h = GetService(kernel, ctx, sm_h, "nvdrv");
        VAddr dev_va = scratch + 0xB200;
        CHECK(mem.WriteBytes(dev_va, "/dev/nvhost-ctrl-gpu", 21));
        CHECK(SendIpc(kernel, ctx, nv_h, IpcRequestBuilder().SetCommand(0).AddSendBuffer(dev_va, 21), resp));
        i32 fd = 0;
        u32 nv_err = 1;
        CHECK(resp.ReadOut(0, fd) && resp.ReadOut(4, nv_err) && fd >= 1 && nv_err == 0);

        Handle acc_h = GetService(kernel, ctx, sm_h, "acc:u0");
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(0), resp));
        i32 user_cnt = 0;
        CHECK(resp.ReadOut(0, user_cnt) && user_cnt == 1);

        Handle apm_h = GetService(kernel, ctx, sm_h, "apm");
        CHECK(SendIpc(kernel, ctx, apm_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.move_handles.size() == 1);

        CHECK(GetService(kernel, ctx, sm_h, "aoc:u") != kInvalidHandle);
        CHECK(GetService(kernel, ctx, sm_h, "pctl") != kInvalidHandle);
        CHECK(GetService(kernel, ctx, sm_h, "audout:u") != kInvalidHandle);
        CHECK(GetService(kernel, ctx, sm_h, "pl:u") != kInvalidHandle);
        CHECK(GetService(kernel, ctx, sm_h, "friend:u") != kInvalidHandle);
        CHECK(GetService(kernel, ctx, sm_h, "prepo:u") != kInvalidHandle);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 5: Pure C++20 AES-128 & SHA-256 NIST Known-Answer Tests
// ============================================================================
void TestCryptoVectors() {
    std::printf("[Test 4] Pure C++20 AES-128 ECB/CTR/XTS & SHA-256 NIST KAT...\n");

    // NIST FIPS-197 AES-128 ECB test vector
    fs::Key128 key = {
        0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,
        0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c
    };
    const u8 pt[16] = {
        0x6b,0xc1,0xbe,0xe2,0x2e,0x40,0x9f,0x96,
        0xe9,0x3d,0x7e,0x11,0x73,0x93,0x17,0x2a
    };
    const u8 expected_ct[16] = {
        0x3a,0xd7,0x7b,0xb4,0x0d,0x7a,0x36,0x60,
        0xa8,0x9e,0xca,0xf3,0x24,0x66,0xef,0x97
    };
    u8 ct[16]{}, dec[16]{};
    fs::Aes128EcbEncrypt(key, pt, ct, 16);
    CHECK(std::memcmp(ct, expected_ct, 16) == 0);
    fs::Aes128EcbDecrypt(key, ct, dec, 16);
    CHECK(std::memcmp(dec, pt, 16) == 0);

    // AES-128 XTS roundtrip across 3 sectors (0x600 bytes)
    fs::Key128 tweak_key = {
        0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,
        0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff,0x00
    };
    std::vector<u8> xts_plain(0x600), xts_enc(0x600), xts_dec(0x600);
    for (std::size_t i = 0; i < xts_plain.size(); ++i) xts_plain[i] = static_cast<u8>((i * 31 + 7) & 0xFF);
    fs::Aes128XtsEncrypt(key, tweak_key, 0, 0x200, xts_plain.data(), xts_enc.data(), xts_plain.size());
    CHECK(std::memcmp(xts_enc.data(), xts_plain.data(), xts_plain.size()) != 0);
    fs::Aes128XtsDecrypt(key, tweak_key, 0, 0x200, xts_enc.data(), xts_dec.data(), xts_enc.size());
    CHECK(xts_dec == xts_plain);

    // SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad
    auto h = fs::Sha256::Hash("abc", 3);
    const fs::Sha256Digest expected_sha = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,
        0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,
        0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    CHECK(h == expected_sha);

    std::printf("  PASS\n");
}

// ============================================================================
// Test 5: KeyStore Master-Key Chain & Source Derivation (Pure Synthetic Keys)
// ============================================================================
void TestKeyStoreDerivation() {
    std::printf("[Test 5] KeyStore master-key chain & source derivation...\n");

    auto to_hex = [](const u8* data, std::size_t len) -> std::string {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(len * 2);
        for (std::size_t i = 0; i < len; ++i) {
            out.push_back(kHex[data[i] >> 4]);
            out.push_back(kHex[data[i] & 0x0F]);
        }
        return out;
    };

    auto make_key128 = [](u8 seed) -> fs::Key128 {
        fs::Key128 k{};
        for (std::size_t i = 0; i < 16; ++i) {
            k[i] = static_cast<u8>((seed * 37u + i * 13u + 5u) & 0xFFu);
        }
        return k;
    };

    // Synthetic 5-generation chain (mk[0] .. mk[4]) and corresponding backward vectors
    std::array<fs::Key128, 5> synth_mk{};
    std::array<fs::Key128, 5> synth_vecs{};
    fs::Key128 zero_block{};
    for (std::size_t g = 0; g < synth_mk.size(); ++g) {
        synth_mk[g] = make_key128(static_cast<u8>(0x10 + g));
    }
    fs::Aes128EcbEncrypt(synth_mk[0], zero_block.data(), synth_vecs[0].data(), 16);
    for (std::size_t g = 1; g < synth_mk.size(); ++g) {
        fs::Aes128EcbEncrypt(synth_mk[g], synth_mk[g - 1].data(), synth_vecs[g].data(), 16);
    }

    // Synthetic derivation sources (non-secret test fixtures)
    const fs::Key128 aes_kek_src = make_key128(0x41);
    const fs::Key128 aes_key_src = make_key128(0x42);
    const fs::Key128 hdr_kek_src = make_key128(0x43);
    const fs::Key128 tkek_src    = make_key128(0x44);
    const fs::Key128 kak_app_src = make_key128(0x45);
    const fs::Key128 kak_ocn_src = make_key128(0x46);
    const fs::Key128 kak_sys_src = make_key128(0x47);
    fs::Key256 hdr_key_src{};
    for (std::size_t i = 0; i < 32; ++i) hdr_key_src[i] = static_cast<u8>(0x80 + i);

    const std::string sources_text =
        "aes_kek_generation_source = " + to_hex(aes_kek_src.data(), 16) + "\n" +
        "aes_key_generation_source = " + to_hex(aes_key_src.data(), 16) + "\n" +
        "header_kek_source = " + to_hex(hdr_kek_src.data(), 16) + "\n" +
        "header_key_source = " + to_hex(hdr_key_src.data(), 32) + "\n" +
        "titlekek_source = " + to_hex(tkek_src.data(), 16) + "\n" +
        "key_area_key_application_source = " + to_hex(kak_app_src.data(), 16) + "\n" +
        "key_area_key_ocean_source = " + to_hex(kak_ocn_src.data(), 16) + "\n" +
        "key_area_key_system_source = " + to_hex(kak_sys_src.data(), 16) + "\n";

    // 1. Validate synthetic vector chain helper (accepts valid key, rejects tampered or zero key)
    CHECK(fs::KeyStore::TestKeyGenerationWithVectors(synth_mk[4], 4, synth_vecs));
    fs::Key128 bad_mk4 = synth_mk[4];
    bad_mk4[0] ^= 0x01;
    CHECK(!fs::KeyStore::TestKeyGenerationWithVectors(bad_mk4, 4, synth_vecs));
    CHECK(!fs::KeyStore::TestKeyGenerationWithVectors(zero_block, 4, synth_vecs));

    // 2. Reject a wrong master_key_XX without corrupting an existing master_key_00
    {
        fs::KeyStore ks_guard;
        std::string txt = sources_text +
                          "master_key_00 = " + to_hex(synth_mk[0].data(), 16) + "\n" +
                          "master_key_04 = " + to_hex(bad_mk4.data(), 16) + "\n";
        CHECK(ks_guard.LoadProdKeysText(txt));
        // Wrong key against production vectors must fail TestKeyGeneration and preserve master_key_00
        CHECK(!ks_guard.TestKeyGeneration(4));
        CHECK(ks_guard.GetMasterKey(0) == synth_mk[0]);
        // Wrong key against synthetic vectors must also fail without touching master_key_00
        CHECK(!ks_guard.PopulateOldMasterKeysWithVectors(synth_vecs));
        CHECK(ks_guard.GetMasterKey(0) == synth_mk[0]);
    }

    // 3. Reference KeyStore loaded directly with all mk[0..4] + sources
    fs::KeyStore ks_full;
    {
        std::string full_txt = sources_text;
        for (std::size_t g = 0; g < synth_mk.size(); ++g) {
            char name[32];
            std::snprintf(name, sizeof(name), "master_key_%02zx = ", g);
            full_txt += name + to_hex(synth_mk[g].data(), 16) + "\n";
        }
        CHECK(ks_full.LoadProdKeysText(full_txt));
    }

    // Verify synthetic master_key_00 + sources matches direct AES-128-ECB derivation
    {
        auto gen_aes_kek = [&](const fs::Key128& mk, const fs::Key128& src) -> fs::Key128 {
            fs::Key128 k1{}, k2{}, out{};
            fs::Aes128EcbDecrypt(mk, aes_kek_src.data(), k1.data(), 16);
            fs::Aes128EcbDecrypt(k1, src.data(), k2.data(), 16);
            fs::Aes128EcbDecrypt(k2, aes_key_src.data(), out.data(), 16);
            return out;
        };
        fs::Key128 expected_hkek = gen_aes_kek(synth_mk[0], hdr_kek_src);
        fs::Key256 expected_hkey{};
        fs::Aes128EcbDecrypt(expected_hkek, hdr_key_src.data(), expected_hkey.data(), 32);
        CHECK(ks_full.HasHeaderKey());
        CHECK(ks_full.GetHeaderKey() == expected_hkey);

        fs::Key128 expected_tk0{};
        fs::Aes128EcbDecrypt(synth_mk[0], tkek_src.data(), expected_tk0.data(), 16);
        CHECK(ks_full.GetTitleKek(0) == expected_tk0);
        CHECK(ks_full.GetKeyAreaKey(0, 0) == gen_aes_kek(synth_mk[0], kak_app_src));
        CHECK(ks_full.GetKeyAreaKey(1, 0) == gen_aes_kek(synth_mk[0], kak_ocn_src));
        CHECK(ks_full.GetKeyAreaKey(2, 0) == gen_aes_kek(synth_mk[0], kak_sys_src));
    }

    // 4. Minimal KeyStore loaded with ONLY mk[4] + sources reconstructs mk[0..3] and all derived keys identically
    {
        fs::KeyStore ks_min;
        std::string min_txt = sources_text + "master_key_04 = " + to_hex(synth_mk[4].data(), 16) + "\n";
        ks_min.LoadProdKeysText(min_txt);
        CHECK(!ks_min.HasHeaderKey());  // Not yet populated with synthetic vectors
        CHECK(ks_min.PopulateOldMasterKeysWithVectors(synth_vecs));
        ks_min.DeriveKeys();

        CHECK(ks_min.HasHeaderKey());
        CHECK(ks_min.GetHeaderKey() == ks_full.GetHeaderKey());
        for (std::size_t g = 0; g < synth_mk.size(); ++g) {
            CHECK(ks_min.GetMasterKey(g) == synth_mk[g]);
            const u8 key_gen_raw = static_cast<u8>(g + 1);
            CHECK(ks_min.GetTitleKek(key_gen_raw) == ks_full.GetTitleKek(key_gen_raw));
            for (u8 kidx = 0; kidx < 3; ++kidx) {
                CHECK(ks_min.GetKeyAreaKey(kidx, key_gen_raw) == ks_full.GetKeyAreaKey(kidx, key_gen_raw));
            }
        }

        // 5. Lockpick_RCM / LibHac title.keys entries decrypt via derived titlekek_XX
        fs::Key128 rid{};
        rid[0] = 0x01;
        rid[15] = 0xAA;
        fs::Key128 enc_tk{};
        for (std::size_t i = 0; i < 16; ++i) enc_tk[i] = static_cast<u8>(0xC0 + i);
        CHECK(ks_min.LoadTitleKeysText("010000000000000000000000000000aa = c0c1c2c3c4c5c6c7c8c9cacbcccdcecf\n"));
        auto dec = ks_min.GetTitleKey(rid, 1);
        CHECK(dec.has_value());
        auto tkek0 = ks_min.GetTitleKek(1);
        CHECK(tkek0.has_value());
        fs::Key128 expected_dec{};
        fs::Aes128EcbDecrypt(*tkek0, enc_tk.data(), expected_dec.data(), 16);
        CHECK(*dec == expected_dec);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 6: Optional Retail NSP Decryption & Loading (via WASMNX_TEST_BASE_NSP + WASMNX_TEST_KEYS)
// SECURITY: NEVER print or log any key bytes!
// ============================================================================
void TestRetailNsp() {
    const char* env_base = std::getenv("WASMNX_TEST_BASE_NSP");
    const char* env_keys = std::getenv("WASMNX_TEST_KEYS");
    if (!env_base || env_base[0] == '\0' || !env_keys || env_keys[0] == '\0') {
        std::printf("[Test 6] WASMNX_TEST_BASE_NSP / WASMNX_TEST_KEYS not set - skipping retail NSP test.\n");
        return;
    }
    const char* env_tkeys = std::getenv("WASMNX_TEST_TITLE_KEYS");
    const char* env_upd = std::getenv("WASMNX_TEST_UPD_NSP");
    const std::string prod_keys_path = env_keys;
    const std::string title_keys_path = (env_tkeys && env_tkeys[0] != '\0') ? env_tkeys : "";
    const std::string base_nsp_path = env_base;
    const std::string upd_nsp_path  = (env_upd && env_upd[0] != '\0') ? env_upd : "";

    if (!std::filesystem::exists(base_nsp_path) || !std::filesystem::exists(prod_keys_path)) {
        std::printf("[Test 6] Base NSP or prod.keys not found - skipping retail test.\n");
        return;
    }

    std::printf("[Test 6] Retail NSP/NCA/ExeFS/NSO/RomFS decryption & ProcessLoader...\n");

    fs::KeyStore keys;
    CHECK(keys.LoadProdKeysFile(prod_keys_path));
    if (std::filesystem::exists(title_keys_path)) {
        keys.LoadTitleKeysFile(title_keys_path);
    }

    // Verify LibHac minimal-root derivation (8 sources + single highest master_key_XX) derives identical keys
    {
        std::ifstream pk_in(prod_keys_path, std::ios::binary);
        CHECK(static_cast<bool>(pk_in));
        std::string line;
        std::string minimal_text;
        int highest_mk_gen = -1;
        std::string highest_mk_line;
        static constexpr std::array<std::string_view, 8> kSources = {
            "aes_kek_generation_source",
            "aes_key_generation_source",
            "header_kek_source",
            "header_key_source",
            "titlekek_source",
            "key_area_key_application_source",
            "key_area_key_ocean_source",
            "key_area_key_system_source",
        };
        while (std::getline(pk_in, line)) {
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string_view name(line.data(), eq);
            while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front()))) name.remove_prefix(1);
            while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back()))) name.remove_suffix(1);
            for (std::string_view src : kSources) {
                if (name == src) {
                    minimal_text += line + "\n";
                    break;
                }
            }
            if (name.size() == 13 && name.substr(0, 11) == "master_key_") {
                int gen = static_cast<int>(std::strtol(std::string(name.substr(11, 2)).c_str(), nullptr, 16));
                if (gen >= 0 && gen < static_cast<int>(fs::KeyStore::kMasterKeyVectorCount) && gen > highest_mk_gen) {
                    highest_mk_gen = gen;
                    highest_mk_line = line;
                }
            }
        }
        if (highest_mk_gen >= 0) {
            minimal_text += highest_mk_line + "\n";
            fs::KeyStore minimal_keys;
            CHECK(minimal_keys.LoadProdKeysText(minimal_text));
            CHECK(minimal_keys.TestKeyGeneration(static_cast<std::size_t>(highest_mk_gen)));
            CHECK(minimal_keys.GetHeaderKey() == keys.GetHeaderKey());
            CHECK(minimal_keys.GetTitleKek(0) == keys.GetTitleKek(0));
            CHECK(minimal_keys.GetKeyAreaKey(0, 0) == keys.GetKeyAreaKey(0, 0));
            // Verify Base + Update NSP decrypt cleanly with ONLY those 9 roots and NO title.keys
            // (title keys are derived directly from embedded .tik tickets + derived titlekek_XX).
            fs::NspPackage minimal_nsp;
            CHECK(minimal_nsp.OpenFile(base_nsp_path, minimal_keys));
            if (std::filesystem::exists(upd_nsp_path)) {
                CHECK(minimal_nsp.ApplyUpdateFile(upd_nsp_path, minimal_keys));
            }
            std::printf("  Verified 9-root minimal key chain + .tik title key derivation (no title.keys needed) from master_key_%02x.\n",
                        highest_mk_gen);
        }
    }

    fs::NspPackage nsp;
    CHECK(nsp.OpenFile(base_nsp_path, keys));
    CHECK(nsp.ProgramId() != 0ULL);
    std::printf("  Base NSP ProgramId: 0x%016llx\n", static_cast<unsigned long long>(nsp.ProgramId()));

    // Extract & verify ExeFS NSOs
    std::vector<fs::LoadedNso> nsos;
    CHECK(nsp.LoadExeFsNsos(nsos));
    CHECK(!nsos.empty());

    std::printf("  Base ExeFS NSO count: %zu\n", nsos.size());
    bool any_nvn_bootstrap = false;
    for (const auto& nso : nsos) {
        CHECK(nso.header.magic == kNsoMagic);
        const auto* nvn_sym = nso.FindSymbol("nvnBootstrapLoader");
        if (nvn_sym) any_nvn_bootstrap = true;
        std::printf("    NSO %-8s: text=0x%zx ro=0x%zx data=0x%zx bss=0x%x syms=%zu nvnBootstrapLoader=%s\n",
                    nso.name.c_str(), nso.text.size(), nso.ro.size(), nso.data.size(),
                    nso.bss_size, nso.symbols.size(),
                    nvn_sym ? (nvn_sym->is_defined() ? "EXPORTED" : "IMPORTED") : "no");
    }
    CHECK(any_nvn_bootstrap);

    // Open & list Base RomFS root
    fs::RomFs romfs;
    CHECK(nsp.OpenRomFs(romfs));
    std::vector<fs::RomFsListItem> root_items;
    CHECK(romfs.ListDirectory("/", root_items));
    CHECK(!root_items.empty());
    std::printf("  Base RomFS root entries (%zu):\n", root_items.size());
    for (const auto& it : root_items) {
        std::printf("    %s %s (size=%llu)\n",
                    it.is_directory ? "[DIR ]" : "[FILE]",
                    it.name.c_str(),
                    static_cast<unsigned long long>(it.size));
    }

    std::vector<fs::RomFsListItem> shader_items;
    if (romfs.ListDirectory("/Shaders", shader_items)) {
        std::printf("  Base RomFS /Shaders entries (%zu):", shader_items.size());
        for (const auto& s : shader_items) std::printf(" %s", s.name.c_str());
        std::printf("\n");
    }

    // Load NSP into GuestMemory + HorizonKernel + HorizonServices and read RomFS via fsp-srv IPC
    GuestMemory mem(128ULL * 1024 * 1024);
    HorizonKernel kernel(mem);
    HorizonServices services(kernel);

    LoadedProcessInfo pinfo{};
    CHECK(ProcessLoader::LoadNsp(kernel, services, nsp, pinfo).IsSuccess());
    CHECK(pinfo.program_id == nsp.ProgramId());
    CHECK(pinfo.modules.size() == nsos.size());

    // Read RomFS header ("0x50") over real guest IPC via sm: -> fsp-srv -> OpenDataStorageByCurrentProcess -> IStorage::Read
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    ctx->x[1] = 0x200000ULL;
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize(2 MiB)
    CHECK(ctx->x[0] == 0);

    Handle sm_h = ConnectSm(kernel, ctx);
    Handle fsp_h = GetService(kernel, ctx, sm_h, "fsp-srv");
    ParsedIpcResponse resp{};
    CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetCommand(200), resp));  // OpenDataStorageByCurrentProcess
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle rom_st_h = resp.move_handles[0];

    VAddr hdr_va = abi::kHeapRegionBase + 0x1000;
    CHECK(SendIpc(kernel, ctx, rom_st_h,
                  IpcRequestBuilder().SetCommand(0).Push<i64>(0).Push<i64>(0x50).AddRecvBuffer(hdr_va, 0x50),
                  resp));
    CHECK(resp.result.IsSuccess());
    CHECK(mem.ReadOr<i64>(hdr_va) == 0x50);  // Valid RomFS header_size == 0x50!

    // Also verify optional Update NSP BKTR patching if present
    if (std::filesystem::exists(upd_nsp_path)) {
        CHECK(nsp.ApplyUpdateFile(upd_nsp_path, keys));
        std::vector<fs::LoadedNso> upd_nsos;
        CHECK(nsp.LoadExeFsNsos(upd_nsos));
        CHECK(!upd_nsos.empty());
        std::printf("  Update ExeFS NSO count: %zu\n", upd_nsos.size());
        for (const auto& nso : upd_nsos) {
            CHECK(nso.header.magic == kNsoMagic);
            const auto* nvn_sym = nso.FindSymbol("nvnBootstrapLoader");
            std::printf("    UPD NSO %-8s: text=0x%zx ro=0x%zx data=0x%zx bss=0x%x nvnBootstrapLoader=%s\n",
                        nso.name.c_str(), nso.text.size(), nso.ro.size(), nso.data.size(), nso.bss_size,
                        nvn_sym ? (nvn_sym->is_defined() ? "EXPORTED" : "IMPORTED") : "no");
        }
        fs::RomFs upd_romfs;
        CHECK(nsp.OpenRomFs(upd_romfs));
        std::vector<fs::RomFsListItem> upd_root;
        CHECK(upd_romfs.ListDirectory("/", upd_root));
        CHECK(!upd_root.empty());
        std::printf("  Update BKTR RomFS root entries: %zu\n", upd_root.size());
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 7: Horizon System Applet Services (qlaunch + swkbd/miiEdit/playerSelect)
// ============================================================================
void TestSystemAppletServices() {
    std::printf("[Test 7] System Applet Services (Application gating, appletAE, ns:am2, set:sys, vi:s, acc:su, mii:e, psm, lbl, hid:sys)...\n");

    auto try_get_service = [](HorizonKernel& kernel, abi::CpuContext* ctx, Handle sm_h, const char* name,
                              ParsedIpcResponse& out_resp) {
        u8 name8[8]{};
        std::memcpy(name8, name, std::min<std::size_t>(std::strlen(name), 8));
        u64 packed = 0;
        std::memcpy(&packed, name8, 8);
        CHECK(SendIpc(kernel, ctx, sm_h, IpcRequestBuilder().SetCommand(1).Push<u64>(packed), out_resp));
    };

    auto close_handle = [](HorizonKernel& kernel, abi::CpuContext* ctx, Handle h) {
        ctx->x[0] = h;
        kernel.DispatchSvc(ctx, 0x16);  // svcCloseHandle
        CHECK(ctx->x[0] == 0);
    };

    // 1. Verify ServiceProfile::Application STILL returns sm_result::kNotAllowed (0x1015) for privileged services!
    {
        GuestMemory mem(32ULL * 1024 * 1024);
        HorizonKernel kernel(mem, 0x01009AA000FAA000ULL);
        HorizonServices services(kernel, ServiceProfile::Application);

        Handle main_h = kInvalidHandle;
        CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h).IsSuccess());
        abi::CpuContext* ctx = mem.GetCpuContext(0);
        ctx->x[1] = 0x200000ULL;
        kernel.DispatchSvc(ctx, 0x01);
        CHECK(ctx->x[0] == 0);

        Handle sm_h = ConnectSm(kernel, ctx);
        static constexpr const char* kMustDenyInApp[] = {
            "vi:m", "vi:s", "acc:su", "nvdrv:a", "pctl:s",
            "appletAE", "set:sys", "ns:am2", "ns:su", "mii:e", "hid:sys", "lbl"
        };
        for (const char* name : kMustDenyInApp) {
            ParsedIpcResponse resp{};
            try_get_service(kernel, ctx, sm_h, name, resp);
            CHECK(resp.result == sm_result::kNotAllowed);
            CHECK(resp.result.raw == 0x1015u);
        }
    }

    // 2. Verify ServiceProfile::SystemApplet unlocks full qlaunch / swkbd / miiEdit SAC surface + behaviors!
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000001000ULL);  // qlaunch
    HorizonServices services(kernel, ServiceProfile::SystemApplet);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x20000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    ctx->x[1] = 0x400000ULL;
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize(4 MiB)
    CHECK(ctx->x[0] == 0);

    Handle sm_h = ConnectSm(kernel, ctx);

    // 2a. Verify EVERY service from real Firmware 23.6.0 SAC lists (qlaunch 62 + swkbd 27 + miiEdit 35) opens cleanly
    static constexpr const char* kAllSystemAppletSacServices[] = {
        "acc:su", "acc:u1", "appletAE", "audctl", "audin:u", "audout:u", "audren:u",
        "banana", "bcat:m", "bsd:a", "bsd:u", "bsdcfg", "btm:sys", "capmtp", "caps:a",
        "erpt:c", "erpt:r", "eupld:r", "fatal:u", "friend:m", "fsp-srv", "hid", "hid:sys",
        "htc", "htc:tenv", "htcs:sys", "htcs", "hwopus", "irs", "lbl", "ldn:m", "ldn:s",
        "lm", "lp2p:m", "mig:usr", "mii:e", "miiimg", "news:m", "nfc:sys", "nfp:sys",
        "ngc:u", "ngct:s", "ngct:u", "nifm:s", "nifm:u", "nim:shp", "notif:s", "npns:s",
        "ns:am2", "ns:su", "nsd:u", "ntc", "nvdrv:a", "olsc:s", "ovln:snd", "pctl:s",
        "pdm:qry", "pl:u", "prepo:m", "prepo:s", "psm", "set", "set:sys", "sfdnsres",
        "ssl", "time:a", "time:u", "vi:s"
    };
    for (const char* name : kAllSystemAppletSacServices) {
        Handle h = GetService(kernel, ctx, sm_h, name);
        CHECK(h != kInvalidHandle);
        close_handle(kernel, ctx, h);
    }

    // 2b. ns:am2 title registry -> ListApplicationRecord + GetApplicationControlData (NACP + JPEG) + GetApplicationView
    {
        const u64 kSonicTid = 0x01009AA000FAA000ULL;
        std::vector<u8> fake_jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0xFF, 0xD9};
        InstalledTitleEntry sonic{};
        sonic.title_id = kSonicTid;
        sonic.name = "Sonic Mania";
        sonic.author = "SEGA";
        sonic.display_version = "1.04";
        sonic.icon_jpeg = fake_jpeg;
        services.RegisterTitle(sonic);
        CHECK(services.Titles().size() == 1);
        CHECK(services.FindTitle(kSonicTid) != nullptr);
        CHECK(services.FindTitle(kSonicTid)->nacp_raw.size() == 0x4000);

        Handle nsam2_h = GetService(kernel, ctx, sm_h, "ns:am2");
        ParsedIpcResponse resp{};

        // GetApplicationManagerInterface (cmd 7996)
        CHECK(SendIpc(kernel, ctx, nsam2_h, IpcRequestBuilder().SetCommand(7996), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle app_man_h = resp.move_handles[0];

        // ListApplicationRecord (cmd 0)
        VAddr rec_va = abi::kHeapRegionBase + 0x20000;
        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(0).Push<i32>(0).AddRecvBuffer(rec_va, 0x18 * 8),
                      resp));
        CHECK(resp.result.IsSuccess());
        i32 rec_count = 0;
        CHECK(resp.ReadOut(0, rec_count) && rec_count == 1);
        CHECK(mem.ReadOr<u64>(rec_va + 0x00) == kSonicTid);
        CHECK(mem.ReadOr<u8>(rec_va + 0x08) == 3);  // Installed

        // GetApplicationControlData (cmd 400 on IApplicationManagerInterface)
        VAddr ctrl_va = abi::kHeapRegionBase + 0x40000;
        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(400).Push<u64>(1).Push<u64>(kSonicTid).AddRecvBuffer(ctrl_va, 0x24000),
                      resp));
        CHECK(resp.result.IsSuccess());
        u32 actual_sz = 0;
        CHECK(resp.ReadOut(0, actual_sz));
        CHECK(actual_sz == 0x4000u + fake_jpeg.size());

        char title_name[32]{};
        char author_name[32]{};
        char disp_ver[16]{};
        CHECK(mem.ReadBytes(ctrl_va + 0x0000, title_name, sizeof(title_name)));
        CHECK(mem.ReadBytes(ctrl_va + 0x0200, author_name, sizeof(author_name)));
        CHECK(mem.ReadBytes(ctrl_va + 0x3060, disp_ver, sizeof(disp_ver)));
        CHECK(std::strcmp(title_name, "Sonic Mania") == 0);
        CHECK(std::strcmp(author_name, "SEGA") == 0);
        CHECK(std::strcmp(disp_ver, "1.04") == 0);

        std::vector<u8> read_jpeg(fake_jpeg.size());
        CHECK(mem.ReadBytes(ctrl_va + 0x4000, read_jpeg.data(), read_jpeg.size()));
        CHECK(read_jpeg == fake_jpeg);

        // GetReadOnlyApplicationControlDataInterface (cmd 7989) -> cmd 0 GetApplicationControlData
        CHECK(SendIpc(kernel, ctx, nsam2_h, IpcRequestBuilder().SetCommand(7989), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ro_ctrl_h = resp.move_handles[0];
        VAddr ctrl2_va = abi::kHeapRegionBase + 0x80000;
        CHECK(SendIpc(kernel, ctx, ro_ctrl_h,
                      IpcRequestBuilder().SetCommand(0).Push<u64>(1).Push<u64>(kSonicTid).AddRecvBuffer(ctrl2_va, 0x24000),
                      resp));
        CHECK(resp.result.IsSuccess());
        u32 actual_sz2 = 0;
        CHECK(resp.ReadOut(0, actual_sz2) && actual_sz2 == 0x4000u + fake_jpeg.size());

        // GetApplicationView (cmd 1701) & GetApplicationViewWithPromotionInfo / V20 (cmd 2002)
        // Verify VGC Inserted flags (0x0E401F17) + VGC Ejected flags (0x0C001F17)
        VAddr tid_in_va = abi::kHeapRegionBase + 0x21000;
        VAddr view_out_va = abi::kHeapRegionBase + 0x22000;
        CHECK(mem.Write<u64>(tid_in_va, kSonicTid));
        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(1701).AddSendBuffer(tid_in_va, 8).AddRecvBuffer(view_out_va, 0x50),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<u64>(view_out_va + 0x00) == kSonicTid);
        CHECK(mem.ReadOr<u32>(view_out_va + 0x0C) == 0x0E401F17u);

        // Register an ejected Virtual Game Card title and verify V20 (0x58B) ejected flags (0x0C001F17)
        constexpr u64 kEjectedTid = 0x0100E3C016D4E000ULL;
        InstalledTitleEntry ejected{};
        ejected.title_id = kEjectedTid;
        ejected.version = 0x10000;
        ejected.vgc_inserted = false;
        ejected.name = "Ejected Title";
        ejected.author = "WasmNX";
        ejected.display_version = "1.0.0";
        services.RegisterTitle(ejected);
        CHECK(mem.Write<u64>(tid_in_va, kEjectedTid));
        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(1706).AddSendBuffer(tid_in_va, 8).AddRecvBuffer(view_out_va, 0x58),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<u64>(view_out_va + 0x00) == kEjectedTid);
        CHECK(mem.ReadOr<u32>(view_out_va + 0x0C) == 0x0C001F17u);
        CHECK(mem.ReadOr<u8>(view_out_va + 0x50) == 0u);  // control_data_revision @ 0x50

        // Restore original single-title state so CountApplicationContentMeta / subsequent checks stay exact
        services.ClearTitles();
        {
            InstalledTitleEntry sonic{};
            sonic.title_id = kSonicTid;
            sonic.version = 0x20000;
            sonic.vgc_inserted = true;
            sonic.name = "Sonic Mania";
            sonic.author = "SEGA";
            sonic.display_version = "1.04";
            sonic.icon_jpeg = fake_jpeg;
            services.RegisterTitle(sonic);
        }

        // IsAnyApplicationEntityInstalled (cmd 1300), CountApplicationContentMeta (600), Total/FreeSpace (47/48), Event (2)
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(1300).Push<u64>(kSonicTid), resp));
        u8 any_inst = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, any_inst) && any_inst == 1);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(600).Push<u64>(kSonicTid), resp));
        i32 meta_cnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, meta_cnt) && meta_cnt == 1);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(47).Push<u8>(3), resp));
        i64 total_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, total_sz) && total_sz > 0);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(48).Push<u8>(3), resp));
        i64 free_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, free_sz) && free_sz > 0 && free_sz <= total_sz);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(2), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);

        close_handle(kernel, ctx, ro_ctrl_h);
        close_handle(kernel, ctx, app_man_h);
        close_handle(kernel, ctx, nsam2_h);
    }

    // 2c. set:sys -> AttachSystemVersion + GetFirmwareVersion / GetFirmwareVersion2 + DeviceNickName + ColorSetId
    {
        std::array<u8, 0x100> custom_fw{};
        custom_fw[0] = 23;
        custom_fw[1] = 6;
        custom_fw[2] = 0;
        custom_fw[4] = 2;
        custom_fw[5] = 7;  // GetFirmwareVersion (cmd 3) clears revision_minor; GetFirmwareVersion2 (cmd 4) preserves it
        std::memcpy(custom_fw.data() + 0x08, "NX", 2);
        std::memcpy(custom_fw.data() + 0x68, "23.6.0-custom", 13);
        std::memcpy(custom_fw.data() + 0x80, "Nintendo Switch Firmware 23.6.0 Test", 36);
        services.AttachSystemVersion(custom_fw);
        CHECK(services.ApplySystemSettingsJson("{\"appVersion\":\"1.2.3\"}"));

        Handle setsys_h = GetService(kernel, ctx, sm_h, "set:sys");
        ParsedIpcResponse resp{};
        VAddr fw1_va = abi::kHeapRegionBase + 0x23000;
        VAddr fw2_va = abi::kHeapRegionBase + 0x23200;

        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(3).AddRecvStatic(fw1_va, 0x100), resp));
        CHECK(resp.result.IsSuccess());
        std::array<u8, 0x100> got_fw1{};
        CHECK(mem.ReadBytes(fw1_va, got_fw1.data(), got_fw1.size()));
        CHECK(got_fw1[0] == 23 && got_fw1[1] == 6 && got_fw1[4] == 2 && got_fw1[5] == 0);
        // Atmosphere setsys_mitm-style branding is appended for qlaunch (0x0100000000001000), clamped to 23 chars + NUL.
        CHECK(std::strcmp(reinterpret_cast<const char*>(got_fw1.data() + 0x68), "23.6.0-custom|WasmNX 1.") == 0);

        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(4).AddRecvStatic(fw2_va, 0x100), resp));
        CHECK(resp.result.IsSuccess());
        std::array<u8, 0x100> got_fw2{};
        CHECK(mem.ReadBytes(fw2_va, got_fw2.data(), got_fw2.size()));
        auto expected_fw2 = custom_fw;
        std::memset(expected_fw2.data() + 0x68, 0, 0x18);
        std::memcpy(expected_fw2.data() + 0x68, "23.6.0-custom|WasmNX 1.", 23);
        CHECK(got_fw2 == expected_fw2);

        VAddr nick_va = abi::kHeapRegionBase + 0x23400;
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(77).AddRecvBuffer(nick_va, 0x80), resp));
        CHECK(resp.result.IsSuccess());
        char nick[32]{};
        CHECK(mem.ReadBytes(nick_va, nick, sizeof(nick)));
        CHECK(std::strcmp(nick, "WasmNX") == 0);

        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(23), resp));
        i32 color_set = -1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, color_set) && color_set == 1);

        close_handle(kernel, ctx, setsys_h);
    }

    // 2d. appletAE -> OpenSystemAppletProxy (qlaunch) + OpenLibraryAppletProxy (swkbd IStorage round-trip!)
    {
        Handle ae_h = GetService(kernel, ctx, sm_h, "appletAE");
        ParsedIpcResponse resp{};

        // OpenSystemAppletProxy (cmd 100)
        CHECK(SendIpc(kernel, ctx, ae_h,
                      IpcRequestBuilder().SetCommand(100).SetSendPid(true).AddCopyHandle(kCurrentProcessHandle).Push<u64>(0),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle sys_proxy_h = resp.move_handles[0];

        // GetHomeMenuFunctions (cmd 20)
        CHECK(SendIpc(kernel, ctx, sys_proxy_h, IpcRequestBuilder().SetCommand(20), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle home_fn_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, home_fn_h, IpcRequestBuilder().SetCommand(10), resp));  // RequestToGetForeground
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, home_fn_h, IpcRequestBuilder().SetCommand(40), resp));  // IsSleepEnabled
        u8 sleep_en = 1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, sleep_en) && sleep_en == 0);
        CHECK(SendIpc(kernel, ctx, home_fn_h, IpcRequestBuilder().SetCommand(30), resp));  // GetHomeButtonWriterLockAccessor
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle lock_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, lock_h, IpcRequestBuilder().SetCommand(1).Push<u8>(1), resp));  // TryLock
        u8 locked = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, locked) && locked == 1 && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, lock_h);

        // LaunchApplication via IHomeMenuFunctions (cmd 51) + IApplicationCreator (cmd 22 -> CreateApplication cmd 0 -> Start cmd 10)
        const u64 kLaunchTid = 0x01009AA000FAA000ULL;
        CHECK(SendIpc(kernel, ctx, home_fn_h, IpcRequestBuilder().SetCommand(51).Push<u64>(kLaunchTid), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.RequestedLaunchTitleId() == kLaunchTid);
        services.ClearRequestedLaunchTitleId();

        CHECK(SendIpc(kernel, ctx, sys_proxy_h, IpcRequestBuilder().SetCommand(22), resp));  // GetApplicationCreator
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle app_creator_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, app_creator_h, IpcRequestBuilder().SetCommand(0).Push<u64>(kLaunchTid), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle app_acc_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, app_acc_h, IpcRequestBuilder().SetCommand(10), resp));  // Start
        CHECK(resp.result.IsSuccess());
        CHECK(services.RequestedLaunchTitleId() == kLaunchTid);

        close_handle(kernel, ctx, app_acc_h);
        close_handle(kernel, ctx, app_creator_h);
        close_handle(kernel, ctx, home_fn_h);
        close_handle(kernel, ctx, sys_proxy_h);

        // OpenLibraryAppletProxy (cmd 201) -> GetLibraryAppletSelfAccessor (cmd 20) + PopInData / PushOutData round-trip!
        services.SetSystemAppletKind(0x11u);  // swkbd
        std::vector<u8> swkbd_in = {'S', 'W', 'K', 'B', 'D', '_', 'C', 'F', 'G', 0x01, 0x02, 0x03};
        services.PushLibraryAppletInData(swkbd_in);

        CHECK(SendIpc(kernel, ctx, ae_h,
                      IpcRequestBuilder().SetCommand(201).SetSendPid(true).AddCopyHandle(kCurrentProcessHandle).Push<u64>(0),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle lib_proxy_h = resp.move_handles[0];

        // GetLibraryAppletSelfAccessor (cmd 20) & GetLibraryAppletCreator (cmd 11)
        CHECK(SendIpc(kernel, ctx, lib_proxy_h, IpcRequestBuilder().SetCommand(20), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle self_acc_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, lib_proxy_h, IpcRequestBuilder().SetCommand(11), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle lib_creator_h = resp.move_handles[0];

        // GetLibraryAppletInfo (cmd 11)
        CHECK(SendIpc(kernel, ctx, self_acc_h, IpcRequestBuilder().SetCommand(11), resp));
        u32 info_id = 0, info_mode = 99;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, info_id) && resp.ReadOut(4, info_mode));
        CHECK(info_id == 0x11u && info_mode == 0u);

        // PopInData (cmd 0) -> IStorage -> Open -> IStorageAccessor::GetSize + Read
        CHECK(SendIpc(kernel, ctx, self_acc_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle in_st_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, in_st_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle in_acc_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, in_acc_h, IpcRequestBuilder().SetCommand(0), resp));
        i64 in_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, in_sz) && in_sz == static_cast<i64>(swkbd_in.size()));

        VAddr st_read_va = abi::kHeapRegionBase + 0x24000;
        CHECK(SendIpc(kernel, ctx, in_acc_h,
                      IpcRequestBuilder().SetCommand(11).Push<i64>(0).AddRecvBuffer(st_read_va, swkbd_in.size()),
                      resp));
        CHECK(resp.result.IsSuccess());
        std::vector<u8> read_back(swkbd_in.size());
        CHECK(mem.ReadBytes(st_read_va, read_back.data(), read_back.size()));
        CHECK(read_back == swkbd_in);

        // CreateStorage (cmd 10) -> Write -> PushOutData (cmd 1) -> host PopLibraryAppletOutData!
        const std::string out_text = "WasmNX Keyboard Result";
        CHECK(SendIpc(kernel, ctx, lib_creator_h,
                      IpcRequestBuilder().SetCommand(10).Push<i64>(static_cast<i64>(out_text.size())),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle out_st_h = resp.move_handles[0];

        CHECK(SendIpc(kernel, ctx, out_st_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle out_acc_h = resp.move_handles[0];

        VAddr st_write_va = abi::kHeapRegionBase + 0x24200;
        CHECK(mem.WriteBytes(st_write_va, out_text.data(), out_text.size()));
        CHECK(SendIpc(kernel, ctx, out_acc_h,
                      IpcRequestBuilder().SetCommand(10).Push<i64>(0).AddSendBuffer(st_write_va, out_text.size()),
                      resp));
        CHECK(resp.result.IsSuccess());

        CHECK(SendIpc(kernel, ctx, self_acc_h,
                      IpcRequestBuilder().SetCommand(1).AddMoveHandle(out_st_h),
                      resp));
        CHECK(resp.result.IsSuccess());

        auto host_out = services.PopLibraryAppletOutData();
        CHECK(host_out.has_value());
        CHECK(std::string(host_out->begin(), host_out->end()) == out_text);

        // ExitProcessAndReturn (cmd 10)
        CHECK(!services.LibraryAppletExitRequested());
        CHECK(SendIpc(kernel, ctx, self_acc_h, IpcRequestBuilder().SetCommand(10), resp));
        CHECK(resp.result.IsSuccess() && services.LibraryAppletExitRequested());

        // CreateTransferMemoryStorage (cmd 11) with MemoryPermission::None -> ReadHost reads backing RAM cleanly
        VAddr tmem_va = abi::kHeapRegionBase + 0x90000;
        const std::string tmem_payload = "TransferMemIStoragePayload!";
        CHECK(mem.WriteBytes(tmem_va, tmem_payload.data(), tmem_payload.size()));
        ctx->x[1] = tmem_va;
        ctx->x[2] = 0x1000;
        ctx->x[3] = static_cast<u32>(MemoryPermission::None);
        kernel.DispatchSvc(ctx, 0x15);  // svcCreateTransferMemory
        CHECK(ctx->x[0] == 0);
        Handle tmem_h = static_cast<Handle>(ctx->x[1]);
        CHECK(SendIpc(kernel, ctx, lib_creator_h,
                      IpcRequestBuilder().SetCommand(11)
                          .Push<u64>(0)  // is_writable = false (padded to 8)
                          .Push<i64>(static_cast<i64>(tmem_payload.size()))
                          .AddCopyHandle(tmem_h),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle tm_st_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, tm_st_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle tm_acc_h = resp.move_handles[0];
        VAddr tm_read_va = abi::kHeapRegionBase + 0x24600;
        CHECK(SendIpc(kernel, ctx, tm_acc_h,
                      IpcRequestBuilder().SetCommand(11).Push<i64>(0).AddRecvBuffer(tm_read_va, tmem_payload.size()),
                      resp));
        CHECK(resp.result.IsSuccess());
        std::string tm_got(tmem_payload.size(), '\0');
        CHECK(mem.ReadBytes(tm_read_va, tm_got.data(), tm_got.size()));
        CHECK(tm_got == tmem_payload);
        close_handle(kernel, ctx, tm_acc_h);
        close_handle(kernel, ctx, tm_st_h);
        close_handle(kernel, ctx, tmem_h);

        // Domain-mode appletAE: ConvertCurrentObjectToDomain -> OpenLibraryAppletProxy -> PushOutData via in_object_ids
        Handle ae_dom_h = GetService(kernel, ctx, sm_h, "appletAE");
        CHECK(SendIpc(kernel, ctx, ae_dom_h, IpcRequestBuilder().SetControl(true).SetCommand(0), resp));
        u32 root_oid = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, root_oid) && root_oid == 1);

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(root_oid).SetCommand(201)
                          .SetSendPid(true).AddCopyHandle(kCurrentProcessHandle).Push<u64>(0),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 lib_proxy_oid = resp.out_object_ids[0];

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(lib_proxy_oid).SetCommand(20),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 self_acc_oid = resp.out_object_ids[0];

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(lib_proxy_oid).SetCommand(11),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 creator_oid = resp.out_object_ids[0];

        const std::string dom_payload = "DomainOutData!";
        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(creator_oid).SetCommand(10)
                          .Push<i64>(static_cast<i64>(dom_payload.size())),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 dom_st_oid = resp.out_object_ids[0];

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(dom_st_oid).SetCommand(0),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 dom_acc_oid = resp.out_object_ids[0];

        VAddr dom_wr_va = abi::kHeapRegionBase + 0x24800;
        CHECK(mem.WriteBytes(dom_wr_va, dom_payload.data(), dom_payload.size()));
        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(dom_acc_oid).SetCommand(10)
                          .Push<i64>(0).AddSendBuffer(dom_wr_va, dom_payload.size()),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess());

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(self_acc_oid).SetCommand(1)
                          .AddInDomainObject(dom_st_oid),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess());
        auto dom_out = services.PopLibraryAppletOutData();
        CHECK(dom_out.has_value() && std::string(dom_out->begin(), dom_out->end()) == dom_payload);

        // Caller launching swkbd via ILibraryAppletCreator -> CreateLibraryApplet -> PushInData -> Start -> PendingLibraryAppletRequest
        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(creator_oid).SetCommand(0)
                          .Push<u32>(0x11u).Push<u32>(0u),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess() && resp.out_object_ids.size() == 1);
        u32 accessor_oid = resp.out_object_ids[0];

        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(accessor_oid).SetCommand(100)
                          .AddInDomainObject(dom_st_oid),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, ae_dom_h,
                      IpcRequestBuilder().SetDomainObject(accessor_oid).SetCommand(10),
                      resp, /*is_domain=*/true));
        CHECK(resp.result.IsSuccess());
        auto pending = services.PopPendingLibraryAppletRequest();
        CHECK(pending.has_value() && pending->applet_id == 0x11u && pending->in_data_buffers.size() == 1);
        CHECK(std::string(pending->in_data_buffers[0].begin(), pending->in_data_buffers[0].end()) == dom_payload);
        // Drain the queued in_data from PushInData
        (void)services.PopLibraryAppletInData();

        close_handle(kernel, ctx, ae_dom_h);

        close_handle(kernel, ctx, out_acc_h);
        close_handle(kernel, ctx, in_acc_h);
        close_handle(kernel, ctx, in_st_h);
        close_handle(kernel, ctx, lib_creator_h);
        close_handle(kernel, ctx, self_acc_h);
        close_handle(kernel, ctx, lib_proxy_h);
        close_handle(kernel, ctx, ae_h);
    }

    // 2e. vi:s, acc:su, mii:e, psm, lbl, hid:sys, nvdrv:a functional verification
    {
        ParsedIpcResponse resp{};

        // vi:s -> GetDisplayService -> ListDisplays + GetSystemDisplayService -> GetDisplayMode
        Handle vis_h = GetService(kernel, ctx, sm_h, "vi:s");
        CHECK(SendIpc(kernel, ctx, vis_h, IpcRequestBuilder().SetCommand(1).Push<u32>(1), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle disp_h = resp.move_handles[0];

        VAddr disp_list_va = abi::kHeapRegionBase + 0x25000;
        CHECK(SendIpc(kernel, ctx, disp_h, IpcRequestBuilder().SetCommand(1000).AddRecvBuffer(disp_list_va, 0x60 * 4), resp));
        u64 disp_cnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, disp_cnt) && disp_cnt == 1);
        char dname[16]{};
        CHECK(mem.ReadBytes(disp_list_va, dname, sizeof(dname)) && std::strcmp(dname, "Default") == 0);

        CHECK(SendIpc(kernel, ctx, disp_h, IpcRequestBuilder().SetCommand(101), resp));  // GetSystemDisplayService
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle sys_disp_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_disp_h, IpcRequestBuilder().SetCommand(3200).Push<u64>(1), resp));  // GetDisplayMode
        u32 mw = 0, mh = 0;
        f32 mhz = 0.0f;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, mw) && resp.ReadOut(4, mh) && resp.ReadOut(8, mhz));
        CHECK(mw == 1280 && mh == 720 && mhz == 60.0f);
        close_handle(kernel, ctx, sys_disp_h);
        close_handle(kernel, ctx, disp_h);
        close_handle(kernel, ctx, vis_h);

        // acc:su -> GetUserCount + GetUserRegistrationNotifier (cmd 100) + GetProfileEditor (cmd 205)
        Handle accsu_h = GetService(kernel, ctx, sm_h, "acc:su");
        CHECK(SendIpc(kernel, ctx, accsu_h, IpcRequestBuilder().SetCommand(0), resp));
        i32 ucnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, ucnt) && ucnt == 1);
        CHECK(SendIpc(kernel, ctx, accsu_h, IpcRequestBuilder().SetCommand(100), resp));  // INotifier
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle notif_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, notif_h, IpcRequestBuilder().SetCommand(0), resp));  // GetSystemEvent
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, notif_h);
        auto uid = services.DefaultUserId();
        CHECK(SendIpc(kernel, ctx, accsu_h, IpcRequestBuilder().SetCommand(205).Push(uid), resp));  // GetProfileEditor
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle prof_ed_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, prof_ed_h, IpcRequestBuilder().SetCommand(1), resp));  // GetBase
        CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 0x38);
        CHECK(std::strcmp(reinterpret_cast<const char*>(resp.raw_data.data() + 0x18), "WasmNX") == 0);
        close_handle(kernel, ctx, prof_ed_h);
        close_handle(kernel, ctx, accsu_h);

        // mii:e -> GetDatabaseService: a random Mii can be saved, listed, moved to other programs and deleted
        Handle miie_h = GetService(kernel, ctx, sm_h, "mii:e");
        CHECK(SendIpc(kernel, ctx, miie_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle miidb_h = resp.move_handles[0];
        const auto saved_miis = [&] {
            CHECK(SendIpc(kernel, ctx, miidb_h, IpcRequestBuilder().SetCommand(2).Push<u32>(1), resp));
            u32 count = 0;
            CHECK(resp.result.IsSuccess() && resp.ReadOut(0, count));
            return count;
        };
        CHECK(saved_miis() == 0);
        mii::CharInfo made{};
        for (u32 i = 0; i < 200; ++i) {
            CHECK(SendIpc(kernel, ctx, miidb_h,
                          IpcRequestBuilder().SetCommand(6).Push<u32>(i % 4).Push<u32>(i % 3).Push<u32>(i % 4), resp));
            CHECK(resp.result.IsSuccess() && resp.ReadOut(0, made) && mii::IsValid(made));
        }
        CHECK(mii::ToCharInfo(mii::ToCoreData(made), made.create_id) == made);
        CHECK(SendIpc(kernel, ctx, miidb_h, IpcRequestBuilder().SetCommand(26).Push(made), resp));  // Append
        CHECK(resp.result.IsSuccess() && saved_miis() == 1);
        const VAddr mii_buf_va = abi::kHeapRegionBase + 0x26000;
        CHECK(SendIpc(kernel, ctx, miidb_h,
                      IpcRequestBuilder().SetCommand(9).Push<u32>(1).AddRecvBuffer(mii_buf_va, 0x44 * 4), resp));
        mii::StoreData store{};
        CHECK(resp.result.IsSuccess() && mem.ReadBytes(mii_buf_va, &store, sizeof(store)));
        CHECK(mii::HasValidDataCrc(store) && mii::ToCharInfo(store).fields == made.fields);
        CHECK(SendIpc(kernel, ctx, miidb_h, IpcRequestBuilder().SetCommand(13).Push(store), resp));  // AddOrReplace
        CHECK(resp.result.IsSuccess() && saved_miis() == 1);

        const std::string with_mii = services.ExportSystemSettingsJson();
        CHECK(SendIpc(kernel, ctx, miidb_h, IpcRequestBuilder().SetCommand(14).Push(store.create_id), resp));  // Delete
        CHECK(resp.result.IsSuccess() && saved_miis() == 0);
        CHECK(services.ApplySystemSettingsJson(with_mii) && saved_miis() == 1);
        store.core.bytes[0] ^= 1;
        CHECK(SendIpc(kernel, ctx, miidb_h, IpcRequestBuilder().SetCommand(13).Push(store), resp));
        CHECK(!resp.result.IsSuccess());
        close_handle(kernel, ctx, miidb_h);
        close_handle(kernel, ctx, miie_h);

        // psm -> GetBatteryChargePercentage (100), GetChargerType (1), OpenSession -> BindStateChangeEvent
        Handle psm_h = GetService(kernel, ctx, sm_h, "psm");
        CHECK(SendIpc(kernel, ctx, psm_h, IpcRequestBuilder().SetCommand(0), resp));
        u32 pct = 0, chg = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, pct) && pct == 100);
        CHECK(SendIpc(kernel, ctx, psm_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, chg) && chg == 1);
        CHECK(SendIpc(kernel, ctx, psm_h, IpcRequestBuilder().SetCommand(7), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle psm_sess_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, psm_sess_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, psm_sess_h);
        close_handle(kernel, ctx, psm_h);

        // lbl -> GetCurrentBrightnessSetting (1.0f), IsVrModeEnabled (0)
        Handle lbl_h = GetService(kernel, ctx, sm_h, "lbl");
        CHECK(SendIpc(kernel, ctx, lbl_h, IpcRequestBuilder().SetCommand(3), resp));
        f32 bright = 0.0f;
        u8 vr = 1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, bright) && bright == 1.0f);
        CHECK(SendIpc(kernel, ctx, lbl_h, IpcRequestBuilder().SetCommand(28), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, vr) && vr == 0);
        close_handle(kernel, ctx, lbl_h);

        // hid:sys -> AcquireHomeButtonEventHandle (101) + GetUniquePadIds (703)
        Handle hidsys_h = GetService(kernel, ctx, sm_h, "hid:sys");
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(101).SetSendPid(true).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        VAddr pads_va = abi::kHeapRegionBase + 0x27000;
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(703).AddRecvStatic(pads_va, 64), resp));
        i64 pad_cnt = -1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, pad_cnt) && pad_cnt == 0);
        close_handle(kernel, ctx, hidsys_h);

        // nvdrv:a -> Initialize (3)
        Handle nvdrva_h = GetService(kernel, ctx, sm_h, "nvdrv:a");
        CHECK(SendIpc(kernel, ctx, nvdrva_h, IpcRequestBuilder().SetCommand(3).Push<u32>(0), resp));
        u32 nv_res = 1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, nv_res) && nv_res == 0);
        close_handle(kernel, ctx, nvdrva_h);
    }

    close_handle(kernel, ctx, sm_h);
    std::printf("  PASS\n");
}

void TestVgcAndQlaunchRuntime() {
    std::printf("[Test] VGC ns:am2, SvcSleepThread, SystemData fsp-srv, set:sys FW 20-23.5...\n");

    // 1. SvcSleepThread, SvcWaitProcessWideKeyAtomic/Signal, SvcSignalEvent quirk, SvcGetInfo(20)
    {
        GuestMemory mem(16 * 1024 * 1024);
        HorizonKernel kernel(mem);
        kernel.Process().SetProgramId(0x0100000000001000ULL);  // qlaunch (system applet)

        Handle main_h = kInvalidHandle;
        std::shared_ptr<KThread> main_t;
        CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x20000, 44, 0, main_h, &main_t).IsSuccess());
        main_t->SetState(ThreadState::Running);
        abi::CpuContext* ctx = mem.GetCpuContext(main_t->Slot());
        CHECK(ctx != nullptr);

        // Positive ns sleep -> ThreadState::Waiting + IsSleeping() + HaltReason::Yield
        ctx->halt_reason = 0;
        ctx->x[0] = 10'000'000ULL;  // 10 ms
        kernel.DispatchSvc(ctx, 0x0B);
        CHECK(ctx->halt_reason == static_cast<u32>(abi::HaltReason::Yield));
        CHECK(main_t->State() == ThreadState::Waiting);
        CHECK(main_t->IsSleeping());
        kernel.PollWaitingThreads();
        CHECK(kernel.MsUntilNextDeadline() >= 0.0 && kernel.MsUntilNextDeadline() <= 10.0);

        // PollWaitingThreads(expire_earliest_timeout_if_stalled=true) wakes sleeping thread
        CHECK(kernel.PollWaitingThreads(true) >= 1);
        CHECK(main_t->State() == ThreadState::Running);
        CHECK(!main_t->IsSleeping());
        kernel.PollWaitingThreads();
        CHECK(kernel.MsUntilNextDeadline() < 0.0);

        // Zero / negative ns -> cooperative yield while staying Running
        for (i64 yield_arg : {0LL, -1LL, -2LL}) {
            ctx->halt_reason = 0;
            ctx->x[0] = static_cast<u64>(yield_arg);
            kernel.DispatchSvc(ctx, 0x0B);
            CHECK(ctx->halt_reason == static_cast<u32>(abi::HaltReason::Yield));
            CHECK(main_t->State() == ThreadState::Running);
            CHECK(!main_t->IsSleeping());
        }

        // SvcSignalEvent invalid handle quirk: kSuccess for system applet (01000000000010xx),
        // kInvalidHandle for retail application
        ctx->x[0] = kInvalidHandle;
        kernel.DispatchSvc(ctx, 0x11);
        CHECK(Result{static_cast<u32>(ctx->x[0])}.IsSuccess());

        kernel.Process().SetProgramId(0x01009AA000FAA000ULL);  // Retail title
        ctx->x[0] = kInvalidHandle;
        kernel.DispatchSvc(ctx, 0x11);
        CHECK(Result{static_cast<u32>(ctx->x[0])} == svc_result::kInvalidHandle);
        kernel.Process().SetProgramId(0x0100000000001000ULL);

        // SvcWaitProcessWideKeyAtomic / SvcSignalProcessWideKey cv_key flag maintenance
        CHECK(mem.MapPages(abi::kHeapRegionBase, 0x10000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
        const VAddr mtx_va = abi::kHeapRegionBase + 0x100;
        const VAddr cv_va  = abi::kHeapRegionBase + 0x104;
        CHECK(mem.Write<u32>(mtx_va, main_h));
        CHECK(mem.Write<u32>(cv_va, 0u));

        ctx->halt_reason = 0;
        ctx->x[0] = mtx_va;
        ctx->x[1] = cv_va;
        ctx->x[2] = main_h;
        ctx->x[3] = static_cast<u64>(-1LL);
        kernel.DispatchSvc(ctx, 0x1C);
        CHECK(main_t->State() == ThreadState::Waiting);
        CHECK(mem.ReadOr<u32>(cv_va) == 1u);

        // Create second thread to signal the process-wide key
        Handle t2_h = kInvalidHandle;
        std::shared_ptr<KThread> t2;
        CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x40000, 44, 0, t2_h, &t2).IsSuccess());
        t2->SetState(ThreadState::Running);
        abi::CpuContext* ctx2 = mem.GetCpuContext(t2->Slot());
        ctx2->x[0] = cv_va;
        ctx2->x[1] = 1;
        kernel.DispatchSvc(ctx2, 0x1D);
        CHECK(Result{static_cast<u32>(ctx2->x[0])}.IsSuccess());
        CHECK(main_t->State() == ThreadState::Running);
        CHECK(mem.ReadOr<u32>(cv_va) == 0u);

        // A wait that times out returns without the mutex: userspace locks it again itself.
        for (i64 timeout_ns : {0LL, 1'000'000LL}) {
            CHECK(mem.Write<u32>(mtx_va, main_h));
            ctx->halt_reason = 0;
            ctx->x[0] = mtx_va;
            ctx->x[1] = cv_va;
            ctx->x[2] = main_h;
            ctx->x[3] = static_cast<u64>(timeout_ns);
            t2->SetState(ThreadState::Waiting);
            kernel.DispatchSvc(ctx, 0x1C);
            if (timeout_ns != 0) CHECK(kernel.PollWaitingThreads(true) >= 1);
            t2->SetState(ThreadState::Running);
            CHECK(main_t->State() == ThreadState::Running);
            CHECK(Result{static_cast<u32>(ctx->x[0])} == svc_result::kTimedOut);
            CHECK(mem.ReadOr<u32>(mtx_va) == 0u);
            CHECK(mem.ReadOr<u32>(cv_va) == 0u);
        }

        // SvcGetInfo(20) UserExceptionContextAddress maps a readable/writable page
        ctx->x[1] = 20;
        ctx->x[2] = 0;
        ctx->x[3] = 0;
        kernel.DispatchSvc(ctx, 0x29);
        CHECK(Result{static_cast<u32>(ctx->x[0])}.IsSuccess());
        const VAddr exc_va = ctx->x[1];
        CHECK(exc_va != 0);
        CHECK(mem.Write<u64>(exc_va, 0x123456789ABCDEF0ULL));
        CHECK(mem.ReadOr<u64>(exc_va) == 0x123456789ABCDEF0ULL);
    }

    // 2. VGC Inserted vs Not-Inserted ns:am2, SystemData fsp-srv, set:sys FW 20-23.5
    {
        GuestMemory mem(32 * 1024 * 1024);
        HorizonKernel kernel(mem, 0x0100000000001000ULL);
        HorizonServices services(kernel, ServiceProfile::SystemApplet);

        CHECK(mem.MapPages(abi::kHeapRegionBase, 0x200000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
        Handle main_h = kInvalidHandle;
        std::shared_ptr<KThread> main_t;
        CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h, &main_t).IsSuccess());
        main_t->SetState(ThreadState::Running);
        abi::CpuContext* ctx = mem.GetCpuContext(main_t->Slot());

        auto close_handle = [](HorizonKernel& k, abi::CpuContext* c, Handle h) {
            c->x[0] = h;
            k.DispatchSvc(c, 0x16);
        };

        // Connect sm:
        VAddr sm_name_va = abi::kHeapRegionBase + 0x100;
        CHECK(mem.WriteBytes(sm_name_va, "sm:", 4));
        ctx->x[1] = sm_name_va;
        kernel.DispatchSvc(ctx, 0x1F);
        CHECK(Result{static_cast<u32>(ctx->x[0])}.IsSuccess());
        Handle sm_h = static_cast<Handle>(ctx->x[1]);
        ParsedIpcResponse resp{};
        CHECK(SendIpc(kernel, ctx, sm_h, IpcRequestBuilder().SetCommand(0).SetSendPid(true).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess());

        // Register 1 Inserted VGC (last_updated=200) + 1 Not-Inserted/Ejected VGC (last_updated=300)
        constexpr u64 kTidInserted = 0x01009AA000FAA000ULL;
        constexpr u64 kTidEjected  = 0x01009AA000FAB000ULL;
        std::vector<u8> icon_ins = {0xFF, 0xD8, 0xFF, 0xE0, 0x11, 0x22, 0xFF, 0xD9};
        std::vector<u8> icon_ej  = {0xFF, 0xD8, 0xFF, 0xE0, 0x33, 0x44, 0x55, 0xFF, 0xD9};

        InstalledTitleEntry ins{};
        ins.title_id = kTidInserted;
        ins.version = 0x70000u;
        ins.vgc_inserted = true;
        ins.last_updated = 200;
        ins.name = "Sonic Mania";
        ins.author = "Sega";
        ins.display_version = "1.0.4";
        ins.icon_jpeg = icon_ins;
        services.RegisterTitle(std::move(ins));

        InstalledTitleEntry ej{};
        ej.title_id = kTidEjected;
        ej.version = 0x50000u;
        ej.vgc_inserted = false;
        ej.last_updated = 300;
        ej.name = "Ejected VGC Demo";
        ej.author = "WasmNX";
        ej.display_version = "2.0.0";
        ej.icon_jpeg = icon_ej;
        services.RegisterTitle(std::move(ej));

        Handle nsam2_h = GetService(kernel, ctx, sm_h, "ns:am2");
        CHECK(nsam2_h != kInvalidHandle);

        // IReadOnlyApplicationRecordInterface (cmd 7991) -> cmd 3 ListApplicationRecord (FW 20+)
        CHECK(SendIpc(kernel, ctx, nsam2_h, IpcRequestBuilder().SetCommand(7991), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ro_rec_h = resp.move_handles[0];

        VAddr rec_va = abi::kHeapRegionBase + 0x20000;
        CHECK(SendIpc(kernel, ctx, ro_rec_h,
                      IpcRequestBuilder().SetCommand(3).Push<i32>(0).AddRecvBuffer(rec_va, 0x18 * 4),
                      resp));
        i32 rec_cnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, rec_cnt) && rec_cnt == 2);
        // Sorted descending by last_updated: Ejected (300, event=5) then Inserted (200, event=3)
        CHECK(mem.ReadOr<u64>(rec_va + 0x00) == kTidEjected);
        CHECK(mem.ReadOr<u8>(rec_va + 0x08) == 5u);
        CHECK(mem.ReadOr<i64>(rec_va + 0x10) == 300);
        CHECK(mem.ReadOr<u64>(rec_va + 0x18) == kTidInserted);
        CHECK(mem.ReadOr<u8>(rec_va + 0x20) == 3u);
        CHECK(mem.ReadOr<i64>(rec_va + 0x28) == 200);
        close_handle(kernel, ctx, ro_rec_h);

        // IApplicationManagerInterface (cmd 7996) -> GetApplicationView V20 (cmd 1706, 0x58B)
        // and GetApplicationViewWithPromotionInfo V20 (cmd 1704, 0x78B)
        CHECK(SendIpc(kernel, ctx, nsam2_h, IpcRequestBuilder().SetCommand(7996), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle app_man_h = resp.move_handles[0];

        VAddr tids_va = abi::kHeapRegionBase + 0x21000;
        VAddr v20_va  = abi::kHeapRegionBase + 0x22000;
        VAddr v20p_va = abi::kHeapRegionBase + 0x23000;
        CHECK(mem.Write<u64>(tids_va + 0, kTidInserted));
        CHECK(mem.Write<u64>(tids_va + 8, kTidEjected));

        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(1706).AddSendBuffer(tids_va, 16).AddRecvBuffer(v20_va, 0x58 * 2),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<u64>(v20_va + 0x00) == kTidInserted);
        CHECK(mem.ReadOr<u32>(v20_va + 0x08) == 0x70000u);
        CHECK(mem.ReadOr<u32>(v20_va + 0x0C) == 0x0E401F17u);
        CHECK(mem.ReadOr<u64>(v20_va + 0x58 + 0x00) == kTidEjected);
        CHECK(mem.ReadOr<u32>(v20_va + 0x58 + 0x08) == 0x50000u);
        CHECK(mem.ReadOr<u32>(v20_va + 0x58 + 0x0C) == 0x0C001F17u);

        CHECK(SendIpc(kernel, ctx, app_man_h,
                      IpcRequestBuilder().SetCommand(1704).AddSendBuffer(tids_va, 16).AddRecvBuffer(v20p_va, 0x78 * 2),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<u64>(v20p_va + 0x00) == kTidInserted);
        CHECK(mem.ReadOr<u32>(v20p_va + 0x0C) == 0x0E401F17u);
        CHECK(mem.ReadOr<u64>(v20p_va + 0x78 + 0x00) == kTidEjected);
        CHECK(mem.ReadOr<u32>(v20p_va + 0x78 + 0x0C) == 0x0C001F17u);

        // FW 20-23.5 VGC cmds (4022, 4088, 4023, 4042, 3250, 3251, 3261)
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(4022), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(4088), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(4042), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1 && resp.move_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, resp.move_handles[0]);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(3250), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        CHECK(SendIpc(kernel, ctx, app_man_h, IpcRequestBuilder().SetCommand(3261), resp));
        u8 b3261 = 1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, b3261) && b3261 == 0);

        // IReadOnlyApplicationControlDataInterface (cmd 7989) -> cmd 5 (V2), cmd 19/23 (V3), cmd 10/13 (tmem)
        CHECK(SendIpc(kernel, ctx, nsam2_h, IpcRequestBuilder().SetCommand(7989), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ro_ctrl_h = resp.move_handles[0];

        VAddr ctrl_va = abi::kHeapRegionBase + 0x40000;
        // cmd 19 (GetApplicationControlData3) with flag1=1 on Ejected VGC
        u64 arg0_flag1 = (1ULL << 8) | 1ULL;  // source=1, flag1=1
        CHECK(SendIpc(kernel, ctx, ro_ctrl_h,
                      IpcRequestBuilder().SetCommand(19).Push<u64>(arg0_flag1).Push<u64>(kTidEjected).AddRecvBuffer(ctrl_va, 0x8000),
                      resp));
        CHECK(resp.result.IsSuccess());
        u32 out_fa = 0, out_fb = 0, out_sz = 0;
        CHECK(resp.ReadOut(0, out_fa) && out_fa == 0x10001u);
        CHECK(resp.ReadOut(4, out_fb) && out_fb == 0x10001u);
        CHECK(resp.ReadOut(8, out_sz) && out_sz == 0x4000u + icon_ej.size());
        std::vector<u8> got_ej_icon(icon_ej.size());
        CHECK(mem.ReadBytes(ctrl_va + 0x4000, got_ej_icon.data(), got_ej_icon.size()));
        CHECK(got_ej_icon == icon_ej);

        // cmd 5 (GetApplicationControlData2) with flag1=1 on Inserted VGC
        CHECK(SendIpc(kernel, ctx, ro_ctrl_h,
                      IpcRequestBuilder().SetCommand(5).Push<u64>(arg0_flag1).Push<u64>(kTidInserted).AddRecvBuffer(ctrl_va, 0x8000),
                      resp));
        u64 packed_v2 = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, packed_v2));
        CHECK((packed_v2 >> 32) == 0x4000u + icon_ins.size());
        CHECK((packed_v2 & 0xFFu) == 1u);

        // cmd 10 (ListApplicationIcon) & cmd 13 (ListApplicationTitle) via KTransferMemory
        VAddr tmem_va = abi::kHeapRegionBase + 0x60000;
        ctx->x[1] = tmem_va;
        ctx->x[2] = 0x10000;
        ctx->x[3] = static_cast<u32>(MemoryPermission::ReadWrite);
        kernel.DispatchSvc(ctx, 0x15);  // SvcCreateTransferMemory
        CHECK(Result{static_cast<u32>(ctx->x[0])}.IsSuccess());
        Handle tmem_h = static_cast<Handle>(ctx->x[1]);

        CHECK(SendIpc(kernel, ctx, ro_ctrl_h,
                      IpcRequestBuilder().SetCommand(10).AddSendBuffer(tids_va, 16).AddCopyHandle(tmem_h),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1 && resp.move_handles.size() == 1);
        CHECK(mem.ReadOr<u64>(tmem_va + 0x00) == 2ULL);
        CHECK(mem.ReadOr<u64>(tmem_va + 0x08) == icon_ins.size());
        CHECK(mem.ReadOr<u64>(tmem_va + 0x10) == icon_ej.size());
        std::vector<u8> tmem_icon0(icon_ins.size()), tmem_icon1(icon_ej.size());
        CHECK(mem.ReadBytes(tmem_va + 0x18, tmem_icon0.data(), tmem_icon0.size()));
        CHECK(mem.ReadBytes(tmem_va + 0x18 + icon_ins.size(), tmem_icon1.data(), tmem_icon1.size()));
        CHECK(tmem_icon0 == icon_ins && tmem_icon1 == icon_ej);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, resp.move_handles[0]);

        CHECK(SendIpc(kernel, ctx, ro_ctrl_h,
                      IpcRequestBuilder().SetCommand(13).AddSendBuffer(tids_va, 16).AddCopyHandle(tmem_h),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1 && resp.move_handles.size() == 1);
        char t0_name[32]{}, t1_name[32]{};
        CHECK(mem.ReadBytes(tmem_va + 0x000, t0_name, sizeof(t0_name)));
        CHECK(mem.ReadBytes(tmem_va + 0x300, t1_name, sizeof(t1_name)));
        CHECK(std::strcmp(t0_name, "Sonic Mania") == 0);
        CHECK(std::strcmp(t1_name, "Ejected VGC Demo") == 0);
        close_handle(kernel, ctx, resp.copy_handles[0]);
        close_handle(kernel, ctx, resp.move_handles[0]);
        close_handle(kernel, ctx, tmem_h);

        close_handle(kernel, ctx, ro_ctrl_h);
        close_handle(kernel, ctx, app_man_h);
        close_handle(kernel, ctx, nsam2_h);

        // fsp-srv OpenDataStorageByDataId (cmd 202) + OpenSaveDataInfoReaderBySaveDataSpaceId (cmd 61)
        const std::vector<u8> sysdata_payload = {'S', 'Y', 'S', 'D', 'A', 'T', 'A', '!'};
        services.SetSystemDataRomFsProvider([&](u64 data_id) -> std::shared_ptr<fs::IStorage> {
            if (data_id == 0x010000000000081EULL) {
                return std::make_shared<fs::MemoryStorage>(sysdata_payload);
            }
            return nullptr;
        });
        Handle fsp_h = GetService(kernel, ctx, sm_h, "fsp-srv");
        CHECK(fsp_h != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, fsp_h,
                      IpcRequestBuilder().SetCommand(202).Push<u64>(3ULL).Push<u64>(0x010000000000081EULL),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle st_h = resp.move_handles[0];
        VAddr rd_va = abi::kHeapRegionBase + 0x80000;
        CHECK(SendIpc(kernel, ctx, st_h,
                      IpcRequestBuilder().SetCommand(0).Push<i64>(0).Push<i64>(8).AddRecvBuffer(rd_va, 8),
                      resp));
        CHECK(resp.result.IsSuccess());
        std::vector<u8> got_sd(8);
        CHECK(mem.ReadBytes(rd_va, got_sd.data(), 8) && got_sd == sysdata_payload);
        close_handle(kernel, ctx, st_h);

        CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetCommand(61).Push<u8>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle sdir_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sdir_h, IpcRequestBuilder().SetCommand(0).AddRecvBuffer(rd_va, 0x60), resp));
        i64 sd_cnt = -1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, sd_cnt) && sd_cnt == 0);
        close_handle(kernel, ctx, sdir_h);
        close_handle(kernel, ctx, fsp_h);

        // set:sys GetInitialLaunchSettings (cmd 75) + GetEulaVersions (cmd 21)
        Handle setsys_h = GetService(kernel, ctx, sm_h, "set:sys");
        CHECK(setsys_h != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(75), resp));
        CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 0x20);
        u32 init_flags = 0;
        CHECK(resp.ReadOut(0, init_flags) && init_flags == 0x00010101u);

        VAddr eula_va = abi::kHeapRegionBase + 0x81000;
        CHECK(SendIpc(kernel, ctx, setsys_h,
                      IpcRequestBuilder().SetCommand(21).AddRecvBuffer(eula_va, 0x30 * 5),
                      resp));
        i32 eula_cnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, eula_cnt) && eula_cnt == 5);
        CHECK(mem.ReadOr<u32>(eula_va + 0x00) == 0x7FFF0000u);
        close_handle(kernel, ctx, setsys_h);

        close_handle(kernel, ctx, sm_h);
    }

    // 3. ServiceProfile::Application isolation check (privileged applet services remain hidden)
    {
        GuestMemory mem(8 * 1024 * 1024);
        HorizonKernel kernel(mem, 0x01009AA000FAA000ULL);
        HorizonServices services(kernel, ServiceProfile::Application);
        CHECK(!services.AllowSystemAppletServices());
        CHECK(!kernel.HasService("ns:vm"));
        CHECK(!kernel.HasService("stpl:sys"));
        CHECK(!kernel.HasService("news:p"));
        CHECK(!kernel.HasService("appletAE"));
        CHECK(kernel.HasService("appletOE"));
        CHECK(kernel.HasService("fsp-srv"));
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 9: Pure-C++20 RSA-2048 OAEP-SHA256 Personalized Ticket Decryption
// ============================================================================
void TestPersonalizedTicketRsaOaep() {
    std::printf("[Test 9] RSA-2048 OAEP-SHA256 Personalized Ticket Decryption...\n");

    auto parse_hex = [](std::string_view hex, u8* out, std::size_t n) {
        CHECK(hex.size() == n * 2);
        auto hv = [](char c) -> u8 {
            if (c >= '0' && c <= '9') return static_cast<u8>(c - '0');
            if (c >= 'a' && c <= 'f') return static_cast<u8>(c - 'a' + 10);
            if (c >= 'A' && c <= 'F') return static_cast<u8>(c - 'A' + 10);
            std::abort();
        };
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = static_cast<u8>((hv(hex[i * 2]) << 4) | hv(hex[i * 2 + 1]));
        }
    };

    // Purely synthetic 2048-bit RSA test keypair (generated from deterministic test primes, non-secret)
    constexpr std::string_view kTestN =
        "d8b2ea86c3d6d366dfdf00b214f4c7c7845a11d657cdb7956c41bc1f16540eb1"
        "ed1a967f41e0c42b44c443fd065f61303a1203f3c6d74c5735329ef4488de057"
        "1ac25322c86dec497eb0859368c67f700dd64b95bb935b21f09da3f45225fa51"
        "23d21cc3c7cd950cde764430f0a5f48eea36ace39de0fee26cce9f70306dcfe1"
        "35302746b61f04baac739a9efb39cdccee3ab42348568656dc20eb9e4c6d425c"
        "60d0c42925910038f4439016780095589cff9e0cf195631d0f757786e0449a90"
        "961f23386ae0e29b44146a04341a3b44a941f60b6cb0ed26c3949e053464b6f8"
        "43f9ac7df09fd027349f50a50b1e38b7d586b3340558015f44dd918e03b0a21b";
    constexpr std::string_view kTestD =
        "09cdc6688471b2acc3d21e00f08bc682134dd3e2c3a42dfb17a3bdb416598534"
        "ad8a7766987f67c0a162d3c49dc630ea72a62001a66c552ad8e04a6ab8e19a55"
        "b6833629abb1b56ff9c858b2bb99c76835680d915fa4220a5e0d73be78fcf8df"
        "34e4aba27be6a428a9e3e5dfe4f34d262e187d27eb1ba3cc70a9c472d9ee0dea"
        "881ec4fc06e9c0b377595d846ce088503ce7db5da55014a884499fe57f73189c"
        "9160c9538dba084744ba0cc779a5f4634eb937209247ac2eaf6bcf785295115f"
        "a7722dc7b5c3f455511bf716052bd9d1ecac2f0699925400efc02e76c5c2d2d2"
        "ba8b82aa986eb65866d9ad2bccf37e24685b860b78e1d337c13cc5207e2e7b21";
    constexpr std::string_view kTestCt =
        "6eacd1ac4ffeb5bddebb4f6e966e425e666d6f5b97dc3aa159a1e937c6fb3eba"
        "d7c7e77560d78f0eef80b8293203ed3558c8628e3268148e573853113d5beaef"
        "31147cdf4b2114690a20060419e4b977a22813acda64dd2a6af16682cb4329bf"
        "3cd596a0c21834986dc74ab18ef94c9da58f61a12646104379b0b8ebc4d3ffde"
        "08ed8b1c5c4af8600b74b0d668828cf668f92f89d8b25fa76b0c4de24db93838"
        "ec7526ce5ed7884a5c0310ebfeaf0d4ee6b806c4c6e485e488b6039713ccd833"
        "e28a35e01d2dfd444b5f1b13f42baff7621889008274c0cd27a86865653d10e4"
        "4485a8a9ac083fdd294058553949c3db745210d4fafe4f80b3fe05e66a89bc4a";

    fs::Rsa2048Block mod{}, priv_exp{}, ct{};
    parse_hex(kTestN, mod.data(), 256);
    parse_hex(kTestD, priv_exp.data(), 256);
    parse_hex(kTestCt, ct.data(), 256);

    const fs::Key128 expected_enc_tk = {
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff
    };

    // 1. Direct OAEP-SHA256 decryption test
    fs::Key128 decrypted_block{};
    std::size_t dec_len = 0;
    CHECK(fs::Rsa2048OaepSha256Decrypt(ct, priv_exp, mod,
                                       decrypted_block.data(), decrypted_block.size(), dec_len));
    CHECK(dec_len == 16);
    CHECK(decrypted_block == expected_enc_tk);

    // 2. Corrupt ciphertext must fail cleanly
    fs::Rsa2048Block bad_ct = ct;
    bad_ct[128] ^= 0x01;
    CHECK(!fs::Rsa2048OaepSha256Decrypt(bad_ct, priv_exp, mod,
                                        decrypted_block.data(), decrypted_block.size(), dec_len));

    // 3. Build a synthetic personalized RSA-2048 ticket (sig=0x00010004, title_key_type=1)
    std::vector<u8> tik(0x2C0, 0);
    const u32 sig_type = 0x00010004u;
    std::memcpy(tik.data(), &sig_type, 4);
    u8* body = tik.data() + 0x140;
    std::memcpy(body, "Root-CA00000003-XS00000024", 26);
    std::memcpy(body + 0x040, ct.data(), ct.size());
    body[0x140] = 2;  // format_version
    body[0x141] = 1;  // personalized
    body[0x145] = 0;  // key_gen 0
    const fs::Key128 rid = {
        0x01, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    };
    std::memcpy(body + 0x160, rid.data(), 16);

    const std::string tkek00_hex = "0102030405060708090a0b0c0d0e0f10";
    fs::Key128 tkek00{};
    parse_hex(tkek00_hex, tkek00.data(), 16);
    fs::Key128 expected_plain_tk{};
    fs::Aes128EcbDecrypt(tkek00, expected_enc_tk.data(), expected_plain_tk.data(), 16);

    // 3a. KeyStore using direct eticket_rsa_keypair
    {
        const std::string kp_hex = std::string(kTestD) + std::string(kTestN) + "00010001000000000000000000000000";
        const std::string prod_text =
            "header_key = 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\n"
            "titlekek_00 = " + tkek00_hex + "\n"
            "eticket_rsa_keypair = " + kp_hex + "\n";
        fs::KeyStore ks;
        CHECK(ks.LoadProdKeysText(prod_text));
        CHECK(ks.ParseAndAddTicket(tik));
        auto got = ks.GetTitleKey(rid, 0);
        CHECK(got.has_value());
        CHECK(*got == expected_plain_tk);
    }

    // 3b. KeyStore deriving eticket_rsa_keypair from eticket_extended_kek + eticket_rsa_kek
    {
        fs::Key128 kek = { 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80,
                           0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x01 };
        std::array<u8, 16> iv = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        std::array<u8, 560> plain_ext{};
        std::memcpy(plain_ext.data(), priv_exp.data(), 256);
        std::memcpy(plain_ext.data() + 256, mod.data(), 256);
        plain_ext[512] = 0x00; plain_ext[513] = 0x01; plain_ext[514] = 0x00; plain_ext[515] = 0x01;
        std::array<u8, 576> enc_ext{};
        std::memcpy(enc_ext.data(), iv.data(), 16);
        fs::Aes128CtrCrypt(kek, iv.data(), plain_ext.data(), enc_ext.data() + 16, plain_ext.size());

        auto to_hex = [](const u8* p, std::size_t len) {
            static constexpr char kHex[] = "0123456789abcdef";
            std::string s;
            s.reserve(len * 2);
            for (std::size_t i = 0; i < len; ++i) {
                s.push_back(kHex[p[i] >> 4]);
                s.push_back(kHex[p[i] & 0xF]);
            }
            return s;
        };

        const std::string prod_text =
            "header_key = 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\n"
            "titlekek_00 = " + tkek00_hex + "\n"
            "eticket_rsa_kek = " + to_hex(kek.data(), 16) + "\n"
            "eticket_extended_kek = " + to_hex(enc_ext.data(), enc_ext.size()) + "\n";
        fs::KeyStore ks;
        CHECK(ks.LoadProdKeysText(prod_text));
        CHECK(ks.ParseAndAddTicket(tik));
        auto got = ks.GetTitleKey(rid, 0);
        CHECK(got.has_value());
        CHECK(*got == expected_plain_tk);
    }

    // 3c. Multi-console prod.keys: wrong console first, matching console second (eticket_rsa_keypair_01)
    {
        std::string wrong_n(kTestN);
        wrong_n[10] = (wrong_n[10] == '0') ? '1' : '0';
        const std::string wrong_kp_hex = std::string(kTestD) + wrong_n + "00010001000000000000000000000000";
        const std::string right_kp_hex = std::string(kTestD) + std::string(kTestN) + "00010001000000000000000000000000";
        const std::string prod_text =
            "header_key = 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\n"
            "titlekek_00 = " + tkek00_hex + "\n"
            "eticket_rsa_keypair = " + wrong_kp_hex + "\n"
            "eticket_rsa_keypair_01 = " + right_kp_hex + "\n";
        fs::KeyStore ks;
        CHECK(ks.LoadProdKeysText(prod_text));
        CHECK(ks.ParseAndAddTicket(tik));
        auto got = ks.GetTitleKey(rid, 0);
        CHECK(got.has_value());
        CHECK(*got == expected_plain_tk);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 10: Mutable System Settings (set / set:sys), RTC / TimeZone (time:s),
//          TimeSharedMemory live sync, and JSON persistence round-trip
// ============================================================================
void TestSystemSettingsAndRtcTimeZone() {
    std::printf("[Test 10] Mutable System Settings (set/set:sys) + RTC/TimeZone (time:s) + JSON Bridge...\n");

    GuestMemory mem(32ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000001000ULL);
    HorizonServices services(kernel, ServiceProfile::SystemApplet);

    CHECK(mem.MapPages(abi::kHeapRegionBase, 0x200000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
    Handle main_h = kInvalidHandle;
    std::shared_ptr<KThread> main_t;
    CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h, &main_t).IsSuccess());
    main_t->SetState(ThreadState::Running);
    abi::CpuContext* ctx = mem.GetCpuContext(main_t->Slot());

    Handle sm_h = ConnectSm(kernel, ctx);
    Handle set_h = GetService(kernel, ctx, sm_h, "set");
    Handle setsys_h = GetService(kernel, ctx, sm_h, "set:sys");
    Handle times_h = GetService(kernel, ctx, sm_h, "time:s");
    CHECK(set_h != kInvalidHandle && setsys_h != kInvalidHandle && times_h != kInvalidHandle);

    ParsedIpcResponse resp{};
    VAddr scratch = abi::kHeapRegionBase + 0x20000;

    // 1. Verify initial defaults & clean dirty flag
    CHECK(!services.IsSettingsDirty());
    CHECK(!services.ConsumeSettingsDirty());
    {
        u64 lang = 0;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, lang));
        CHECK(std::memcmp(&lang, "en-US", 5) == 0);

        i32 reg = -1;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(4), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, reg) && reg == 1);

        i32 cnt1 = 0, cnt2 = 0;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(3), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, cnt1) && cnt1 == 15);
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(6), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, cnt2) && cnt2 == 20);

        VAddr langs_va = scratch + 0x0000;
        CHECK(SendIpc(kernel, ctx, set_h,
                      IpcRequestBuilder().SetCommand(5).AddRecvBuffer(langs_va, 20 * 8), resp));
        i32 got_cnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_cnt) && got_cnt == 20);
        u64 lang0 = mem.ReadOr<u64>(langs_va + 0);
        u64 lang17 = mem.ReadOr<u64>(langs_va + 17 * 8);
        CHECK(std::memcmp(&lang0, "ja", 2) == 0);
        CHECK(std::memcmp(&lang17, "pt-BR", 5) == 0);

        u64 made_zh = 0;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(2).Push<i32>(15), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, made_zh));
        CHECK(std::memcmp(&made_zh, "zh-Hans", 7) == 0);
    }

    // 2. Mutable set:sys commands + dirty flag triggering
    {
        // ColorSetId (cmd 24 -> cmd 23)
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(24).Push<u32>(0), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());
        CHECK(!services.ConsumeSettingsDirty());
        u32 color_set = 99;
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(23), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, color_set) && color_set == 0);

        // SetLanguageCode (cmd 0) -> visible via set::GetLanguageCode
        u64 ja_code = HorizonServices::PackLanguageCode("ja");
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(0).Push<u64>(ja_code), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());
        u64 got_lang = 0;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_lang) && got_lang == ja_code);

        // SetRegionCode (cmd 57) -> visible via set::GetRegionCode
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(57).Push<i32>(2), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());
        i32 got_reg = -1;
        CHECK(SendIpc(kernel, ctx, set_h, IpcRequestBuilder().SetCommand(4), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_reg) && got_reg == 2);

        // SetDeviceNickName (cmd 78, 0x80B InBuf) -> GetDeviceNickName (cmd 77) & set::cmd 11
        VAddr nick_in_va = scratch + 0x1000;
        VAddr nick_out_va = scratch + 0x1100;
        std::array<char, 0x80> new_nick{};
        std::strcpy(new_nick.data(), "WasmNX Deck \"Pro\"");
        CHECK(mem.WriteBytes(nick_in_va, new_nick.data(), new_nick.size()));
        CHECK(SendIpc(kernel, ctx, setsys_h,
                      IpcRequestBuilder().SetCommand(78).AddSendBuffer(nick_in_va, 0x80), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());

        CHECK(SendIpc(kernel, ctx, setsys_h,
                      IpcRequestBuilder().SetCommand(77).AddRecvBuffer(nick_out_va, 0x80), resp));
        CHECK(resp.result.IsSuccess());
        char got_nick[0x80]{};
        CHECK(mem.ReadBytes(nick_out_va, got_nick, sizeof(got_nick)));
        CHECK(std::strcmp(got_nick, "WasmNX Deck \"Pro\"") == 0);

        // SetDeviceTimeZoneLocationName (cmd 54, 0x24B raw_data) -> GetDeviceTimeZoneLocationName (cmd 53)
        std::array<char, 0x24> tz_in{};
        std::strcpy(tz_in.data(), "Asia/Tokyo");
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(54).Push(tz_in), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());
        CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(53), resp));
        CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 0x24);
        CHECK(std::strcmp(reinterpret_cast<const char*>(resp.raw_data.data()), "Asia/Tokyo") == 0);
        CHECK(services.UtcOffsetSeconds() == 9 * 3600);

        // BatteryPercentageFlag (cmd 100 / 99), WirelessLan (74 / 73), Bluetooth (89 / 88),
        // Nfc (70 / 69), AutoUpdate (96 / 95), AutoTimeCorrection (61 / 60)
        auto test_bool_pair = [&](u32 set_cmd, u32 get_cmd, u8 new_val) {
            CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(set_cmd).Push<u8>(new_val), resp));
            CHECK(resp.result.IsSuccess());
            CHECK(services.ConsumeSettingsDirty());
            u8 got = 0xFF;
            CHECK(SendIpc(kernel, ctx, setsys_h, IpcRequestBuilder().SetCommand(get_cmd), resp));
            CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got) && got == new_val);
        };
        test_bool_pair(100, 99, 0);
        test_bool_pair(74, 73, 0);
        test_bool_pair(89, 88, 0);
        test_bool_pair(70, 69, 0);
        test_bool_pair(96, 95, 1);
        test_bool_pair(61, 60, 0);

        // GetSettingsItemValueSize (37) + GetSettingsItemValue (38)
        VAddr cat_va = scratch + 0x1200;
        VAddr key_va = scratch + 0x1280;
        VAddr val_va = scratch + 0x1300;
        std::array<char, 0x48> cat{};
        std::array<char, 0x48> key{};
        std::strcpy(cat.data(), "time");
        std::strcpy(key.data(), "standard_user_clock_initial_year");
        CHECK(mem.WriteBytes(cat_va, cat.data(), cat.size()));
        CHECK(mem.WriteBytes(key_va, key.data(), key.size()));
        CHECK(SendIpc(kernel, ctx, setsys_h,
                      IpcRequestBuilder().SetCommand(37)
                          .AddSendStatic(cat_va, 0x48, 0)
                          .AddSendStatic(key_va, 0x48, 1),
                      resp));
        u64 item_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, item_sz) && item_sz == 4);
        CHECK(SendIpc(kernel, ctx, setsys_h,
                      IpcRequestBuilder().SetCommand(38)
                          .AddSendStatic(cat_va, 0x48, 0)
                          .AddSendStatic(key_va, 0x48, 1)
                          .AddRecvBuffer(val_va, 8),
                      resp));
        u64 got_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_sz) && got_sz == 4);
        CHECK(mem.ReadOr<i32>(val_va) == 2023);
    }

    // 3. time:s SharedMemory + ISystemClock (GetCurrentTime / SetCurrentTime)
    VAddr time_shmem_va = abi::kAliasRegionBase + 0x300000;
    {
        CHECK(SendIpc(kernel, ctx, times_h, IpcRequestBuilder().SetCommand(20), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        Handle tshm_h = resp.copy_handles[0];

        ctx->x[0] = tshm_h;
        ctx->x[1] = time_shmem_va;
        ctx->x[2] = 0x1000;
        ctx->x[3] = static_cast<u32>(MemoryPermission::Read);
        kernel.DispatchSvc(ctx, 0x13);  // svcMapSharedMemory
        CHECK(ctx->x[0] == 0);

        // Verify TimeSharedMemory offsets & nanosecond steady base + continuous adjustment
        const u32 c_steady = mem.ReadOr<u32>(time_shmem_va + 0x00);
        const i64 steady_boot_ns = mem.ReadOr<i64>(time_shmem_va + 0x08);
        const u32 c_local = mem.ReadOr<u32>(time_shmem_va + 0x38);
        const u32 c_cont = mem.ReadOr<u32>(time_shmem_va + 0xD0);
        const i64 cont_lower = mem.ReadOr<i64>(time_shmem_va + 0xD8 + 0x18);
        const i64 cont_upper = mem.ReadOr<i64>(time_shmem_va + 0xD8 + 0x20);
        CHECK(c_steady >= 2 && (c_steady % 2) == 0);
        CHECK(c_local == c_steady && c_cont == c_steady);
        CHECK(steady_boot_ns > 1500000000000000000LL);  // in nanoseconds (~1.7e18)
        CHECK(cont_lower == steady_boot_ns && cont_upper == steady_boot_ns);
        // Verify clock_source_id matches across steady_time_points, local_ctx, network_ctx, continuous_adjustment
        std::array<u8, 16> id_steady{}, id_local{}, id_net{}, id_cont{};
        CHECK(mem.ReadBytes(time_shmem_va + 0x08 + 0x08, id_steady.data(), 16));
        CHECK(mem.ReadBytes(time_shmem_va + 0x40 + 0x10, id_local.data(), 16));
        CHECK(mem.ReadBytes(time_shmem_va + 0x88 + 0x10, id_net.data(), 16));
        CHECK(mem.ReadBytes(time_shmem_va + 0xD8 + 0x28, id_cont.data(), 16));
        CHECK(id_steady == id_local && id_steady == id_net && id_steady == id_cont);
        // Auto-correction was set to false above
        CHECK(mem.ReadOr<u8>(time_shmem_va + 0xCC) == 0);

        // GetStandardUserSystemClock (cmd 0) -> GetCurrentTime (0) & SetCurrentTime (1)
        CHECK(SendIpc(kernel, ctx, times_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle clk_h = resp.move_handles[0];

        i64 before_posix = 0;
        CHECK(SendIpc(kernel, ctx, clk_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, before_posix));
        CHECK(before_posix > 1700000000LL);

        const i64 target_posix = before_posix + 7200;
        CHECK(SendIpc(kernel, ctx, clk_h, IpcRequestBuilder().SetCommand(1).Push<i64>(target_posix), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.ConsumeSettingsDirty());
        CHECK(std::abs(services.RtcOffsetSeconds() - 7200) <= 2);

        i64 after_posix = 0;
        CHECK(SendIpc(kernel, ctx, clk_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, after_posix));
        CHECK(std::abs(after_posix - target_posix) <= 2);

        // SharedMemory must have been updated live with counter += 2!
        const u32 c_local_after = mem.ReadOr<u32>(time_shmem_va + 0x38);
        CHECK(c_local_after == c_local + 2);
        const i64 ctx_offset = mem.ReadOr<i64>(time_shmem_va + 0x40);
        const i64 steady_s = services.CurrentSteadySeconds();
        CHECK(std::abs((ctx_offset + steady_s) - target_posix) <= 2);
    }

    // 4. JSON Apply + Export round-trip + live TimeSharedMemory sync (must NOT mark dirty!)
    {
        const u32 c_before = mem.ReadOr<u32>(time_shmem_va + 0x38);
        const std::string input_json =
            "{"
            "\"language\":\"fr-CA\","
            "\"colorSetId\":0,"
            "\"regionCode\":3,"
            "\"nickname\":\"Cafe \\\"Switch\\\"\","
            "\"timezone\":\"America/New_York\","
            "\"utcOffsetSeconds\":-18000,"
            "\"rtcOffsetSeconds\":-3600,"
            "\"autoTimeCorrection\":true,"
            "\"batteryPercent\":true,"
            "\"wirelessLan\":true,"
            "\"bluetooth\":false,"
            "\"nfc\":false,"
            "\"autoUpdate\":true"
            "}";
        CHECK(services.ApplySystemSettingsJson(input_json));
        CHECK(!services.ConsumeSettingsDirty());

        // Live TimeSharedMemory updated by ApplySystemSettingsJson!
        CHECK(mem.ReadOr<u32>(time_shmem_va + 0x38) == c_before + 2);
        CHECK(mem.ReadOr<u8>(time_shmem_va + 0xCC) == 1);

        // Verify ExportSystemSettingsJson round-trips identically into a fresh HorizonServices
        const std::string exported = services.ExportSystemSettingsJson();
        CHECK(exported.find("\"language\":\"fr-CA\"") != std::string::npos);
        CHECK(exported.find("\"utcOffsetSeconds\":-18000") != std::string::npos);
        CHECK(exported.find("\"rtcOffsetSeconds\":-3600") != std::string::npos);
        CHECK(exported.find("\"bluetooth\":false") != std::string::npos);
        CHECK(exported.find("\"autoUpdate\":true") != std::string::npos);

        GuestMemory mem2(4ULL * 1024 * 1024);
        HorizonKernel kernel2(mem2);
        HorizonServices services2(kernel2);
        CHECK(services2.ApplySystemSettingsJson(exported));
        CHECK(services2.ExportSystemSettingsJson() == exported);
        CHECK(services2.DeviceNickname() == "Cafe \"Switch\"");
        CHECK(services2.RegionCode() == 3);
        CHECK(services2.TimeZoneName() == "America/New_York");
        CHECK(services2.UtcOffsetSeconds() == -18000);
        CHECK(services2.RtcOffsetSeconds() == -3600);
    }

    // 5. ITimeZoneService: ToCalendarTimeWithMyRule, ToPosixTimeWithMyRule, LoadTimeZoneRule, ToCalendarTime, GetClockSnapshot
    {
        CHECK(SendIpc(kernel, ctx, times_h, IpcRequestBuilder().SetCommand(3), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle tz_h = resp.move_handles[0];

        // 2024-01-01 00:00:00 UTC with utcOffsetSeconds = -18000 (UTC-5) => 2023-12-31 19:00:00 (Sunday, yday=364)
        CHECK(SendIpc(kernel, ctx, tz_h, IpcRequestBuilder().SetCommand(101).Push<i64>(1704067200LL), resp));
        CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 0x20);
        i16 year = 0;
        i8 month = 0, day = 0, hour = 0, minute = 0, second = 0;
        i32 dow = -1, doy = -1, is_dst = -1, utoff = 0;
        CHECK(resp.ReadOut(0, year) && year == 2023);
        CHECK(resp.ReadOut(2, month) && month == 12);
        CHECK(resp.ReadOut(3, day) && day == 31);
        CHECK(resp.ReadOut(4, hour) && hour == 19);
        CHECK(resp.ReadOut(5, minute) && minute == 0);
        CHECK(resp.ReadOut(6, second) && second == 0);
        CHECK(resp.ReadOut(8, dow) && dow == 0);      // Sunday
        CHECK(resp.ReadOut(12, doy) && doy == 364);   // Dec 31 of non-leap 2023
        CHECK(resp.ReadOut(24, is_dst) && is_dst == 0);
        CHECK(resp.ReadOut(28, utoff) && utoff == -18000);

        // Inverse: ToPosixTimeWithMyRule (cmd 202) -> back to 1704067200LL!
        VAddr posix_out_va = scratch + 0x2000;
        struct CalT { i16 y; i8 m, d, h, min, s, pad; } ct{2023, 12, 31, 19, 0, 0, 0};
        CHECK(SendIpc(kernel, ctx, tz_h,
                      IpcRequestBuilder().SetCommand(202).Push(ct).AddRecvStatic(posix_out_va, 16),
                      resp));
        u32 pcnt = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, pcnt) && pcnt == 1);
        CHECK(mem.ReadOr<i64>(posix_out_va) == 1704067200LL);

        // LoadTimeZoneRule (cmd 4) -> 0x4000-byte valid Horizon TimeZoneRule struct!
        VAddr rule_va = scratch + 0x10000;
        std::array<char, 0x24> loc{};
        std::strcpy(loc.data(), "America/New_York");
        CHECK(SendIpc(kernel, ctx, tz_h,
                      IpcRequestBuilder().SetCommand(4).Push(loc).AddRecvBuffer(rule_va, 0x4000),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<i32>(rule_va + 0x0000) == 0);       // timecnt
        CHECK(mem.ReadOr<i32>(rule_va + 0x0004) == 1);       // typecnt
        CHECK(mem.ReadOr<i32>(rule_va + 0x0008) == 4);       // charcnt ("-05\0")
        CHECK(mem.ReadOr<i32>(rule_va + 0x2338) == -18000);  // ttis[0].tt_utoff
        CHECK(mem.ReadOr<i32>(rule_va + 0x2340) == 0);       // ttis[0].tt_desigidx
        CHECK(mem.ReadOr<i32>(rule_va + 0x2D38) == 0);       // defaulttype
        char abbr[8]{};
        CHECK(mem.ReadBytes(rule_va + 0x2B38, abbr, sizeof(abbr)));
        CHECK(std::strcmp(abbr, "-05") == 0);

        // ToCalendarTime (cmd 100) using the loaded 0x4000-byte rule buffer!
        CHECK(SendIpc(kernel, ctx, tz_h,
                      IpcRequestBuilder().SetCommand(100).Push<i64>(1704067200LL).AddSendBuffer(rule_va, 0x4000),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(resp.ReadOut(0, year) && year == 2023);
        CHECK(resp.ReadOut(4, hour) && hour == 19);
        CHECK(resp.ReadOut(28, utoff) && utoff == -18000);

        // Positive offset check (+3600 = UTC+1 on 2024-01-01 00:00:00 UTC => 2024-01-01 01:00:00)
        CHECK(services.ApplySystemSettingsJson("{\"timezone\":\"Europe/Berlin\",\"utcOffsetSeconds\":3600}"));
        CHECK(SendIpc(kernel, ctx, tz_h, IpcRequestBuilder().SetCommand(101).Push<i64>(1704067200LL), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(resp.ReadOut(0, year) && year == 2024);
        CHECK(resp.ReadOut(2, month) && month == 1);
        CHECK(resp.ReadOut(3, day) && day == 1);
        CHECK(resp.ReadOut(4, hour) && hour == 1);
        CHECK(resp.ReadOut(28, utoff) && utoff == 3600);

        // GetTotalLocationNameCount (cmd 2) & LoadLocationNameList (cmd 3)
        u32 total_tz = 0;
        CHECK(SendIpc(kernel, ctx, tz_h, IpcRequestBuilder().SetCommand(2), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, total_tz) && total_tz >= 10);
        VAddr tzlist_va = scratch + 0x3000;
        CHECK(SendIpc(kernel, ctx, tz_h,
                      IpcRequestBuilder().SetCommand(3).Push<u32>(0).AddRecvBuffer(tzlist_va, 0x24 * 4),
                      resp));
        u32 listed = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, listed) && listed == 4);
        char first_tz[0x24]{};
        CHECK(mem.ReadBytes(tzlist_va, first_tz, sizeof(first_tz)));
        CHECK(std::strcmp(first_tz, "UTC") == 0);

        // GetClockSnapshot (time:s cmd 400 -> 0xD0B OutPointer)
        VAddr snap_va = scratch + 0x4000;
        CHECK(SendIpc(kernel, ctx, times_h,
                      IpcRequestBuilder().SetCommand(400).Push<u8>(0).AddRecvStatic(snap_va, 0xD0),
                      resp));
        CHECK(resp.result.IsSuccess());
        const i64 snap_user_time = mem.ReadOr<i64>(snap_va + 0x40);
        const i16 snap_year = mem.ReadOr<i16>(snap_va + 0x50);
        const i32 snap_utoff = mem.ReadOr<i32>(snap_va + 0x60 + 20);
        char snap_loc[0x24]{};
        CHECK(mem.ReadBytes(snap_va + 0xA8, snap_loc, sizeof(snap_loc)));
        CHECK(snap_user_time > 1700000000LL);
        CHECK(snap_year >= 2024);
        CHECK(snap_utoff == 3600);
        CHECK(std::strcmp(snap_loc, "Europe/Berlin") == 0);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 11: Persistent SaveData Serialization & Multi-Process AM/Overlay Bridge
// ============================================================================
void TestSaveDataPersistenceAndMultiProcessAm() {
    std::printf("[Test 11] Persistent SaveData serialization & Multi-Process AM/Overlay...\n");

    GuestMemory mem(16ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100A55003B5C000ULL);
    HorizonServices services(kernel, ServiceProfile::SystemApplet);

    CHECK(mem.MapPages(abi::kHeapRegionBase, 0x200000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
    Handle main_h = kInvalidHandle;
    std::shared_ptr<KThread> main_t;
    CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h, &main_t).IsSuccess());
    main_t->SetState(ThreadState::Running);
    abi::CpuContext* ctx = mem.GetCpuContext(main_t->Slot());
    VAddr scratch = abi::kHeapRegionBase + 0x20000;

    Handle sm_h = ConnectSm(kernel, ctx);
    ParsedIpcResponse resp{};

    // 1. fsp-srv SaveData: CreateFile, Write, RenameDirectory recursive, CleanDirectoryRecursively,
    //    SaveDataType namespacing, Commit dirty flag, Serialize/Deserialize round-trip
    {
        Handle fsp_h = GetService(kernel, ctx, sm_h, "fsp-srv");
        CHECK(fsp_h != kInvalidHandle);

        // Open Account SaveData (type=1 @ offset 8+0x20)
        std::array<u8, 0x48> attr_acc{};
        attr_acc[0] = 1;           // User space
        attr_acc[8 + 0x20] = 1;    // SaveDataType::Account
        CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetCommand(51).Push(attr_acc), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle acc_fs = resp.move_handles[0];

        // Open Device SaveData (type=3) - must not collide with Account SaveData!
        std::array<u8, 0x48> attr_dev{};
        attr_dev[0] = 1;
        attr_dev[8 + 0x20] = 3;    // SaveDataType::Device
        CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetCommand(51).Push(attr_dev), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle dev_fs = resp.move_handles[0];

        auto write_path = [&](VAddr va, const char* s) {
            std::vector<u8> buf(0x301, 0);
            std::memcpy(buf.data(), s, std::strlen(s));
            CHECK(mem.WriteBytes(va, buf.data(), buf.size()));
            return buf.size();
        };

        // Create /slot0/Profile.dat in Account SaveData
        VAddr p1 = scratch + 0x0000;
        VAddr p2 = scratch + 0x0400;
        write_path(p1, "/slot0/Profile.dat");
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(0).Push<u32>(0).Push<u32>(0).Push<i64>(16).AddSendStatic(p1, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(services.SaveDataFs()->ConsumeDirty());

        // Write payload into /slot0/Profile.dat
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(8).Push<u32>(3).AddSendStatic(p1, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle f_h = resp.move_handles[0];

        const char payload[16] = "CAVE_STORY_SAVE";
        CHECK(mem.WriteBytes(scratch + 0x1000, payload, 16));
        CHECK(SendIpc(kernel, ctx, f_h,
                      IpcRequestBuilder().SetCommand(1).Push<u32>(0).Push<u32>(0).Push<i64>(0).Push<i64>(16).AddSendBuffer(scratch + 0x1000, 16),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, acc_fs, IpcRequestBuilder().SetCommand(10), resp));  // Commit
        CHECK(resp.result.IsSuccess());
        CHECK(services.SaveDataFs()->ConsumeDirty());

        // Create /Profile.dat in Device SaveData with different bytes
        write_path(p2, "/Profile.dat");
        CHECK(SendIpc(kernel, ctx, dev_fs,
                      IpcRequestBuilder().SetCommand(0).Push<u32>(0).Push<u32>(0).Push<i64>(4).AddSendStatic(p2, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess());

        // RenameDirectory /slot0 -> /slot1 recursively (must move /slot0/Profile.dat -> /slot1/Profile.dat!)
        write_path(p1, "/slot0");
        write_path(p2, "/slot1");
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(6).AddSendStatic(p1, 0x301).AddSendStatic(p2, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess());
        write_path(p1, "/slot1/Profile.dat");
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(7).AddSendStatic(p1, 0x301),
                      resp));
        u32 etype = 99;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, etype) && etype == 1);

        // Serialize & Deserialize into fresh VirtualFileSystem
        auto archive = services.SaveDataFs()->Serialize();
        CHECK(archive.size() >= 16 && std::memcmp(archive.data(), "WXSAVE01", 8) == 0);
        VirtualFileSystem restored;
        CHECK(restored.Deserialize(archive));
        CHECK(!restored.IsDirty());
        CHECK(restored.files.count("/slot1/Profile.dat") == 1);
        CHECK(restored.files["/slot1/Profile.dat"].size() == 16);
        CHECK(std::memcmp(restored.files["/slot1/Profile.dat"].data(), payload, 16) == 0);
        CHECK(restored.files.count("/__device/Profile.dat") == 1);

        // CleanDirectoryRecursively on /slot1 must remove children but keep /slot1
        write_path(p1, "/slot1");
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(13).AddSendStatic(p1, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(7).AddSendStatic(p1, 0x301),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, etype) && etype == 0);
        write_path(p2, "/slot1/Profile.dat");
        CHECK(SendIpc(kernel, ctx, acc_fs,
                      IpcRequestBuilder().SetCommand(7).AddSendStatic(p2, 0x301),
                      resp));
        CHECK(resp.result == fs_result::kPathNotFound);
    }

    // 2. Multi-process AM: LLE LibraryAppletAccessor waits until host calls CompleteActiveLibraryApplet
    {
        services.SetLleLibraryAppletsAvailable(true);
        Handle ae_h = GetService(kernel, ctx, sm_h, "appletAE");
        CHECK(ae_h != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(100).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle sys_proxy = resp.move_handles[0];

        // Get CommonStateGetter (cmd 0) & LibraryAppletCreator (cmd 11)
        CHECK(SendIpc(kernel, ctx, sys_proxy, IpcRequestBuilder().SetCommand(0), resp));
        Handle csg_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_proxy, IpcRequestBuilder().SetCommand(11), resp));
        Handle lac_h = resp.move_handles[0];

        // CreateLibraryApplet(0x1A = MyPage, mode=0)
        CHECK(SendIpc(kernel, ctx, lac_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0x1Au).Push<u32>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle acc_h = resp.move_handles[0];

        // Start() -> should NOT be completed yet when LLE library applets are enabled!
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(10), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(1), resp));
        u8 done = 1;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, done) && done == 0);

        auto pending = services.PopPendingLibraryAppletRequest();
        CHECK(pending.has_value() && pending->applet_id == 0x1Au);

        // Host completes child applet with OutData
        services.CompleteActiveLibraryApplet(0, {std::vector<u8>{0xDE, 0xAD, 0xBE, 0xEF}});
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, done) && done == 1);

        // PopOutData returns exact bytes
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(101), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle out_st = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, out_st, IpcRequestBuilder().SetCommand(0), resp));
        Handle out_acc = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, out_acc, IpcRequestBuilder().SetCommand(0), resp));
        i64 out_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, out_sz) && out_sz == 4);

        // PushAppletMessage updates FocusState & delivers message via ReceiveMessage
        services.PushAppletMessage(0x02u);  // ChangeIntoBackground
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(9), resp));
        u8 focus = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, focus) && focus == 2);
        // Drain initial ChangeIntoForeground (1), then receive ChangeIntoBackground (2)
        u32 msg = 0;
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, msg) && msg == 1);
        CHECK(SendIpc(kernel, ctx, csg_h, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, msg) && msg == 2);

        // OverlayAppletProxy -> IOverlayFunctions (BeginToWatchShortHomeButtonMessage / End) + WindowVisibility
        CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(300).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ov_proxy = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, ov_proxy, IpcRequestBuilder().SetCommand(20), resp));
        Handle ov_fn = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, ov_proxy, IpcRequestBuilder().SetCommand(2), resp));
        Handle ov_win = resp.move_handles[0];

        CHECK(services.OverlayStatusMask() == 0u);  // visible=0 (default hidden until overlayDisp shows), watching=0
        CHECK(SendIpc(kernel, ctx, ov_win, IpcRequestBuilder().SetCommand(20).Push<u8>(1), resp));  // visible=1
        CHECK(services.OverlayStatusMask() == 1u);  // visible=1, watching=0
        CHECK(SendIpc(kernel, ctx, ov_fn, IpcRequestBuilder().SetCommand(0), resp));  // BeginToWatch
        CHECK(services.OverlayStatusMask() == 3u);  // visible=1, watching=1
        CHECK(SendIpc(kernel, ctx, ov_fn, IpcRequestBuilder().SetCommand(1), resp));  // EndToWatch
        CHECK(services.OverlayStatusMask() == 1u);
        CHECK(SendIpc(kernel, ctx, ov_fn, IpcRequestBuilder().SetCommand(20).Push<u8>(1), resp));  // SetHandlingHomeButtonShortPressedEnabled(true)
        CHECK(services.OverlayStatusMask() == 3u);
        CHECK(SendIpc(kernel, ctx, ov_win, IpcRequestBuilder().SetCommand(20).Push<u8>(0), resp));  // invisible
        CHECK(services.OverlayStatusMask() == 2u);

        // svcWaitSynchronization(num_handles=0, infinite timeout) woken by svcCancelSynchronization
        VAddr child_stack = abi::kStackRegionBase + 0x100000;
        CHECK(mem.MapPages(child_stack, 0x10000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
        ctx->x[1] = 0x8001000ULL;
        ctx->x[2] = 0;
        ctx->x[3] = child_stack + 0x10000;
        ctx->x[4] = 44;
        ctx->x[5] = 0;
        kernel.DispatchSvc(ctx, 0x08);  // svcCreateThread
        CHECK(ctx->x[0] == 0);
        const Handle child_h = static_cast<Handle>(ctx->x[1]);
        ctx->x[0] = child_h;
        kernel.DispatchSvc(ctx, 0x09);  // svcStartThread
        CHECK(ctx->x[0] == 0);

        auto child_thread = kernel.Process().Handles().Get<KThread>(child_h);
        CHECK(child_thread != nullptr);
        abi::CpuContext* child_ctx = mem.GetCpuContext(child_thread->Slot());
        child_ctx->x[1] = 0;
        child_ctx->x[2] = 0;  // num_handles = 0
        child_ctx->x[3] = ~0ULL;  // infinite timeout
        kernel.DispatchSvc(child_ctx, 0x18);  // svcWaitSynchronization
        CHECK(child_thread->State() == ThreadState::Waiting);
        CHECK(child_thread->IsWaitingSync());
        CHECK(child_ctx->halt_reason == static_cast<u32>(abi::HaltReason::Yield));

        ctx->x[0] = child_h;
        kernel.DispatchSvc(ctx, 0x19);  // svcCancelSynchronization
        CHECK(ctx->x[0] == 0);
        CHECK(child_thread->State() == ThreadState::Running);
        CHECK(!child_thread->IsWaitingSync());
        CHECK(child_ctx->x[0] == svc_result::kCancelled.raw);
        ctx->x[0] = child_h;
        kernel.DispatchSvc(ctx, 0x16);  // svcCloseHandle

        // AccountSettings defaults to skip account selection ON (bit 0 = 1), round-trips via JSON
        Handle set_sys_h = GetService(kernel, ctx, sm_h, "set:sys");
        CHECK(set_sys_h != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, set_sys_h, IpcRequestBuilder().SetCommand(17), resp));
        u32 acc_flags = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, acc_flags) && (acc_flags & 1u) == 1u);
        CHECK(services.ExportSystemSettingsJson().find("\"skipAccountSelection\":true") != std::string::npos);
        CHECK(services.ApplySystemSettingsJson("{\"skipAccountSelection\":false}"));
        CHECK(SendIpc(kernel, ctx, set_sys_h, IpcRequestBuilder().SetCommand(17), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, acc_flags) && (acc_flags & 1u) == 0u);
        CHECK(services.ExportSystemSettingsJson().find("\"skipAccountSelection\":false") != std::string::npos);

        // ResizeIconJpegTo174 produces valid 174x174 JPEG, and ns:am2 cmd=19 flag1==1 returns it
        auto parse_jpeg_dims = [](std::span<const u8> jpg, u16& out_w, u16& out_h) -> bool {
            out_w = 0;
            out_h = 0;
            if (jpg.size() < 4 || jpg[0] != 0xFF || jpg[1] != 0xD8) return false;
            std::size_t p = 2;
            while (p + 4 < jpg.size()) {
                if (jpg[p] != 0xFF) return false;
                while (p < jpg.size() && jpg[p] == 0xFF) ++p;
                if (p >= jpg.size()) break;
                const u8 marker = jpg[p++];
                if (marker == 0xD9 || marker == 0xDA) break;
                if (p + 2 > jpg.size()) break;
                const u16 seg_len = static_cast<u16>((jpg[p] << 8) | jpg[p + 1]);
                if (seg_len < 2 || p + seg_len > jpg.size()) break;
                if (marker == 0xC0 || marker == 0xC2) {
                    if (seg_len >= 7) {
                        out_h = static_cast<u16>((jpg[p + 3] << 8) | jpg[p + 4]);
                        out_w = static_cast<u16>((jpg[p + 5] << 8) | jpg[p + 6]);
                        return true;
                    }
                }
                p += seg_len;
            }
            return false;
        };

        std::vector<u8> jpg174 = ResizeIconJpegTo174(kDefaultAvatarJpeg);
        u16 w174 = 0, h174 = 0;
        CHECK(parse_jpeg_dims(jpg174, w174, h174) && w174 == 174 && h174 == 174);

        InstalledTitleEntry ico_entry;
        ico_entry.title_id = 0x0100123456789000ULL;
        ico_entry.name = "Icon Resize Test";
        ico_entry.vgc_inserted = true;
        ico_entry.icon_jpeg.assign(kDefaultAvatarJpeg.begin(), kDefaultAvatarJpeg.end());
        services.RegisterTitle(std::move(ico_entry));

        Handle ns_h = GetService(kernel, ctx, sm_h, "ns:am2");
        CHECK(ns_h != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, ns_h, IpcRequestBuilder().SetCommand(7989), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ro_ctrl = resp.move_handles[0];

        VAddr ctrl_buf = abi::kHeapRegionBase + 0x400000;
        CHECK(mem.MapPages(ctrl_buf, 0x30000, MemoryState::Normal, MemoryPermission::ReadWrite).IsSuccess());
        // flag1 = 0 -> full 256x256 icon
        CHECK(SendIpc(kernel, ctx, ro_ctrl,
                      IpcRequestBuilder()
                          .SetCommand(19)
                          .Push<u8>(1)
                          .Push<u8>(0)
                          .Push<u8>(0)
                          .Push<u8>(0)
                          .Push<u32>(0)
                          .Push<u64>(0x0100123456789000ULL)
                          .AddRecvBuffer(ctrl_buf, 0x24000),
                      resp));
        u32 flags_a = 0, flags_b = 0, actual_sz = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, flags_a) && resp.ReadOut(4, flags_b) &&
              resp.ReadOut(8, actual_sz));
        CHECK(flags_a == 0x10001u && flags_b == 0u && actual_sz == 0x4000u + kDefaultAvatarJpeg.size());

        // flag1 = 1 -> resized 174x174 icon for All Software grid
        CHECK(SendIpc(kernel, ctx, ro_ctrl,
                      IpcRequestBuilder()
                          .SetCommand(19)
                          .Push<u8>(1)
                          .Push<u8>(1)
                          .Push<u8>(0)
                          .Push<u8>(0)
                          .Push<u32>(0)
                          .Push<u64>(0x0100123456789000ULL)
                          .AddRecvBuffer(ctrl_buf, 0x24000),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, flags_a) && resp.ReadOut(4, flags_b) &&
              resp.ReadOut(8, actual_sz));
        CHECK(flags_a == 0x10001u && flags_b == 0x10001u && actual_sz > 0x4000u);
        std::vector<u8> returned_ico(actual_sz - 0x4000u);
        CHECK(mem.ReadBytes(ctrl_buf + 0x4000u, returned_ico.data(), returned_ico.size()));
        u16 rw = 0, rh = 0;
        CHECK(parse_jpeg_dims(returned_ico, rw, rh) && rw == 174 && rh == 174);

        // bcat:m -> IBcatService cmd=20301 (RequestSuspendDeliveryTask) -> IDeliveryCacheProgressService
        Handle bcat_m = GetService(kernel, ctx, sm_h, "bcat:m");
        CHECK(bcat_m != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, bcat_m, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle bcat_svc = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, bcat_svc, IpcRequestBuilder().SetCommand(20301).Push<u64>(0x010000000000105BULL), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle bcat_prog = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, bcat_prog, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
        auto bcat_ev = kernel.Process().Handles().Get<KReadableEvent>(resp.copy_handles[0]);
        CHECK(bcat_ev && bcat_ev->IsSignaled());
        VAddr prog_buf = ctrl_buf + 0x28000;
        CHECK(SendIpc(kernel, ctx, bcat_prog,
                      IpcRequestBuilder().SetCommand(1).AddRecvBuffer(prog_buf, 0x200), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.ReadOr<i32>(prog_buf) == 9);  // DeliveryCacheProgressStatus::Done

        // ns:am2 ListApplicationTitle (cmd=13) with FW 21.0.0+ compressed NACP (0x3215 == 1)
        InstalledTitleEntry comp_entry;
        comp_entry.title_id = 0x0100554023408000ULL;
        comp_entry.name = "Pokemon FireRed Version";
        comp_entry.author = "Nintendo";
        comp_entry.vgc_inserted = true;
        comp_entry.nacp_raw.assign(0x4000, 0xCC);
        comp_entry.nacp_raw[0x3215] = 1u;  // TitleDataFormat::Compressed
        services.RegisterTitle(std::move(comp_entry));

        VAddr tid_in_va = ctrl_buf + 0x28400;
        VAddr tmem_va = ctrl_buf + 0x29000;
        CHECK(mem.Write<u64>(tid_in_va, 0x0100554023408000ULL));
        PAddr tmem_pa = 0;
        CHECK(mem.Translate(tmem_va, tmem_pa, abi::kPteValid));
        auto tmem_obj = std::make_shared<KTransferMemory>(
            mem, tmem_va, 0x1000, MemoryPermission::ReadWrite, std::vector<PAddr>{tmem_pa});
        Handle tmem_h = kInvalidHandle;
        CHECK(kernel.Process().Handles().Add(tmem_obj, tmem_h).IsSuccess());
        CHECK(SendIpc(kernel, ctx, ro_ctrl,
                      IpcRequestBuilder()
                          .SetCommand(13)
                          .AddSendBuffer(tid_in_va, sizeof(u64))
                          .AddCopyHandle(tmem_h),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1 && resp.move_handles.size() == 1);
        char title_out[64]{};
        char author_out[64]{};
        CHECK(mem.ReadBytes(tmem_va, title_out, sizeof(title_out)));
        CHECK(mem.ReadBytes(tmem_va + 0x200, author_out, sizeof(author_out)));
        CHECK(std::string(title_out) == "Pokemon FireRed Version");
        CHECK(std::string(author_out) == "Nintendo");

        // AM FloatingApplicationDetected (60) + PopFloatingApplicationForDevelopment (cmd=100)
        // + RequestToGetForeground (cmd=10) re-delivery after ChangeIntoBackground (2)
        Handle ae_h2 = GetService(kernel, ctx, sm_h, "appletAE");
        CHECK(ae_h2 != kInvalidHandle);
        CHECK(SendIpc(kernel, ctx, ae_h2, IpcRequestBuilder().SetCommand(101).SetSendPid(true).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle sys_proxy2 = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_proxy2, IpcRequestBuilder().SetCommand(0), resp));
        Handle csg = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_proxy2, IpcRequestBuilder().SetCommand(20), resp));
        Handle hmf = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_proxy2, IpcRequestBuilder().SetCommand(22), resp));
        Handle app_creator = resp.move_handles[0];

        // Drain initial ChangeIntoForeground (1)
        u32 am_msg = 0;
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 1u);

        // Background -> RequestToGetForeground must re-deliver ChangeIntoForeground (1)
        services.PushAppletMessage(2u);  // ChangeIntoBackground
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 2u);
        CHECK(SendIpc(kernel, ctx, hmf, IpcRequestBuilder().SetCommand(10), resp));  // RequestToGetForeground
        CHECK(resp.result.IsSuccess());
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 1u);

        // External game launch -> SetRunningApplication -> FloatingApplicationDetected (60) -> cmd=100
        services.SetRunningApplication(0x0100554023408000ULL, true);
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 60u);
        CHECK(SendIpc(kernel, ctx, app_creator, IpcRequestBuilder().SetCommand(100), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle floating_acc = resp.move_handles[0];
        u64 acc_tid = 0;
        CHECK(SendIpc(kernel, ctx, floating_acc, IpcRequestBuilder().SetCommand(120), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, acc_tid) && acc_tid == 0x0100554023408000ULL);

        // Duplicate SetRunningApplication (or update tid | 0x800) must NOT emit a second 60u,
        // and exiting before 60u is consumed must purge stale 60u instead of triggering 0x480.
        services.SetRunningApplication(0x0100554023408800ULL, true);  // same base app ID -> already attached
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result == am_result::kNoMessages);

        services.SetRunningApplication(0ULL, false);  // exits -> pushes ApplicationExited (6)
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 6u);

        services.SetRunningApplication(0x0100A55003B5C000ULL, true);
        services.SetRunningApplication(0x0100A55003B5C000ULL, true);  // duplicate ignored
        services.SetRunningApplication(0ULL, false);                  // exits before 60u is popped
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, am_msg) && am_msg == 6u);  // stale 60u purged!
        CHECK(SendIpc(kernel, ctx, csg, IpcRequestBuilder().SetCommand(1), resp));
        CHECK(resp.result == am_result::kNoMessages);

        // LLE library applet completing without OutData must provide one zeroed fallback storage
        // rather than failing the caller's first PopOutData with 0x480 (AM::NoStorage).
        services.SetLleLibraryAppletsAvailable(true);
        CHECK(SendIpc(kernel, ctx, sys_proxy2, IpcRequestBuilder().SetCommand(11), resp));
        Handle la_creator = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, la_creator,
                      IpcRequestBuilder().SetCommand(0).Push<u32>(0x10).Push<u32>(0), resp));
        Handle la_acc = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, la_acc, IpcRequestBuilder().SetCommand(10), resp));
        CHECK(resp.result.IsSuccess());
        services.CompleteActiveLibraryApplet(0, {});  // Completed with no out_data
        CHECK(SendIpc(kernel, ctx, la_acc, IpcRequestBuilder().SetCommand(101), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);  // Fallback storage returned
        CHECK(SendIpc(kernel, ctx, la_acc, IpcRequestBuilder().SetCommand(101), resp));
        CHECK(resp.result == am_result::kNoDataInChannel);  // Second pop terminates loops cleanly

        // acc:su cmd=52 (TrySelectUserWithoutInteraction, FW 19.0.0+) obeys SkipAccountSelection
        // while cmd=4 (GetLastOpenedUser) always returns the active user UUID.
        Handle acc_su = GetService(kernel, ctx, sm_h, "acc:su");
        CHECK(acc_su != kInvalidHandle);
        u64 uid_lo = 0, uid_hi = 0;
        // Earlier in Test 11 skipAccountSelection was toggled to false.
        CHECK(SendIpc(kernel, ctx, acc_su, IpcRequestBuilder().SetCommand(52).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, uid_lo) && resp.ReadOut(8, uid_hi));
        CHECK(uid_lo == 0ULL && uid_hi == 0ULL);  // Disabled -> InvalidUUID (0)
        CHECK(SendIpc(kernel, ctx, acc_su, IpcRequestBuilder().SetCommand(4), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, uid_lo) && resp.ReadOut(8, uid_hi));
        CHECK((uid_lo | uid_hi) != 0ULL);  // GetLastOpenedUser always returns active user

        services.MutateSystemSettings([](SystemSettingsState& s) { s.account_settings_flags = 1u; });
        CHECK(SendIpc(kernel, ctx, acc_su, IpcRequestBuilder().SetCommand(52).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, uid_lo) && resp.ReadOut(8, uid_hi));
        CHECK((uid_lo | uid_hi) != 0ULL);  // Enabled -> active user UUID

        // XCI container unwrapping (both standard HEAD@0x100 and KeyArea-prefixed HEAD@0x1100)
        auto build_hfs0 = [](const std::vector<std::pair<std::string, std::vector<u8>>>& items) {
            std::string strtab;
            std::vector<u32> name_offs;
            for (const auto& [name, _] : items) {
                name_offs.push_back(static_cast<u32>(strtab.size()));
                strtab += name;
                strtab.push_back('\0');
            }
            while ((strtab.size() % 16) != 0) strtab.push_back('\0');
            const std::size_t hdr_sz = 16 + items.size() * 64 + strtab.size();
            std::size_t payload_sz = 0;
            for (const auto& [_, data] : items) payload_sz += data.size();
            std::vector<u8> out(hdr_sz + payload_sz, 0);
            const u32 magic = 0x30534648u;  // "HFS0"
            const u32 count = static_cast<u32>(items.size());
            const u32 str_sz = static_cast<u32>(strtab.size());
            std::memcpy(out.data() + 0, &magic, 4);
            std::memcpy(out.data() + 4, &count, 4);
            std::memcpy(out.data() + 8, &str_sz, 4);
            u64 rel = 0;
            for (std::size_t i = 0; i < items.size(); ++i) {
                const std::size_t eb = 16 + i * 64;
                const u64 sz = items[i].second.size();
                std::memcpy(out.data() + eb + 0, &rel, 8);
                std::memcpy(out.data() + eb + 8, &sz, 8);
                std::memcpy(out.data() + eb + 16, &name_offs[i], 4);
                if (sz > 0) {
                    std::memcpy(out.data() + hdr_sz + rel, items[i].second.data(), sz);
                }
                rel += sz;
            }
            std::memcpy(out.data() + 16 + items.size() * 64, strtab.data(), strtab.size());
            return out;
        };

        const std::vector<u8> sample_payload = {0x57, 0x41, 0x53, 0x4D, 0x4E, 0x58, 0x58, 0x43, 0x49};
        auto secure_hfs0 = build_hfs0({{"game.nca", sample_payload}});
        auto root_hfs0 = build_hfs0({{"update", {1, 2, 3, 4}}, {"normal", {5, 6}}, {"secure", secure_hfs0}});
        for (u64 key_area_prefix : {0ULL, 0x1000ULL}) {
            const u64 hfs0_rel_off = 0xF000ULL;
            std::vector<u8> xci(static_cast<std::size_t>(key_area_prefix + hfs0_rel_off + root_hfs0.size()), 0);
            const u32 head_magic = 0x44414548u;  // "HEAD"
            std::memcpy(xci.data() + key_area_prefix + 0x100, &head_magic, 4);
            std::memcpy(xci.data() + key_area_prefix + 0x130, &hfs0_rel_off, 8);
            const u64 root_hdr_sz = 16 + 3 * 64 + 32;
            std::memcpy(xci.data() + key_area_prefix + 0x138, &root_hdr_sz, 8);
            std::memcpy(xci.data() + key_area_prefix + hfs0_rel_off, root_hfs0.data(), root_hfs0.size());

            fs::Pfs0 xci_pfs;
            CHECK(xci_pfs.Open(std::make_shared<fs::MemoryStorage>(std::move(xci))));
            auto f = xci_pfs.OpenFile("game.nca");
            CHECK(f != nullptr);
            CHECK(f->ReadAll() == sample_payload);
        }
    }

    std::printf("  PASS\n");
}

void TestBleHwopusAndPalmaServices() {
    std::printf("[Test 12] BLE (btm:u, bt), hwopus, and HID Palma services...\n");
    GuestMemory mem(32ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x010003F003A34000ULL);
    HorizonServices services(kernel, ServiceProfile::Application);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    ctx->x[1] = 0x200000ULL;
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize
    CHECK(ctx->x[0] == 0);

    Handle sm_h = ConnectSm(kernel, ctx);

    // btm:u -> GetCore -> all 5 BLE events + GetBleMtu
    Handle btm_h = GetService(kernel, ctx, sm_h, "btm:u");
    ParsedIpcResponse resp{};
    CHECK(SendIpc(kernel, ctx, btm_h, IpcRequestBuilder().SetCommand(0), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle btm_core = resp.move_handles[0];
    for (u32 cmd : {0u, 17u, 21u, 26u, 33u}) {
        CHECK(SendIpc(kernel, ctx, btm_core, IpcRequestBuilder().SetCommand(cmd), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(resp.copy_handles.size() == 1);
        u8 ok = 0;
        CHECK(resp.ReadOut(0, ok) && ok == 1);
    }
    CHECK(SendIpc(kernel, ctx, btm_core, IpcRequestBuilder().SetCommand(35), resp));
    u16 mtu = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, mtu) && mtu == 23);

    // bt -> RegisterBleEvent (cmd 9) + GetLeEventInfo (cmd 8)
    Handle bt_h = GetService(kernel, ctx, sm_h, "bt");
    CHECK(SendIpc(kernel, ctx, bt_h, IpcRequestBuilder().SetCommand(9), resp));
    CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
    CHECK(SendIpc(kernel, ctx, bt_h, IpcRequestBuilder().SetCommand(8), resp));
    u32 le_evt = 99;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, le_evt) && le_evt == 0);

    // hwopus -> GetWorkBufferSize + OpenHardwareOpusDecoder + DecodeInterleavedWithPerfOld (real libopus PCM)
    Handle opus_h = GetService(kernel, ctx, sm_h, "hwopus");
    CHECK(SendIpc(kernel, ctx, opus_h, IpcRequestBuilder().SetCommand(1).Push<u32>(48000).Push<u32>(2), resp));
    u32 opus_work_sz = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, opus_work_sz) && opus_work_sz == 0x6100u);
    CHECK(SendIpc(kernel, ctx, opus_h, IpcRequestBuilder().SetCommand(0).Push<u32>(48000).Push<u32>(2), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle dec_h = resp.move_handles[0];
    VAddr in_va = abi::kHeapRegionBase + 0x1000;
    VAddr out_va = abi::kHeapRegionBase + 0x2000;
    {
        int enc_err = OPUS_OK;
        OpusEncoder* enc = opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &enc_err);
        CHECK(enc != nullptr && enc_err == OPUS_OK);
        std::vector<i16> sine_in(960 * 2, 0);
        for (int i = 0; i < 960; ++i) {
            const double s = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 48000.0);
            const i16 v = static_cast<i16>(s * 20000.0);
            sine_in[static_cast<std::size_t>(i) * 2 + 0] = v;
            sine_in[static_cast<std::size_t>(i) * 2 + 1] = v;
        }
        u8 opus_raw[1024]{};
        // Prime encoder across two 20 ms frames so the second packet has full steady-state energy.
        (void)opus_encode(enc, sine_in.data(), 960, opus_raw, sizeof(opus_raw));
        const int enc_len = opus_encode(enc, sine_in.data(), 960, opus_raw, sizeof(opus_raw));
        opus_encoder_destroy(enc);
        CHECK(enc_len > 0);

        std::vector<u8> nx_pkt(8 + static_cast<std::size_t>(enc_len), 0);
        nx_pkt[0] = static_cast<u8>((enc_len >> 24) & 0xFF);
        nx_pkt[1] = static_cast<u8>((enc_len >> 16) & 0xFF);
        nx_pkt[2] = static_cast<u8>((enc_len >> 8) & 0xFF);
        nx_pkt[3] = static_cast<u8>(enc_len & 0xFF);
        std::memcpy(nx_pkt.data() + 8, opus_raw, static_cast<std::size_t>(enc_len));

        CHECK(mem.WriteBytes(in_va, nx_pkt.data(), nx_pkt.size()));
        CHECK(SendIpc(kernel, ctx, dec_h,
                      IpcRequestBuilder().SetCommand(4).AddSendBuffer(in_va, nx_pkt.size()).AddRecvBuffer(out_va, 960 * 4),
                      resp));
        CHECK(resp.result.IsSuccess());
        u32 consumed = 0, samples = 0;
        CHECK(resp.ReadOut(0, consumed) && consumed == static_cast<u32>(nx_pkt.size()));
        CHECK(resp.ReadOut(4, samples) && samples == 960u);

        std::vector<i16> pcm_out(960 * 2, 0);
        CHECK(mem.ReadBytes(out_va, pcm_out.data(), pcm_out.size() * sizeof(i16)));
        int peak = 0;
        for (i16 s : pcm_out) {
            peak = std::max(peak, std::abs(static_cast<int>(s)));
        }
        CHECK(peak > 8000);

        // Also verify DecodeInterleaved (cmd 8) with reset_requested = 1 succeeds cleanly.
        CHECK(SendIpc(kernel, ctx, dec_h,
                      IpcRequestBuilder().SetCommand(8).Push<u8>(1).AddSendBuffer(in_va, nx_pkt.size()).AddRecvBuffer(out_va, 960 * 4),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(resp.ReadOut(4, samples) && samples == 960u);
    }

    // Multi-stream hwopus roundtrip (cmd 2 OpenHardwareOpusDecoderForMultiStream + cmd 9 DecodeInterleavedForMultiStream)
    {
        std::vector<u8> ms_params(0x110, 0);
        const u32 sr = 48000, ch = 4, streams = 2, coupled = 2;
        std::memcpy(ms_params.data() + 0x00, &sr, 4);
        std::memcpy(ms_params.data() + 0x04, &ch, 4);
        std::memcpy(ms_params.data() + 0x08, &streams, 4);
        std::memcpy(ms_params.data() + 0x0C, &coupled, 4);
        ms_params[0x10] = 0; ms_params[0x11] = 1; ms_params[0x12] = 2; ms_params[0x13] = 3;
        VAddr ms_param_va = abi::kHeapRegionBase + 0x8000;
        CHECK(mem.WriteBytes(ms_param_va, ms_params.data(), ms_params.size()));
        CHECK(SendIpc(kernel, ctx, opus_h,
                      IpcRequestBuilder().SetCommand(2).AddSendBuffer(ms_param_va, ms_params.size()),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle ms_dec_h = resp.move_handles[0];

        int ms_err = OPUS_OK;
        const unsigned char map4[4] = {0, 1, 2, 3};
        OpusMSEncoder* ms_enc = opus_multistream_encoder_create(48000, 4, 2, 2, map4, OPUS_APPLICATION_AUDIO, &ms_err);
        CHECK(ms_enc != nullptr && ms_err == OPUS_OK);
        std::vector<i16> quad_in(960 * 4, 0);
        for (int i = 0; i < 960; ++i) {
            const i16 v = static_cast<i16>(std::sin(2.0 * 3.14159265358979323846 * 660.0 * i / 48000.0) * 18000.0);
            quad_in[static_cast<std::size_t>(i) * 4 + 0] = v;
            quad_in[static_cast<std::size_t>(i) * 4 + 1] = v;
            quad_in[static_cast<std::size_t>(i) * 4 + 2] = static_cast<i16>(v / 2);
            quad_in[static_cast<std::size_t>(i) * 4 + 3] = static_cast<i16>(v / 2);
        }
        u8 ms_raw1[2048]{}, ms_raw2[2048]{};
        const int ms_len1 = opus_multistream_encode(ms_enc, quad_in.data(), 960, ms_raw1, sizeof(ms_raw1));
        const int ms_len2 = opus_multistream_encode(ms_enc, quad_in.data(), 960, ms_raw2, sizeof(ms_raw2));
        opus_multistream_encoder_destroy(ms_enc);
        CHECK(ms_len1 > 0 && ms_len2 > 0);

        auto send_ms = [&](const u8* raw, int len) -> u32 {
            std::vector<u8> nx_ms(8 + static_cast<std::size_t>(len), 0);
            nx_ms[0] = static_cast<u8>((len >> 24) & 0xFF);
            nx_ms[1] = static_cast<u8>((len >> 16) & 0xFF);
            nx_ms[2] = static_cast<u8>((len >> 8) & 0xFF);
            nx_ms[3] = static_cast<u8>(len & 0xFF);
            std::memcpy(nx_ms.data() + 8, raw, static_cast<std::size_t>(len));
            CHECK(mem.WriteBytes(in_va, nx_ms.data(), nx_ms.size()));
            CHECK(SendIpc(kernel, ctx, ms_dec_h,
                          IpcRequestBuilder().SetCommand(9).Push<u8>(0).AddSendBuffer(in_va, nx_ms.size()).AddRecvBuffer(out_va, 960 * 8),
                          resp));
            CHECK(resp.result.IsSuccess());
            u32 ms_consumed = 0, ms_samples = 0;
            CHECK(resp.ReadOut(0, ms_consumed) && ms_consumed == static_cast<u32>(nx_ms.size()));
            CHECK(resp.ReadOut(4, ms_samples) && ms_samples == 960u);
            return ms_samples;
        };
        CHECK(send_ms(ms_raw1, ms_len1) == 960u);
        CHECK(send_ms(ms_raw2, ms_len2) == 960u);
        std::vector<i16> quad_out(960 * 4, 0);
        CHECK(mem.ReadBytes(out_va, quad_out.data(), quad_out.size() * sizeof(i16)));
        int quad_peak = 0;
        for (i16 s : quad_out) {
            quad_peak = std::max(quad_peak, std::abs(static_cast<int>(s)));
        }
        CHECK(quad_peak > 10000);
    }

    // hid -> Palma cmds 500 + 502
    Handle hid_h = GetService(kernel, ctx, sm_h, "hid");
    CHECK(SendIpc(kernel, ctx, hid_h, IpcRequestBuilder().SetCommand(500).Push<u32>(0x20).Push<u64>(1), resp));
    u64 palma_handle = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, palma_handle) && palma_handle == 0x20u);
    CHECK(SendIpc(kernel, ctx, hid_h, IpcRequestBuilder().SetCommand(502).Push<u64>(0x20), resp));
    CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);

    std::printf("  PASS\n");
}

void TestMultiSessionAudioOutMixer() {
    std::printf("[Test 13] Multi-session IAudioOut stereo mixer & starvation guard...\n");
    GuestMemory mem(32ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x010003F003A34000ULL);
    HorizonServices services(kernel, ServiceProfile::Application);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    ctx->x[1] = 0x200000ULL;
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize
    CHECK(ctx->x[0] == 0);

    Handle sm_h = ConnectSm(kernel, ctx);
    Handle mgr_h = GetService(kernel, ctx, sm_h, "audout:u");

    ParsedIpcResponse resp{};
    VAddr name_out_va = abi::kHeapRegionBase + 0x1000;
    auto open_audio_out = [&](u32 ch) -> Handle {
        CHECK(SendIpc(kernel, ctx, mgr_h,
                      IpcRequestBuilder().SetCommand(3).Push<u32>(48000).Push<u16>(static_cast<u16>(ch)).Push<u16>(0)
                          .AddRecvBuffer(name_out_va, 0x100),
                      resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        return resp.move_handles[0];
    };

    Handle s1 = open_audio_out(2);
    Handle s2 = open_audio_out(2);

    // Start both sessions
    CHECK(SendIpc(kernel, ctx, s1, IpcRequestBuilder().SetCommand(1), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, s2, IpcRequestBuilder().SetCommand(1), resp) && resp.result.IsSuccess());

    // Prepare 1024-frame stereo PCM16 for s1 (+0.25 = 8192) and 512-frame stereo PCM16 for s2 (+0.50 = 16384)
    const u32 frames1 = 1024, frames2 = 512;
    VAddr pcm1_va = abi::kHeapRegionBase + 0x10000;
    VAddr pcm2_va = abi::kHeapRegionBase + 0x20000;
    VAddr desc1_va = abi::kHeapRegionBase + 0x30000;
    VAddr desc2_va = abi::kHeapRegionBase + 0x31000;
    VAddr rel_out_va = abi::kHeapRegionBase + 0x32000;

    std::vector<i16> pcm1(frames1 * 2, 8192);
    std::vector<i16> pcm2(frames2 * 2, 16384);
    CHECK(mem.WriteBytes(pcm1_va, pcm1.data(), pcm1.size() * 2));
    CHECK(mem.WriteBytes(pcm2_va, pcm2.data(), pcm2.size() * 2));

    auto write_desc = [&](VAddr va, VAddr data_va, u64 bytes) {
        u64 d[5] = {0, data_va, bytes, bytes, 0};
        CHECK(mem.WriteBytes(va, d, sizeof(d)));
    };
    write_desc(desc1_va, pcm1_va, pcm1.size() * 2);
    write_desc(desc2_va, pcm2_va, pcm2.size() * 2);

    // Append to s1 (tag 0x111) and s2 (tag 0x222)
    CHECK(SendIpc(kernel, ctx, s1,
                  IpcRequestBuilder().SetCommand(7).Push<u64>(0x111ULL).AddSendBuffer(desc1_va, 0x28), resp));
    CHECK(resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, s2,
                  IpcRequestBuilder().SetCommand(7).Push<u64>(0x222ULL).AddSendBuffer(desc2_va, 0x28), resp));
    CHECK(resp.result.IsSuccess());

    // First VSync tick mixes BOTH sessions once at 48 kHz (not 96 kHz!)
    services.SignalVsync();
    const u32 avail = services.AudioRing().AvailableReadFrames();
    CHECK(avail >= 800 && avail <= 1600);
    std::vector<f32> out(avail * 2, 0.0f);
    CHECK(services.AudioRing().PopFramesF32(out.data(), avail) == avail);
    // First 512 frames have BOTH s1 (+0.25) and s2 (+0.50) summed = +0.75!
    CHECK(std::fabs(out[0] - 0.75f) < 0.01f);
    CHECK(std::fabs(out[1] - 0.75f) < 0.01f);

    // Session 2's 512-frame buffer must ALREADY be released without starvation!
    CHECK(SendIpc(kernel, ctx, s2,
                  IpcRequestBuilder().SetCommand(8).AddRecvBuffer(rel_out_va, 64), resp));
    u32 rel_cnt = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, rel_cnt) && rel_cnt == 1);
    u64 rel_tag = 0;
    CHECK(mem.ReadBytes(rel_out_va, &rel_tag, sizeof(rel_tag)) && rel_tag == 0x222ULL);

    // Even if host audio buffer is saturated above kMaxBufferedFrames, s2 must STILL advance & release!
    services.SetHostAudioBufferedFrames(12000);
    CHECK(SendIpc(kernel, ctx, s2,
                  IpcRequestBuilder().SetCommand(7).Push<u64>(0x333ULL).AddSendBuffer(desc2_va, 0x28), resp));
    CHECK(resp.result.IsSuccess());
    // Wait ~20ms so steady_clock advances ~960 frames and run SignalVsync
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    services.SignalVsync();
    CHECK(services.AudioRing().AvailableReadFrames() == 0);  // dropped output while saturated
    CHECK(SendIpc(kernel, ctx, s2,
                  IpcRequestBuilder().SetCommand(8).AddRecvBuffer(rel_out_va, 64), resp));
    rel_cnt = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, rel_cnt) && rel_cnt == 1);
    CHECK(mem.ReadBytes(rel_out_va, &rel_tag, sizeof(rel_tag)) && rel_tag == 0x333ULL);

    // Also verify LibraryApplet interactive channel bridge (DeliverLibraryAppletInteractiveOutData -> cmd 104 + event)
    services.SetLleLibraryAppletsAvailable(true);
    Handle oe_h = GetService(kernel, ctx, sm_h, "appletOE");
    CHECK(SendIpc(kernel, ctx, oe_h, IpcRequestBuilder().SetCommand(0).Push<u64>(0).SetSendPid(true), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle proxy_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, proxy_h, IpcRequestBuilder().SetCommand(11), resp));  // GetLibraryAppletCreator
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle creator_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, creator_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0x11).Push<u32>(0), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle acc_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(10), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(106), resp));  // GetPopInteractiveOutDataEvent
    CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
    Handle io_evt_h = resp.copy_handles[0];

    // Host delivers child swkbd InteractiveOutData -> signals event and unlocks cmd 104 PopInteractiveOutData
    services.DeliverLibraryAppletInteractiveOutData({0x31, 0x00, 0x31, 0x00});
    auto io_evt = kernel.Process().Handles().Get<KReadableEvent>(io_evt_h);
    CHECK(io_evt && io_evt->IsSignaled());
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(104), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    CHECK(!io_evt->IsSignaled());  // cleared once queue drained

    std::printf("  PASS\n");
}

void TestCaptureBuffersObserverThumbnailsAndRomFsIndex() {
    std::printf("[Test 14] DisplayController captures, OutOfFocus policy, IApplicationObserver, SaveDataThumbnail, RomFS O(1) index...\n");
    GuestMemory mem(32ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000001000ULL);
    HorizonServices services(kernel, ServiceProfile::SystemApplet);

    Handle main_h = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, main_h).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    ctx->x[1] = 0x800000ULL;  // 8 MiB heap (fits 3.5 MiB capture image)
    kernel.DispatchSvc(ctx, 0x01);  // svcSetHeapSize
    CHECK(ctx->x[0] == 0);

    Handle sm_h = ConnectSm(kernel, ctx);
    Handle ae_h = GetService(kernel, ctx, sm_h, "appletAE");
    ParsedIpcResponse resp{};

    // 1. OpenLibraryAppletProxy -> DisplayController + SelfController + LibraryAppletCreator
    CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(201).SetSendPid(true).Push<u64>(0), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle lib_proxy = resp.move_handles[0];

    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(4), resp));  // GetDisplayController
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle disp_h = resp.move_handles[0];

    VAddr cap_va = abi::kHeapRegionBase + 0x10000;
    VAddr dirty_va = 0;
    u64 dirty_sz = 0;
    services.SetHostRamDirtyCallback([&](VAddr va, u64 sz) {
        dirty_va = va;
        dirty_sz = sz;
    });

    // Push a distinct pattern into CallerApplet capture slot (kind = 2) and read via cmd 7
    std::vector<u8> pat(HorizonServices::kCaptureImageBytes, 0);
    for (std::size_t i = 0; i < 64; i += 4) {
        pat[i + 0] = 0xDE;
        pat[i + 1] = 0xAD;
        pat[i + 2] = 0xBE;
        pat[i + 3] = 0xFF;
    }
    services.SetCaptureImage(2, pat);
    CHECK(SendIpc(kernel, ctx, disp_h,
                  IpcRequestBuilder().SetCommand(7).AddRecvBuffer(cap_va, HorizonServices::kCaptureImageBytes),
                  resp));
    CHECK(resp.result.IsSuccess());
    u8 was_written = 0;
    CHECK(resp.ReadOut(0, was_written) && was_written == 1);
    CHECK(dirty_va == cap_va && dirty_sz == HorizonServices::kCaptureImageBytes);
    u8 sample[4]{};
    CHECK(mem.ReadBytes(cap_va, sample, 4));
    CHECK(sample[0] == 0xDE && sample[1] == 0xAD && sample[2] == 0xBE && sample[3] == 0xFF);

    // ClearCaptureBuffer (cmd 20) restores fallback #181C24
    CHECK(SendIpc(kernel, ctx, disp_h, IpcRequestBuilder().SetCommand(20), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, disp_h,
                  IpcRequestBuilder().SetCommand(5).AddRecvBuffer(cap_va, 64),
                  resp));
    CHECK(resp.result.IsSuccess());
    CHECK(mem.ReadBytes(cap_va, sample, 4));
    CHECK(sample[0] == 0x18 && sample[1] == 0x1C && sample[2] == 0x24 && sample[3] == 0xFF);

    // 2. ISelfController focus-suspend policy (cmds 13 & 16) + ILibraryAppletAccessor cmd 50
    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(1), resp));
    Handle self_h = resp.move_handles[0];
    CHECK(services.FocusSuspendMask() == 2u);  // default: bg suspend on, out-of-focus suspend off
    CHECK(SendIpc(kernel, ctx, self_h, IpcRequestBuilder().SetCommand(16).Push<u8>(1), resp) && resp.result.IsSuccess());
    CHECK(services.FocusSuspendMask() == 3u);
    CHECK(SendIpc(kernel, ctx, self_h,
                  IpcRequestBuilder().SetCommand(13).Push<u8>(1).Push<u8>(1).Push<u8>(0), resp) &&
          resp.result.IsSuccess());
    CHECK(services.FocusSuspendMask() == 0u);  // disabling bg suspend also disables out-of-focus suspend
    CHECK(SendIpc(kernel, ctx, self_h,
                  IpcRequestBuilder().SetCommand(13).Push<u8>(1).Push<u8>(0).Push<u8>(1), resp) &&
          resp.result.IsSuccess());
    CHECK(services.FocusSuspendMask() == 2u);

    services.SetLleLibraryAppletsAvailable(true);
    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(11), resp));
    Handle creator_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, creator_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0x11).Push<u32>(1), resp));
    Handle la_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, la_h, IpcRequestBuilder().SetCommand(50).Push<u8>(1), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, la_h, IpcRequestBuilder().SetCommand(10), resp) && resp.result.IsSuccess());
    auto pending = services.PopPendingLibraryAppletRequest();
    CHECK(pending.has_value());
    CHECK(pending->applet_id == 0x11u && pending->mode == 1u && pending->suspend_caller_out_of_focus);

    // An applet that winds itself up saves its context, and gets it back with the child's output
    auto make_storage = [&](u32 value) {
        CHECK(SendIpc(kernel, ctx, creator_h, IpcRequestBuilder().SetCommand(10).Push<i64>(4), resp));
        const Handle storage_h = resp.move_handles.at(0);
        CHECK(SendIpc(kernel, ctx, storage_h, IpcRequestBuilder().SetCommand(0), resp));
        const Handle accessor_h = resp.move_handles.at(0);
        CHECK(mem.WriteBytes(cap_va, &value, sizeof(value)));
        CHECK(SendIpc(kernel, ctx, accessor_h,
                      IpcRequestBuilder().SetCommand(10).Push<i64>(0).AddSendBuffer(cap_va, 4), resp));
        CHECK(resp.result.IsSuccess());
        return storage_h;
    };
    auto read_storage = [&](Handle storage_h) {
        CHECK(SendIpc(kernel, ctx, storage_h, IpcRequestBuilder().SetCommand(0), resp));
        const Handle accessor_h = resp.move_handles.at(0);
        CHECK(SendIpc(kernel, ctx, accessor_h,
                      IpcRequestBuilder().SetCommand(11).Push<i64>(0).AddRecvBuffer(cap_va, 4), resp));
        CHECK(resp.result.IsSuccess());
        u32 value = 0;
        CHECK(mem.ReadBytes(cap_va, &value, sizeof(value)));
        return value;
    };
    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(10), resp));
    const Handle winding_h = resp.move_handles.at(0);
    u32 reason = 9;
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(0), resp));
    CHECK(resp.ReadOut(0, reason) && reason == 0u);
    CHECK(SendIpc(kernel, ctx, creator_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0x10).Push<u32>(0), resp));
    const Handle child_h = resp.move_handles.at(0);
    const Handle child_in_h = make_storage(0xAAAAu);
    CHECK(SendIpc(kernel, ctx, child_h, IpcRequestBuilder().SetCommand(100).AddMoveHandle(child_in_h), resp));
    const Handle context_h = make_storage(0xC0DEu);
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(21).AddMoveHandle(context_h), resp));
    CHECK(resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(40).AddMoveHandle(child_h), resp));
    CHECK(resp.result.IsSuccess());
    CHECK(!services.PopPendingLibraryAppletRequest());  // only reserved so far
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(30), resp) && resp.result.IsSuccess());
    pending = services.PopPendingLibraryAppletRequest();
    CHECK(pending && pending->applet_id == 0x10u && pending->winds_caller && pending->in_data_buffers.size() == 1);

    auto wound = services.TakeWoundAppletState(*pending);
    CHECK(wound.in_data.empty() && wound.context.size() == 1);
    services.RestoreWoundApplet(std::move(wound));
    services.CompleteActiveLibraryApplet(0, {{0x34, 0x12, 0, 0}});
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(0), resp));
    CHECK(resp.ReadOut(0, reason) && reason == 1u);
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(22), resp) && resp.result.IsSuccess());
    CHECK(read_storage(resp.move_handles.at(0)) == 0xC0DEu);
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(22), resp));
    CHECK(resp.result == am_result::kNoDataInChannel);
    CHECK(SendIpc(kernel, ctx, winding_h, IpcRequestBuilder().SetCommand(11), resp) && resp.result.IsSuccess());
    const Handle calling_h = resp.move_handles.at(0);
    u8 completed = 0;
    CHECK(SendIpc(kernel, ctx, calling_h, IpcRequestBuilder().SetCommand(1), resp));
    CHECK(resp.ReadOut(0, completed) && completed == 1);
    CHECK(SendIpc(kernel, ctx, calling_h, IpcRequestBuilder().SetCommand(101), resp) && resp.result.IsSuccess());
    CHECK(read_storage(resp.move_handles.at(0)) == 0x1234u);

    // 3. appletAE cmd 450 (ISystemProcessCommonFunctions) -> cmd 1 (IApplicationObserver)
    services.SetRunningApplication(0x01009AA000FAA000ULL, true);
    CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(450), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle spcf_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, spcf_h, IpcRequestBuilder().SetCommand(1), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle obs_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, obs_h, IpcRequestBuilder().SetCommand(1), resp));
    CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
    CHECK(SendIpc(kernel, ctx, obs_h, IpcRequestBuilder().SetCommand(2), resp));
    CHECK(resp.result == am_result::kNoDataInChannel);
    CHECK(SendIpc(kernel, ctx, obs_h, IpcRequestBuilder().SetCommand(20), resp));
    u64 obs_app_id = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, obs_app_id) && obs_app_id == 0x01009AA000FAA000ULL);
    CHECK(SendIpc(kernel, ctx, obs_h, IpcRequestBuilder().SetCommand(30), resp));
    u32 obs_focus = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, obs_focus) && obs_focus == 1u);

    // 4. acc:su SaveDataThumbnail cmds 110..113
    Handle acc_h = GetService(kernel, ctx, sm_h, "acc:su");
    const auto uid = services.DefaultUserId();
    const u64 app_a = 0x01009AA000FAA000ULL;
    const u64 app_b = 0x01002B30028F6000ULL;
    VAddr thumb_in = abi::kHeapRegionBase + 0x400000;
    VAddr thumb_out = abi::kHeapRegionBase + 0x410000;
    std::vector<u8> thumb_bytes(256, 0x5Au);
    thumb_bytes[0] = 0x11; thumb_bytes[255] = 0xEE;
    CHECK(mem.WriteBytes(thumb_in, thumb_bytes.data(), thumb_bytes.size()));

    // Absent -> GetSaveDataThumbnailExistence == 0, LoadSaveDataThumbnail == kSaveDataThumbnailEmpty
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(113).Push(uid).Push<u64>(app_a), resp));
    u8 exists = 9;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, exists) && exists == 0);
    CHECK(SendIpc(kernel, ctx, acc_h,
                  IpcRequestBuilder().SetCommand(112).Push(uid).Push<u64>(app_a).AddRecvBuffer(thumb_out, 256),
                  resp));
    CHECK(resp.result == acc_result::kSaveDataThumbnailEmpty);

    // Store for app_a -> exists for app_a, still empty for app_b
    CHECK(SendIpc(kernel, ctx, acc_h,
                  IpcRequestBuilder().SetCommand(110).Push(uid).Push<u64>(app_a).AddSendBuffer(thumb_in, 256),
                  resp));
    CHECK(resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(113).Push(uid).Push<u64>(app_a), resp));
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, exists) && exists == 1);
    CHECK(SendIpc(kernel, ctx, acc_h,
                  IpcRequestBuilder().SetCommand(112).Push(uid).Push<u64>(app_a).AddRecvBuffer(thumb_out, 256),
                  resp));
    CHECK(resp.result.IsSuccess());
    std::vector<u8> loaded(256, 0);
    CHECK(mem.ReadBytes(thumb_out, loaded.data(), loaded.size()));
    CHECK(loaded == thumb_bytes);
    CHECK(SendIpc(kernel, ctx, acc_h,
                  IpcRequestBuilder().SetCommand(112).Push(uid).Push<u64>(app_b).AddRecvBuffer(thumb_out, 256),
                  resp));
    CHECK(resp.result == acc_result::kSaveDataThumbnailEmpty);

    // Clear for app_a -> empty again
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(111).Push(uid).Push<u64>(app_a), resp));
    CHECK(resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(113).Push(uid).Push<u64>(app_a), resp));
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, exists) && exists == 0);

    // 4b. Floating application attach bypasses PlayerSelect in acc:su cmd 52 even with 2 users & skip=false
    {
        // Add a second profile and disable skipAccountSelection
        services.MutateSystemSettings([](SystemSettingsState& st) {
            st.account_settings_flags = 0u;
        });
        std::array<u8, 16> p2_uid{};
        CHECK(services.BeginUserRegistration(p2_uid).IsSuccess());
        CHECK(services.CompleteUserRegistration(p2_uid, true).IsSuccess());

        // Normal launch with 2 users + skip=false returns zero UID
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(52).Push<u8>(0), resp));
        std::array<u8, 16> got_uid{};
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_uid) && HorizonServices::IsZeroUid(got_uid));

        // Floating attach via PopFloatingApplicationForDevelopment -> cmd 52 returns active UID!
        services.SetRunningApplication(0, false);
        services.SetRunningApplication(app_a, true);
        CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(101).SetSendPid(true).Push<u64>(0), resp));
        Handle sys_proxy = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, sys_proxy, IpcRequestBuilder().SetCommand(22), resp));  // GetApplicationCreator
        Handle app_creator = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, app_creator, IpcRequestBuilder().SetCommand(100), resp));  // PopFloatingApplicationForDevelopment
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle float_acc = resp.move_handles[0];
        CHECK(services.IsFloatingAttachPending());
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(52).Push<u8>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_uid) && got_uid == uid);

        // RequestForApplicationToGetForeground (101) clears pending flag -> normal launches ask PlayerSelect again
        CHECK(SendIpc(kernel, ctx, float_acc, IpcRequestBuilder().SetCommand(101), resp) && resp.result.IsSuccess());
        CHECK(!services.IsFloatingAttachPending());
        CHECK(SendIpc(kernel, ctx, acc_h, IpcRequestBuilder().SetCommand(52).Push<u8>(0), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, got_uid) && HorizonServices::IsZeroUid(got_uid));
    }

    // 4c. Player Select (0x10) HOME-cancel fallback returns ResultCancelledByUser (0x27C)
    {
        CHECK(SendIpc(kernel, ctx, creator_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0x10).Push<u32>(0), resp));
        Handle psel_la = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, psel_la, IpcRequestBuilder().SetCommand(10), resp) && resp.result.IsSuccess());
        services.CompleteActiveLibraryApplet(0, {});
        CHECK(SendIpc(kernel, ctx, psel_la, IpcRequestBuilder().SetCommand(101), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle out_st = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, out_st, IpcRequestBuilder().SetCommand(0), resp));
        Handle out_st_acc = resp.move_handles[0];
        VAddr psel_ret_va = abi::kHeapRegionBase + 0x420000;
        CHECK(SendIpc(kernel, ctx, out_st_acc,
                      IpcRequestBuilder().SetCommand(11).Push<i64>(0).AddRecvBuffer(psel_ret_va, 0x18), resp));
        CHECK(resp.result.IsSuccess());
        const u32 expected_cancel = Result{result_module::kAccount, 1}.raw;
        CHECK(mem.ReadOr<u32>(psel_ret_va) == expected_cancel);
    }

    // 5. RomFs O(1) hash index on synthetic RomFS image
    {
        auto push_le32 = [](std::vector<u8>& v, u32 x) {
            for (int i = 0; i < 4; ++i) v.push_back(static_cast<u8>((x >> (i * 8)) & 0xFF));
        };
        auto push_le64 = [](std::vector<u8>& v, u64 x) {
            for (int i = 0; i < 8; ++i) v.push_back(static_cast<u8>((x >> (i * 8)) & 0xFF));
        };
        const u32 kInv = 0xFFFFFFFFu;
        std::vector<u8> dirs;
        // Root dir at 0: parent=0, sibling=inv, child_dir=24, first_file=inv, hash=inv, name_len=0
        push_le32(dirs, 0); push_le32(dirs, kInv); push_le32(dirs, 24);
        push_le32(dirs, kInv); push_le32(dirs, kInv); push_le32(dirs, 0);
        // Child dir "Content" at 24: parent=0, sibling=inv, child_dir=inv, first_file=0, hash=inv, name_len=7
        push_le32(dirs, 0); push_le32(dirs, kInv); push_le32(dirs, kInv);
        push_le32(dirs, 0); push_le32(dirs, kInv); push_le32(dirs, 7);
        for (char c : std::string_view("Content")) dirs.push_back(static_cast<u8>(c));
        while (dirs.size() % 4 != 0) dirs.push_back(0);

        std::vector<u8> files;
        // File "hello.bin" at 0: parent=24, sibling=inv, offset=0, size=5, hash=inv, name_len=9
        push_le32(files, 24); push_le32(files, kInv);
        push_le64(files, 0); push_le64(files, 5);
        push_le32(files, kInv); push_le32(files, 9);
        for (char c : std::string_view("hello.bin")) files.push_back(static_cast<u8>(c));
        while (files.size() % 4 != 0) files.push_back(0);

        const u64 hdr_sz = 0x50;
        const u64 dir_off = hdr_sz;
        const u64 file_off = dir_off + dirs.size();
        const u64 data_off = (file_off + files.size() + 0xFu) & ~0xFULL;
        std::vector<u8> img(static_cast<std::size_t>(data_off + 5), 0);
        auto wr64 = [&](std::size_t o, u64 v) { std::memcpy(img.data() + o, &v, 8); };
        wr64(0x00, hdr_sz);
        wr64(0x18, dir_off); wr64(0x20, dirs.size());
        wr64(0x38, file_off); wr64(0x40, files.size());
        wr64(0x48, data_off);
        std::memcpy(img.data() + dir_off, dirs.data(), dirs.size());
        std::memcpy(img.data() + file_off, files.data(), files.size());
        std::memcpy(img.data() + data_off, "WORLD", 5);

        fs::RomFs romfs;
        CHECK(romfs.Open(std::make_shared<fs::MemoryStorage>(std::move(img))));
        CHECK(romfs.FindDirectory("/").has_value());
        CHECK(romfs.FindDirectory("/Content/").has_value());
        auto f = romfs.FindFile("/Content//hello.bin");
        CHECK(f.has_value() && f->size == 5);
        auto st = romfs.OpenFile("/Content/hello.bin");
        CHECK(st != nullptr);
        auto data = st->ReadAll();
        CHECK(data.size() == 5 && std::memcmp(data.data(), "WORLD", 5) == 0);
    }

    std::printf("  PASS\n");
}

void TestHidNpadConditionAndRoDynamicLoader() {
    std::printf("[Test 15] HidNpadCondition (0x3E200), hid:sys footer, ldr:ro/ro:1 NRO0 + FlagCompress, fsp-srv 510...\n");

    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x010000000000100AULL);
    HorizonServices services(kernel, ServiceProfile::SystemApplet);

    Handle main_th = 0;
    CHECK(kernel.CreateThread(0x8000000, 0, abi::kStackRegionBase + 0x100000, 44, 0, main_th).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    VAddr heap_base = 0;
    CHECK(mem.SetHeapSize(0x800000ULL, heap_base).IsSuccess());

    Handle sm_h = ConnectSm(kernel, ctx);
    ParsedIpcResponse resp{};

    // 1. HidNpadCondition at HID shared memory offset 0x3E200 + hid:sys cmd=315 / cmd=307
    {
        auto shmem = services.HidSharedMemory();
        CHECK(shmem != nullptr);
        u32 cond[4]{};
        // Default OperationMode is Handheld (0) -> last_active_npad_id == 0x20 (Handheld)
        CHECK(shmem->ReadHost(0x3E200, cond, sizeof(cond)));
        CHECK(cond[0] == 0x20u && cond[1] == 1u && cond[2] == 1u && cond[3] == 1u);

        Handle hidsys_h = GetService(kernel, ctx, sm_h, "hid:sys");
        // cmd 315 GetAppletDetailedUiType(0x20): {u8 ui_variant=0, u8 pad[2], u8 footer=4} (4B)
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(315).Push<u32>(0x20u), resp));
        CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 4);
        CHECK(resp.raw_data[0] == 0u && resp.raw_data[1] == 0u && resp.raw_data[2] == 0u && resp.raw_data[3] == 4u);

        // cmd 307 GetNpadSystemExtStyle: Handheld connected (1<<1), No1 disconnected (0)
        u64 style = 99;
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(307).Push<u32>(0x20u), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, style) && style == 2ULL);
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(307).Push<u32>(0u), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, style) && style == 0ULL);

        // Switch to Docked (OperationMode = 1) -> last_active_npad_id == 0 (No1)
        services.SetOperationMode(1u);
        CHECK(shmem->ReadHost(0x3E200, cond, sizeof(cond)));
        CHECK(cond[0] == 0u && cond[1] == 1u);
        CHECK(SendIpc(kernel, ctx, hidsys_h, IpcRequestBuilder().SetCommand(315).Push<u32>(0u), resp));
        CHECK(resp.result.IsSuccess() && resp.raw_data[3] == 12u);

        // Switch back to Handheld (0) and verify hid cmd=120/121 updates hold_type in 0x3E208
        services.SetOperationMode(0u);
        Handle hid_h = GetService(kernel, ctx, sm_h, "hid");
        CHECK(SendIpc(kernel, ctx, hid_h, IpcRequestBuilder().SetCommand(120).Push<u64>(0x80).Push<u64>(0), resp));
        CHECK(resp.result.IsSuccess());
        CHECK(shmem->ReadHost(0x3E200, cond, sizeof(cond)));
        CHECK(cond[0] == 0x20u && cond[2] == 0u);
        u64 hold_out = 99;
        CHECK(SendIpc(kernel, ctx, hid_h, IpcRequestBuilder().SetCommand(121).Push<u64>(0x80), resp));
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, hold_out) && hold_out == 0ULL);
    }

    // 2. ldr:ro + ro:1 + ro:dmnt lifecycle (standard NRO0, FlagAlignedHeader, FlagCompress NRA0)
    {
        std::vector<HorizonServices::DynamicNroModuleInfo> loaded_events;
        std::vector<VAddr> unloaded_events;
        services.SetRoModuleCallbacks(
            [&](HorizonServices::DynamicNroModuleInfo&& info) { loaded_events.push_back(std::move(info)); },
            [&](VAddr base_va, u64) { unloaded_events.push_back(base_va); });

        Handle ro_h = GetService(kernel, ctx, sm_h, "ldr:ro");
        Handle ro1_h = GetService(kernel, ctx, sm_h, "ro:1");
        Handle rodmnt_h = GetService(kernel, ctx, sm_h, "ro:dmnt");
        CHECK(ro_h != 0 && ro1_h != 0 && rodmnt_h != 0);

        // cmd 4 RegisterProcessHandle(pid_placeholder @ 0, CopyHandle kCurrentProcessHandle)
        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(4).SetSendPid(true).Push<u64>(0)
                          .AddCopyHandle(kCurrentProcessHandle),
                      resp));
        CHECK(resp.result.IsSuccess());

        // Register NRR0 (cmd 2)
        const VAddr nrr_va = heap_base + 0x10000;
        std::vector<u8> nrr(0x1000, 0);
        const u32 nrr_magic = 0x3052524Eu;
        const u32 nrr_sz = 0x1000u;
        const u32 hashes_off = 0x350u;
        const u32 num_hashes = 1u;
        std::memcpy(nrr.data() + 0x00, &nrr_magic, 4);
        std::memcpy(nrr.data() + 0x338, &nrr_sz, 4);
        std::memcpy(nrr.data() + 0x340, &hashes_off, 4);
        std::memcpy(nrr.data() + 0x344, &num_hashes, 4);
        CHECK(mem.WriteBytes(nrr_va, nrr.data(), nrr.size()));
        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(2).SetSendPid().Push<u64>(0).Push<u64>(nrr_va).Push<u64>(0x1000),
                      resp));
        CHECK(resp.result.IsSuccess());

        // Helper to build a valid NRO0 (text=0x2000, ro=0x1000, data=0x1000, bss=0x1000)
        auto make_nro = [](u32 flags, u8 id_byte) {
            std::vector<u8> img(0x4000, 0);
            auto wr32 = [&](std::size_t o, u32 v) { std::memcpy(img.data() + o, &v, 4); };
            wr32(0x10, 0x304F524Eu);  // "NRO0"
            wr32(0x18, 0x4000u);      // size
            wr32(0x1C, flags);
            wr32(0x20, 0u);           // text_offset
            wr32(0x24, 0x2000u);      // text_size
            wr32(0x28, 0x2000u);      // ro_offset
            wr32(0x2C, 0x1000u);      // ro_size
            wr32(0x30, 0x3000u);      // data_offset
            wr32(0x34, 0x1000u);      // data_size
            wr32(0x38, 0x1000u);      // bss_size
            std::memset(img.data() + 0x40, id_byte, 0x20);
            // Put `ret` (0xD65F03C0) at text start
            wr32((flags & 1u) ? 0x1000u : 0x0000u, 0xD65F03C0u);
            return img;
        };

        // 2a. FlagAlignedHeader NRO0 (flags = 1)
        const VAddr nro1_va = heap_base + 0x20000;
        const VAddr bss1_va = heap_base + 0x30000;
        auto nro1 = make_nro(1u, 0xA1u);
        std::vector<u8> dirty_bss(0x1000, 0xCCu);
        CHECK(mem.WriteBytes(nro1_va, nro1.data(), nro1.size()));
        CHECK(mem.WriteBytes(bss1_va, dirty_bss.data(), dirty_bss.size()));

        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(0).SetSendPid().Push<u64>(0)
                          .Push<u64>(nro1_va).Push<u64>(0x4000)
                          .Push<u64>(bss1_va).Push<u64>(0x1000),
                      resp));
        u64 base1 = 0;
        CHECK(resp.result.IsSuccess() && resp.ReadOut(0, base1) && base1 >= abi::kCodeRegionBase);
        CHECK(loaded_events.size() == 1 && loaded_events[0].base_va == base1 && loaded_events[0].aligned_header);

        // Verify Horizon memory permissions & states via QueryMemory
        MemoryInfo mi{};
        u32 pi = 0;
        CHECK(mem.QueryMemory(base1, mi, pi).IsSuccess());
        CHECK(mi.state == static_cast<u32>(MemoryState::AliasCode) &&
              mi.permission == static_cast<u32>(MemoryPermission::Read));
        CHECK(mem.QueryMemory(base1 + 0x1000, mi, pi).IsSuccess());
        CHECK(mi.state == static_cast<u32>(MemoryState::AliasCode) &&
              mi.permission == static_cast<u32>(MemoryPermission::ReadExecute));
        CHECK(mem.QueryMemory(base1 + 0x2000, mi, pi).IsSuccess());
        CHECK(mi.state == static_cast<u32>(MemoryState::AliasCode) &&
              mi.permission == static_cast<u32>(MemoryPermission::Read));
        CHECK(mem.QueryMemory(base1 + 0x3000, mi, pi).IsSuccess());
        CHECK(mi.state == static_cast<u32>(MemoryState::AliasCodeData) &&
              mi.permission == static_cast<u32>(MemoryPermission::ReadWrite));
        // Guard page before base1 is Free, source heap is Locked/None, .bss was zeroed
        CHECK(mem.QueryMemory(base1 - 0x1000, mi, pi).IsSuccess() &&
              mi.state == static_cast<u32>(MemoryState::Free));
        CHECK(mem.QueryMemory(nro1_va, mi, pi).IsSuccess() &&
              mi.permission == static_cast<u32>(MemoryPermission::None) &&
              (mi.attribute & static_cast<u32>(MemoryAttribute::Locked)) != 0);
        u32 bss_word = 0xDEADBEEFu;
        CHECK(mem.ReadBytes(base1 + 0x4000, &bss_word, 4) && bss_word == 0u);

        // Duplicate module_id rejected with kAlreadyLoaded
        const VAddr nro_dup_va = heap_base + 0x40000;
        const VAddr bss_dup_va = heap_base + 0x50000;
        CHECK(mem.WriteBytes(nro_dup_va, nro1.data(), nro1.size()));
        CHECK(mem.WriteBytes(bss_dup_va, dirty_bss.data(), dirty_bss.size()));
        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(0).SetSendPid().Push<u64>(0)
                          .Push<u64>(nro_dup_va).Push<u64>(0x4000)
                          .Push<u64>(bss_dup_va).Push<u64>(0x1000),
                      resp));
        CHECK(resp.result == ro_result::kAlreadyLoaded);

        // 2b. FW 23.0.0+ FlagCompress (flags = 3) with NRA0 + LZ4 Frame uncompressed block + SHA-256
        std::vector<u8> payload(0x3000, 0x33u);  // [0x1000..0x4000) decompressed payload
        const u32 ret_insn = 0xD65F03C0u;
        std::memcpy(payload.data(), &ret_insn, 4);
        const fs::Sha256Digest payload_hash = fs::Sha256::Hash(payload.data(), payload.size());

        // Build minimal LZ4 Frame: magic(4) + FLG(0x60) + BD(0x40) + HC(0) + blk(uncompressed) + end(0)
        std::vector<u8> frame;
        auto push32 = [&](u32 v) {
            u8 b[4]; std::memcpy(b, &v, 4);
            frame.insert(frame.end(), b, b + 4);
        };
        push32(0x184D2204u);
        frame.push_back(0x60u);
        frame.push_back(0x40u);
        frame.push_back(0x00u);
        push32(0x80000000u | static_cast<u32>(payload.size()));
        frame.insert(frame.end(), payload.begin(), payload.end());
        push32(0u);

        const u32 comp_total = static_cast<u32>(0x1000 + frame.size());
        const u32 comp_nro_sz = (comp_total + 0xFFFu) & ~0xFFFu;  // 0x5000? Wait: payload=0x3000 -> frame=0x300F -> comp_nro_sz=0x5000 > image_end(0x4000)!
        // Use larger decompressed image (0x6000) with a smaller LZ4-compressed block (<=0x1000) so nro_size (0x2000) < image_end (0x6000)!
        (void)comp_nro_sz;
        {
            std::vector<u8> big_payload(0x5000, 0x55u);
            std::memcpy(big_payload.data(), &ret_insn, 4);
            const fs::Sha256Digest big_hash = fs::Sha256::Hash(big_payload.data(), big_payload.size());
            // Raw LZ4 block: 4 literals (ret_insn), then 1 literal (0x55), then match offset=1 len=0x5000-5!
            std::vector<u8> lz4_blk;
            const std::size_t match_len = big_payload.size() - 5;  // 20475
            lz4_blk.push_back(static_cast<u8>((5u << 4) | 15u));   // 5 literals, extended match
            lz4_blk.insert(lz4_blk.end(), big_payload.begin(), big_payload.begin() + 5);
            lz4_blk.push_back(1u);  // offset lo = 1
            lz4_blk.push_back(0u);  // offset hi = 0
            std::size_t rem = match_len - 19;
            while (rem >= 255) { lz4_blk.push_back(255u); rem -= 255; }
            lz4_blk.push_back(static_cast<u8>(rem));

            std::vector<u8> cframe;
            auto cpush32 = [&](u32 v) {
                u8 b[4]; std::memcpy(b, &v, 4);
                cframe.insert(cframe.end(), b, b + 4);
            };
            cpush32(0x184D2204u);
            cframe.push_back(0x60u);
            cframe.push_back(0x40u);
            cframe.push_back(0x00u);
            cpush32(static_cast<u32>(lz4_blk.size()));
            cframe.insert(cframe.end(), lz4_blk.begin(), lz4_blk.end());
            cpush32(0u);

            std::vector<u8> cnro(0x2000, 0);
            auto cwr32 = [&](std::size_t o, u32 v) { std::memcpy(cnro.data() + o, &v, 4); };
            cwr32(0x10, 0x304F524Eu);  // "NRO0"
            cwr32(0x18, 0x2000u);      // compressed nro_size
            cwr32(0x1C, 3u);           // FlagAlignedHeader | FlagCompress
            cwr32(0x20, 0u);
            cwr32(0x24, 0x3000u);      // text_size
            cwr32(0x28, 0x3000u);      // ro_offset
            cwr32(0x2C, 0x2000u);      // ro_size
            cwr32(0x30, 0x5000u);      // data_offset
            cwr32(0x34, 0x1000u);      // data_size (image_end = 0x6000)
            cwr32(0x38, 0x1000u);      // bss_size
            cwr32(0x3C, 0x80u);        // additional_header_offset
            std::memset(cnro.data() + 0x40, 0xB2u, 0x20);
            // NRA0 additional header at +0x80
            cwr32(0x80 + 0x00, 0x3041524Eu);  // "NRA0"
            cwr32(0x80 + 0x10, static_cast<u32>(0x1000 + cframe.size()));
            cwr32(0x80 + 0x18, 0x20u);
            cwr32(0x80 + 0x1C, 0xE0u);
            std::memcpy(cnro.data() + 0x80 + 0x60, big_hash.data(), 0x20);
            std::memcpy(cnro.data() + 0x1000, cframe.data(), cframe.size());

            const VAddr cnro_va = heap_base + 0x60000;
            const VAddr cbss_va = heap_base + 0x70000;
            // Expanded bss_size = header.bss_size (0x1000) + (0x6000 - 0x2000) = 0x5000
            CHECK(mem.WriteBytes(cnro_va, cnro.data(), cnro.size()));
            CHECK(SendIpc(kernel, ctx, ro_h,
                          IpcRequestBuilder().SetCommand(0).SetSendPid().Push<u64>(0)
                              .Push<u64>(cnro_va).Push<u64>(0x2000)
                              .Push<u64>(cbss_va).Push<u64>(0x5000),
                          resp));
            u64 base2 = 0;
            CHECK(resp.result.IsSuccess() && resp.ReadOut(0, base2) && base2 != base1);
            u32 first_code_word = 0;
            CHECK(mem.ReadBytes(base2 + 0x1000, &first_code_word, 4) && first_code_word == ret_insn);
            u8 tail_data_byte = 0;
            CHECK(mem.ReadBytes(base2 + 0x5FFF, &tail_data_byte, 1) && tail_data_byte == 0x55u);
            CHECK(loaded_events.size() == 2 && loaded_events[1].raw_nro_bytes.size() == 0x6000);

            // Unload compressed NRO
            CHECK(SendIpc(kernel, ctx, ro_h,
                          IpcRequestBuilder().SetCommand(1).SetSendPid().Push<u64>(0).Push<u64>(base2),
                          resp));
            CHECK(resp.result.IsSuccess());
            CHECK(unloaded_events.size() == 1 && unloaded_events[0] == base2);
        }

        // Unload first NRO and verify source heap is restored to RW unlocked
        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(1).SetSendPid().Push<u64>(0).Push<u64>(base1),
                      resp));
        CHECK(resp.result.IsSuccess());
        CHECK(mem.QueryMemory(base1, mi, pi).IsSuccess() &&
              mi.state == static_cast<u32>(MemoryState::Free));
        CHECK(mem.QueryMemory(nro1_va, mi, pi).IsSuccess() &&
              mi.permission == static_cast<u32>(MemoryPermission::ReadWrite) &&
              mi.attribute == 0u);

        // Unregister NRR0
        CHECK(SendIpc(kernel, ctx, ro_h,
                      IpcRequestBuilder().SetCommand(3).SetSendPid().Push<u64>(0).Push<u64>(nrr_va),
                      resp));
        CHECK(resp.result.IsSuccess());
    }

    // 3. fsp-srv cmd=510 OpenSystemDataUpdateEventNotifier -> IEventNotifier -> GetEventHandle
    {
        Handle fsp_h = GetService(kernel, ctx, sm_h, "fsp-srv");
        CHECK(SendIpc(kernel, ctx, fsp_h, IpcRequestBuilder().SetCommand(510), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle notifier_h = resp.move_handles[0];
        CHECK(SendIpc(kernel, ctx, notifier_h, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);
    }

    std::printf("  PASS\n");
}

void TestViSharedSurfacesAndSystemBufferSharing() {
    std::printf("[Test 16] VI Shared Surfaces (8225, 8250..8258), AM SystemBufferSharing (41..43, 20..27), nvmap...\n");

    // 1. Verify Application profile returns kNotSupported for ISelfController::IsSystemBufferSharingEnabled (cmd 41)
    {
        GuestMemory app_mem(32ULL * 1024 * 1024);
        HorizonKernel app_kernel(app_mem, 0x01009AA000FAA000ULL);
        HorizonServices app_services(app_kernel, ServiceProfile::Application);
        Handle th = kInvalidHandle;
        CHECK(app_kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, th).IsSuccess());
        abi::CpuContext* actx = app_mem.GetCpuContext(0);
        VAddr app_heap = 0;
        CHECK(app_mem.SetHeapSize(0x200000ULL, app_heap).IsSuccess());
        Handle sm_h = ConnectSm(app_kernel, actx);
        Handle oe_h = GetService(app_kernel, actx, sm_h, "appletOE");
        ParsedIpcResponse resp{};
        CHECK(SendIpc(app_kernel, actx, oe_h, IpcRequestBuilder().SetCommand(0).SetSendPid(true).Push<u64>(0)
                          .AddCopyHandle(kCurrentProcessHandle), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        Handle proxy_h = resp.move_handles[0];
        CHECK(SendIpc(app_kernel, actx, proxy_h, IpcRequestBuilder().SetCommand(1), resp));
        Handle self_h = resp.move_handles[0];
        CHECK(SendIpc(app_kernel, actx, self_h, IpcRequestBuilder().SetCommand(41), resp));
        CHECK(resp.result == am_result::kNotSupported);
    }

    // 2. Verify SystemApplet profile enables System Buffer Sharing end-to-end
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000001007ULL);
    HorizonServices services(kernel, ServiceProfile::SystemApplet);
    Handle th = kInvalidHandle;
    CHECK(kernel.CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x10000, 44, 0, th).IsSuccess());
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    VAddr heap_base = 0;
    CHECK(mem.SetHeapSize(0x400000ULL, heap_base).IsSuccess());

    Handle sm_h = ConnectSm(kernel, ctx);
    Handle ae_h = GetService(kernel, ctx, sm_h, "appletAE");
    Handle vis_h = GetService(kernel, ctx, sm_h, "vi:s");
    ParsedIpcResponse resp{};

    CHECK(SendIpc(kernel, ctx, ae_h, IpcRequestBuilder().SetCommand(201).SetSendPid(true).Push<u64>(0), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle lib_proxy = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(1), resp));
    Handle self_h = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, lib_proxy, IpcRequestBuilder().SetCommand(4), resp));
    Handle disp_h = resp.move_handles[0];

    // ISelfController cmds 41, 42, 43
    CHECK(SendIpc(kernel, ctx, self_h, IpcRequestBuilder().SetCommand(41), resp));
    CHECK(resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, self_h, IpcRequestBuilder().SetCommand(42), resp));
    u64 buf_id = 0, layer_id = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, buf_id) && resp.ReadOut(8, layer_id));
    CHECK(buf_id == 1 && layer_id == 1);
    CHECK(SendIpc(kernel, ctx, self_h, IpcRequestBuilder().SetCommand(43), resp));
    u64 buf_id2 = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, buf_id2) && buf_id2 == buf_id);

    // vi:s -> IApplicationDisplayService -> ISystemDisplayService
    CHECK(SendIpc(kernel, ctx, vis_h, IpcRequestBuilder().SetCommand(1).Push<u32>(0), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle app_disp = resp.move_handles[0];
    CHECK(SendIpc(kernel, ctx, app_disp, IpcRequestBuilder().SetCommand(101), resp));
    CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
    Handle sys_disp = resp.move_handles[0];

    // Cmd 8225 GetSharedBufferMemoryHandleId -> nvmap_id, size, 0x188B SharedMemoryPoolLayout
    const VAddr layout_va = heap_base + 0x10000;
    CHECK(SendIpc(kernel, ctx, sys_disp,
                  IpcRequestBuilder().SetCommand(8225).SetSendPid(true)
                      .Push<u64>(buf_id).Push<u64>(0x80)
                      .AddRecvBuffer(layout_va, 0x188),
                  resp));
    i32 nvmap_id = 0;
    u64 pool_sz = 0;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, nvmap_id) && resp.ReadOut(8, pool_sz));
    CHECK(nvmap_id > 0 && pool_sz == HorizonServices::kSharedTotalSize);

    i32 num_slots = 0;
    CHECK(mem.ReadBytes(layout_va, &num_slots, 4) && num_slots == 5);
    u64 slot4_off = 0, slot4_sz = 0;
    i32 slot4_w = 0, slot4_h = 0;
    CHECK(mem.ReadBytes(layout_va + 8 + 4 * 0x18 + 0, &slot4_off, 8));
    CHECK(mem.ReadBytes(layout_va + 8 + 4 * 0x18 + 8, &slot4_sz, 8));
    CHECK(mem.ReadBytes(layout_va + 8 + 4 * 0x18 + 16, &slot4_w, 4));
    CHECK(mem.ReadBytes(layout_va + 8 + 4 * 0x18 + 20, &slot4_h, 4));
    CHECK(slot4_off == 4ULL * 0x3C0000ULL && slot4_sz == 0x3C0000ULL && slot4_w == 1280 && slot4_h == 720);

    // Verify /dev/nvmap FromId + Param(Size) resolves the shared buffer
    i32 handle_from_id = 0;
    CHECK(services.Video().NvMap().FromId(nvmap_id, handle_from_id) == video::kNvResultSuccess);
    i32 nvmap_sz = 0;
    CHECK(services.Video().NvMap().Param(handle_from_id, video::NvMapHandleParam::Size, nvmap_sz) == video::kNvResultSuccess);
    CHECK(static_cast<u64>(nvmap_sz) == pool_sz);

    // Cmds 8250, 8252, 8256, 8254 (alternates slots 3 and 4), 8255, 8257, 8258, 8253, 8251
    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8250).SetSendPid(true).Push<u64>(layer_id).Push<u64>(0x80), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8252).Push<u64>(layer_id), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8256).Push<u64>(layer_id), resp));
    CHECK(resp.result.IsSuccess() && resp.copy_handles.size() == 1);

    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8254).Push<u64>(layer_id), resp));
    CHECK(resp.result.IsSuccess() && resp.raw_data.size() >= 0x40);
    i32 slots_out[4]{};
    i64 target_slot1 = -1;
    std::memcpy(slots_out, resp.raw_data.data() + 0x24, sizeof(slots_out));
    CHECK(resp.ReadOut(0x38, target_slot1));
    CHECK(slots_out[0] == 3 && slots_out[1] == 4 && slots_out[2] == -1 && target_slot1 == 3);

    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8254).Push<u64>(layer_id), resp));
    i64 target_slot2 = -1;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0x38, target_slot2) && target_slot2 == 4);

    // Cmd 8257 FillSharedFrameBufferColor on slot 3 (red = 0xFF, green = 0x11, blue = 0x22, alpha = 0xFF)
    VAddr dirty_va = 0;
    u64 dirty_sz = 0;
    services.SetHostRamDirtyCallback([&](VAddr va, u64 sz) { dirty_va = va; dirty_sz = sz; });
    CHECK(SendIpc(kernel, ctx, sys_disp,
                  IpcRequestBuilder().SetCommand(8257)
                      .Push<u32>(0xFFu).Push<u32>(0x11u).Push<u32>(0x22u).Push<u32>(0xFFu)
                      .Push<u64>(layer_id).Push<i64>(3),
                  resp));
    CHECK(resp.result.IsSuccess());
    CHECK(dirty_va == services.SharedBufferGuestVa() + 3ULL * 0x3C0000ULL && dirty_sz == 0x3C0000ULL);
    u32 filled_px = 0;
    CHECK(mem.ReadBytes(dirty_va, &filled_px, 4) && filled_px == 0xFF2211FFu);

    // Cmd 8255 PresentSharedFrameBuffer & Cmd 8258 CancelSharedFrameBuffer
    const u64 frames_before = services.QueuedFramesCount();
    IpcRequestBuilder pres;
    pres.SetCommand(8255);
    for (int i = 0; i < 16; ++i) pres.Push<u32>(0);  // 0x40B fence+crop+transform+interval+pad
    pres.Push<u64>(layer_id).Push<i64>(3);
    CHECK(SendIpc(kernel, ctx, sys_disp, pres, resp) && resp.result.IsSuccess());
    CHECK(services.QueuedFramesCount() == frames_before + 1);
    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8258).Push<u64>(layer_id).Push<i64>(4), resp) && resp.result.IsSuccess());

    // IDisplayController cmds 22, 24, 26 write Tegra block-linear swizzled capture into slots 0, 1, 2
    std::vector<u8> cap(HorizonServices::kCaptureImageBytes, 0);
    // Pixel (0, 0) = (0xAA, 0xBB, 0xCC, 0xFF) maps to GOB 0 offset 0 in block-linear layout
    cap[0] = 0xAA; cap[1] = 0xBB; cap[2] = 0xCC; cap[3] = 0xFF;
    services.SetCaptureImage(2u, cap);  // CallerApplet -> pool slot 2
    CHECK(SendIpc(kernel, ctx, disp_h, IpcRequestBuilder().SetCommand(26), resp));
    u8 was_written = 0;
    i32 cap_slot = -1;
    CHECK(resp.result.IsSuccess() && resp.ReadOut(0, was_written) && resp.ReadOut(4, cap_slot));
    CHECK(was_written == 1u && cap_slot == 2);
    u8 slot2_px[4]{};
    CHECK(mem.ReadBytes(services.SharedBufferGuestVa() + 2ULL * 0x3C0000ULL, slot2_px, 4));
    CHECK(slot2_px[0] == 0xAA && slot2_px[1] == 0xBB && slot2_px[2] == 0xCC && slot2_px[3] == 0xFF);

    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8253).Push<u64>(layer_id), resp) && resp.result.IsSuccess());
    CHECK(SendIpc(kernel, ctx, sys_disp, IpcRequestBuilder().SetCommand(8251).Push<u64>(layer_id), resp) && resp.result.IsSuccess());
    std::printf("  PASS\n");
}

void TestAddressArbiterAndProcessMemoryAccounting() {
    std::printf("[Test 17] KAddressArbiter (svc 0x34/0x35), UsedProcessMemoryBytes, and retail SAC services...\n");

    GuestMemory mem(16ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100152000022000ULL);
    HorizonServices services(kernel, ServiceProfile::Application);
    kernel.SetSystemResourceSize(0x400000ULL);

    // Map code + main stack + shared memory (shared must NOT count toward UsedProcessMemoryBytes)
    const VAddr code_va = abi::kCodeRegionBase;
    CHECK(mem.MapPages(code_va, 0x20000ULL, MemoryState::Code, MemoryPermission::ReadExecute).IsSuccess());
    const VAddr stack_va = abi::kStackRegionBase;
    CHECK(mem.MapPages(stack_va, 0x10000ULL, MemoryState::Stack, MemoryPermission::ReadWrite).IsSuccess());
    const VAddr shmem_va = abi::kAliasRegionBase + 0x100000ULL;
    CHECK(mem.MapPages(shmem_va, 0x400000ULL, MemoryState::Shared, MemoryPermission::Read).IsSuccess());

    Handle t0_h = kInvalidHandle;
    Handle t1_h = kInvalidHandle;
    std::shared_ptr<KThread> t0, t1;
    CHECK(kernel.CreateThread(code_va, 0, stack_va + 0x10000ULL, 44, 0, t0_h, &t0).IsSuccess());
    CHECK(kernel.CreateThread(code_va, 0, stack_va + 0x8000ULL, 44, 1, t1_h, &t1).IsSuccess());
    t0->SetState(ThreadState::Running);
    t1->SetState(ThreadState::Running);
    abi::CpuContext* ctx0 = mem.GetCpuContext(t0->Slot());
    abi::CpuContext* ctx1 = mem.GetCpuContext(t1->Slot());
    CHECK(ctx0 != nullptr && ctx1 != nullptr);

    // 1. SvcGetInfo(7/22) excludes Shared memory and counts full COW SetHeapSize + SvcGetInfo(16) returns sysres
    auto get_info = [&](u32 info_type) -> u64 {
        ctx0->x[0] = 0;
        ctx0->x[1] = info_type;
        ctx0->x[2] = kCurrentProcessHandle;
        ctx0->x[3] = 0;
        kernel.DispatchSvc(ctx0, 0x29);
        CHECK(ctx0->x[0] == svc_result::kSuccess.raw);
        return ctx0->x[1];
    };
    const u64 used_before_heap = get_info(22);
    CHECK(used_before_heap == get_info(7));
    // Must be code (0x20000) + stack (0x10000) + 2*TLS (0x2000) = 0x32000, NOT +0x400000 Shared!
    CHECK(used_before_heap == 0x32000ULL);
    CHECK(get_info(16) == 0x400000ULL);

    VAddr heap_base = 0;
    CHECK(mem.SetHeapSize(0x200000ULL, heap_base).IsSuccess());
    const u64 used_after_heap = get_info(22);
    CHECK(used_after_heap == used_before_heap + 0x200000ULL);

    // Aliased thread stack (MapMemory) must NOT double-count physical memory in UsedProcessMemoryBytes
    const VAddr alias_stack_va = abi::kStackRegionBase + 0x40000ULL;
    CHECK(mem.MapMemory(alias_stack_va, heap_base + 0x10000ULL, 0x10000ULL).IsSuccess());
    CHECK(get_info(22) == used_after_heap);

    // 2. KAddressArbiter: WaitIfEqual (infinite timeout = -1) + SignalAndModifyByWaitingCountIfEqual (AutoClear)
    const VAddr light_ev_va = heap_base + 0x20000ULL;
    CHECK(mem.Write<i32>(light_ev_va, 1));  // LightEvent Waiting state

    // WaitIfEqual mismatch -> kInvalidState
    ctx0->x[0] = light_ev_va;
    ctx0->x[1] = 2;  // WaitIfEqual
    ctx0->x[2] = 0;  // mismatch (cur=1)
    ctx0->x[3] = static_cast<u64>(-1LL);
    kernel.DispatchSvc(ctx0, 0x34);
    CHECK(ctx0->x[0] == svc_result::kInvalidState.raw);
    CHECK(t0->State() == ThreadState::Running);

    // WaitIfEqual match with infinite timeout -> Waiting, MUST NOT time out on PollWaitingThreads(true)
    ctx0->halt_reason = 0;
    ctx0->x[0] = light_ev_va;
    ctx0->x[1] = 2;
    ctx0->x[2] = 1;
    ctx0->x[3] = static_cast<u64>(-1LL);
    kernel.DispatchSvc(ctx0, 0x34);
    CHECK(t0->State() == ThreadState::Waiting);
    CHECK(ctx0->halt_reason == static_cast<u32>(abi::HaltReason::Yield));
    CHECK(kernel.PollWaitingThreads(true) == 1u);  // only t1 running; t0 stays waiting!
    CHECK(t0->State() == ThreadState::Waiting);

    // t1 signals AutoClear LightEvent (SignalAndModifyByWaitingCountIfEqual, val=1, count=1):
    // 1 waiter <= count(1) -> writes val-1 = 0 and wakes t0 with kSuccess!
    ctx1->x[0] = light_ev_va;
    ctx1->x[1] = 2;  // SignalAndModifyByWaitingCountIfEqual
    ctx1->x[2] = 1;
    ctx1->x[3] = 1;
    kernel.DispatchSvc(ctx1, 0x35);
    CHECK(ctx1->x[0] == svc_result::kSuccess.raw);
    i32 ev_after = -1;
    CHECK(mem.Read<i32>(light_ev_va, ev_after) && ev_after == 0);
    CHECK(t0->State() == ThreadState::Running);
    CHECK(ctx0->x[0] == svc_result::kSuccess.raw);

    // SignalAndModifyByWaitingCountIfEqual with 0 waiters increments val -> val+1
    CHECK(mem.Write<i32>(light_ev_va, 1));
    ctx1->x[0] = light_ev_va;
    ctx1->x[1] = 2;
    ctx1->x[2] = 1;
    ctx1->x[3] = 1;
    kernel.DispatchSvc(ctx1, 0x35);
    CHECK(ctx1->x[0] == svc_result::kSuccess.raw);
    CHECK(mem.Read<i32>(light_ev_va, ev_after) && ev_after == 2);

    // ManualClear: WaitIfEqual -> SignalAndIncrementIfEqual (val=1, count=-1) wakes t0 and writes 2
    CHECK(mem.Write<i32>(light_ev_va, 1));
    ctx0->x[0] = light_ev_va;
    ctx0->x[1] = 2;
    ctx0->x[2] = 1;
    ctx0->x[3] = static_cast<u64>(-1LL);
    kernel.DispatchSvc(ctx0, 0x34);
    CHECK(t0->State() == ThreadState::Waiting);
    ctx1->x[0] = light_ev_va;
    ctx1->x[1] = 1;  // SignalAndIncrementIfEqual
    ctx1->x[2] = 1;
    ctx1->x[3] = static_cast<u64>(-1LL);
    kernel.DispatchSvc(ctx1, 0x35);
    CHECK(ctx1->x[0] == svc_result::kSuccess.raw);
    CHECK(mem.Read<i32>(light_ev_va, ev_after) && ev_after == 2);
    CHECK(t0->State() == ThreadState::Running && ctx0->x[0] == svc_result::kSuccess.raw);

    // Finite timeout expires cleanly in PollWaitingThreads(true) with kTimedOut
    CHECK(mem.Write<i32>(light_ev_va, 1));
    t1->SetState(ThreadState::Waiting);  // stall all threads so expire_earliest fires
    ctx0->x[0] = light_ev_va;
    ctx0->x[1] = 2;
    ctx0->x[2] = 1;
    ctx0->x[3] = 5000000ULL;
    kernel.DispatchSvc(ctx0, 0x34);
    CHECK(t0->State() == ThreadState::Waiting);
    CHECK(kernel.PollWaitingThreads(true) == 1u);
    CHECK(t0->State() == ThreadState::Running && ctx0->x[0] == svc_result::kTimedOut.raw);

    // 3. Retail Application SAC services newly exposed (npns:u, lp2p:app, caps:u, grc:c, nfc:mf:u, pcm, jit:u)
    t1->SetState(ThreadState::Running);
    Handle sm_h = ConnectSm(kernel, ctx0);
    CHECK(sm_h != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "npns:u") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "lp2p:app") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "caps:u") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "grc:c") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "nfc:mf:u") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "pcm") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "jit:u") != kInvalidHandle);

    // 4. mii:u BuildDefault & Get(SourceFlag::Default) return 6 valid RFC 4122 UUID v4 Guest Miis
    //    ((create_id[8] & 0xC0) == 0x80) required by nn::mii::CreateId::IsValid() in retail games.
    {
        Handle mii_h = GetService(kernel, ctx0, sm_h, "mii:u");
        CHECK(mii_h != kInvalidHandle);
        ParsedIpcResponse r{};
        CHECK(SendIpc(kernel, ctx0, mii_h, IpcRequestBuilder().SetCommand(0).Push<u32>(0), r));
        CHECK(r.result.IsSuccess() && r.move_handles.size() == 1);
        Handle db_h = r.move_handles[0];
        CHECK(SendIpc(kernel, ctx0, db_h, IpcRequestBuilder().SetCommand(6).Push<u32>(0), r));
        CHECK(r.result.IsSuccess() && r.raw_data.size() >= 0x58);
        CHECK((r.raw_data[6] & 0xF0u) == 0x40u);
        CHECK((r.raw_data[8] & 0xC0u) == 0x80u);

        // SourceFlag::Default (2) MUST return 6 Guest Miis (source == 1) with valid RFC 4122 UUIDs.
        CHECK(SendIpc(kernel, ctx0, db_h, IpcRequestBuilder().SetCommand(2).Push<u32>(2), r));
        u32 def_cnt = 0;
        CHECK(r.result.IsSuccess() && r.ReadOut(0, def_cnt) && def_cnt == 6u);
        const VAddr mii_out_va = abi::kHeapRegionBase + 0x24000;
        CHECK(SendIpc(kernel, ctx0, db_h,
                      IpcRequestBuilder().SetCommand(3).Push<u32>(2).AddRecvBuffer(mii_out_va, 6 * 0x5C),
                      r));
        i32 got_cnt = 0;
        CHECK(r.result.IsSuccess() && r.ReadOut(0, got_cnt) && got_cnt == 6);
        for (u32 i = 0; i < 6; ++i) {
            u8 cid[16]{};
            u32 src = 0;
            CHECK(mem.ReadBytes(mii_out_va + i * 0x5C, cid, 16));
            CHECK(mem.ReadBytes(mii_out_va + i * 0x5C + 0x58, &src, 4));
            CHECK((cid[6] & 0xF0u) == 0x40u);
            CHECK((cid[8] & 0xC0u) == 0x80u);
            CHECK(src == 1u);
        }
    }

    // 5. IApplicationFunctions::GetDisplayVersion returns the active title's NACP display_version.
    {
        InstalledTitleEntry mk8{};
        mk8.title_id = kernel.Process().ProgramId();
        mk8.name = "Test Title";
        mk8.author = "Nintendo";
        mk8.display_version = "4.0.1";
        services.RegisterTitle(mk8);
        Handle oe_h = GetService(kernel, ctx0, sm_h, "appletOE");
        CHECK(oe_h != kInvalidHandle);
        ParsedIpcResponse r{};
        CHECK(SendIpc(kernel, ctx0, oe_h,
                      IpcRequestBuilder().SetCommand(0).SetSendPid(true).AddCopyHandle(kCurrentProcessHandle).Push<u64>(0),
                      r));
        CHECK(r.result.IsSuccess() && r.move_handles.size() == 1);
        Handle proxy_h = r.move_handles[0];
        CHECK(SendIpc(kernel, ctx0, proxy_h, IpcRequestBuilder().SetCommand(20), r));
        CHECK(r.result.IsSuccess() && r.move_handles.size() == 1);
        Handle app_fn_h = r.move_handles[0];
        CHECK(SendIpc(kernel, ctx0, app_fn_h, IpcRequestBuilder().SetCommand(23), r));
        CHECK(r.result.IsSuccess() && r.raw_data.size() >= 16);
        CHECK(std::strcmp(reinterpret_cast<const char*>(r.raw_data.data()), "4.0.1") == 0);
    }

    // 6. fatal:u ThrowFatalWithCpuContext records Atmosphere 2MMM-DDDD report; policy=1 (ErrorReport) does not halt.
    {
        Handle fatal_h = GetService(kernel, ctx0, sm_h, "fatal:u");
        CHECK(fatal_h != kInvalidHandle);
        ParsedIpcResponse r{};
        CHECK(SendIpc(kernel, ctx0, fatal_h,
                      IpcRequestBuilder().SetCommand(1).Push<u32>(0x202u).Push<u32>(0u).Push<u64>(0u).Push<u32>(1u),
                      r));
        CHECK(r.result.IsSuccess());
        CHECK(!services.HasFatalError());

        std::vector<u8> fctx(0x248, 0);
        const u64 f_lr = 0x8210998ULL;
        const u64 f_sp = 0x700012340ULL;
        const u64 f_pc = 0x8251010ULL;
        const u64 f_bt0 = 0x820fcbcULL;
        const u64 f_bt1 = 0x8801e04ULL;
        const u64 f_base = 0x8004000ULL;
        const u32 f_bt_cnt = 2;
        std::memcpy(fctx.data() + 0x0F0, &f_lr, 8);
        std::memcpy(fctx.data() + 0x0F8, &f_sp, 8);
        std::memcpy(fctx.data() + 0x100, &f_pc, 8);
        std::memcpy(fctx.data() + 0x130, &f_bt0, 8);
        std::memcpy(fctx.data() + 0x138, &f_bt1, 8);
        std::memcpy(fctx.data() + 0x230, &f_base, 8);
        std::memcpy(fctx.data() + 0x240, &f_bt_cnt, 4);
        const VAddr fctx_va = abi::kHeapRegionBase + 0x22000;
        CHECK(mem.WriteBytes(fctx_va, fctx.data(), fctx.size()));
        CHECK(SendIpc(kernel, ctx0, fatal_h,
                      IpcRequestBuilder()
                          .SetCommand(2)
                          .Push<u32>(0x202u)
                          .Push<u32>(0u)
                          .Push<u64>(0u)
                          .Push<u32>(0u)
                          .AddSendBuffer(fctx_va, fctx.size()),
                      r));
        CHECK(r.result.IsSuccess());
        CHECK(services.HasFatalError());
        const auto rep = services.CopyFatalError();
        CHECK(rep.error_code == 0x202u);
        CHECK((rep.error_code & 0x1FFu) == 2u);
        CHECK(((rep.error_code >> 9) & 0x1FFFu) == 1u);
        CHECK(rep.pc == f_pc);
        CHECK(rep.lr == f_lr);
        CHECK(rep.sp == f_sp);
        CHECK(rep.start_address == f_base);
        CHECK(rep.backtrace.size() == 2 && rep.backtrace[0] == f_bt0 && rep.backtrace[1] == f_bt1);
        services.ClearFatalError();
        CHECK(!services.HasFatalError());
    }

    // 7. Real main.npdm ACI0 Service Access Control (SAC) gating:
    // Build minimal META + ACI0 + SAC allowing "pctl:r", "prepo:*", "vi:u" (and server entry "srv:x").
    std::vector<u8> sac;
    auto push_sac = [&](const char* s, bool is_server) {
        const std::size_t len = std::strlen(s);
        sac.push_back(static_cast<u8>((is_server ? 0x80u : 0x00u) | ((len - 1u) & 0x07u)));
        sac.insert(sac.end(), s, s + len);
    };
    push_sac("pctl:r", false);
    push_sac("prepo:*", false);
    push_sac("vi:u", false);
    push_sac("vi:m", true);  // server-only entry must NOT grant client access!

    std::vector<u8> npdm(0x80 + 0x30 + sac.size(), 0);
    std::memcpy(npdm.data(), "META", 4);
    const u32 aci0_off = 0x80u;
    const u32 aci0_sz = static_cast<u32>(0x30 + sac.size());
    std::memcpy(npdm.data() + 0x70, &aci0_off, 4);
    std::memcpy(npdm.data() + 0x74, &aci0_sz, 4);
    std::memcpy(npdm.data() + aci0_off, "ACI0", 4);
    const u32 sac_off = 0x30u;
    const u32 sac_sz = static_cast<u32>(sac.size());
    std::memcpy(npdm.data() + aci0_off + 0x28, &sac_off, 4);
    std::memcpy(npdm.data() + aci0_off + 0x2C, &sac_sz, 4);
    std::memcpy(npdm.data() + aci0_off + sac_off, sac.data(), sac.size());

    services.SetAllowedServicesFromNpdm(npdm);
    CHECK(services.HasNpdmSac());
    CHECK(services.IsServiceAllowedBySac("pctl:r"));
    CHECK(services.IsServiceAllowedBySac("prepo:a2"));
    CHECK(services.IsServiceAllowedBySac("vi:u"));
    CHECK(!services.IsServiceAllowedBySac("vi:m"));
    CHECK(!services.IsServiceAllowedBySac("pctl:s"));
    // SAC-granted privileged services MUST succeed even under ServiceProfile::Application!
    CHECK(GetService(kernel, ctx0, sm_h, "pctl:r") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "prepo:a2") != kInvalidHandle);
    CHECK(GetService(kernel, ctx0, sm_h, "vi:u") != kInvalidHandle);
    // Services outside SAC MUST return SM::NotAllowed (0x1015)!
    auto expect_sm_denied = [&](const char* name) {
        u8 name8[8]{};
        std::memcpy(name8, name, std::min<std::size_t>(std::strlen(name), 8));
        u64 packed = 0;
        std::memcpy(&packed, name8, 8);
        ParsedIpcResponse r{};
        CHECK(SendIpc(kernel, ctx0, sm_h, IpcRequestBuilder().SetCommand(1).Push<u64>(packed), r));
        CHECK(r.result == sm_result::kNotAllowed);
    };
    expect_sm_denied("vi:m");
    expect_sm_denied("pctl:s");

    // 5. OfflineWeb standalone InData contains .htdocs/ document path for Cruiser SplitPath
    auto off_in = HorizonServices::BuildStandaloneAppletInData(
        0x010000000000100FULL, 0u, services.DefaultUserId());
    CHECK(off_in.size() >= 2);
    const std::string_view off_tlv(reinterpret_cast<const char*>(off_in[1].data()), off_in[1].size());
    CHECK(off_tlv.find("legallines.htdocs/index.html") != std::string_view::npos);
    std::printf("  PASS\n");
}

}  // namespace

// ============================================================================
// LDN: virtual network state machine, UDP sockets and ldn:u IPC with deferral
// ============================================================================
namespace ldnt {

using namespace wasmnx::runtime::ldn;

constexpr u32 kHostIp = 0x0A720001u;
constexpr u32 kStaIp = 0x0A720002u;
constexpr u32 kSta2Ip = 0x0A720003u;
constexpr u64 kLcid = 0x0100152000022000ULL;

void Pump(const std::vector<VirtualNetwork*>& nets) {
    std::vector<u8> buf(0x20000);
    for (int round = 0; round < 32; ++round) {
        bool moved = false;
        for (auto* src : nets) {
            while (std::size_t n = src->PopOutbound(buf.data(), buf.size())) {
                moved = true;
                for (auto* dst : nets) {
                    if (dst != src) dst->PushInbound(buf.data(), n);
                }
            }
        }
        if (!moved) break;
    }
}

UserConfig MakeUser(const char* name) {
    UserConfig u{};
    std::memcpy(u.user_name, name, std::strlen(name));
    return u;
}

NetworkConfig MakeConfig(u16 version) {
    NetworkConfig c{};
    c.intent_id.local_communication_id = kLcid;
    c.intent_id.scene_id = 7;
    c.node_count_max = 8;
    c.local_communication_version = version;
    return c;
}

ScanFilter LcidFilter() {
    ScanFilter f{};
    f.network_id.intent_id.local_communication_id = kLcid;
    f.flag = scan_filter_flag::kLocalCommunicationId;
    return f;
}

struct GuestClient {
    std::unique_ptr<GuestMemory> mem;
    std::unique_ptr<HorizonKernel> kernel;
    std::unique_ptr<HorizonServices> services;
    std::shared_ptr<KThread> thread;
    abi::CpuContext* ctx = nullptr;
    Handle iface = kInvalidHandle;
    Handle bsd = kInvalidHandle;
    VAddr scratch = 0;

    explicit GuestClient(VirtualNetwork& net, bool enabled = true) {
        net.SetEnabled(enabled);
        mem = std::make_unique<GuestMemory>(64ULL * 1024 * 1024);
        kernel = std::make_unique<HorizonKernel>(*mem, kLcid);
        services = std::make_unique<HorizonServices>(*kernel);
        AttachNetwork(*kernel, &net);
        Handle h = kInvalidHandle;
        CHECK(kernel->CreateThread(abi::kCodeRegionBase, 0, abi::kStackRegionBase + 0x20000, 44, 0, h, &thread)
                  .IsSuccess());
        thread->SetState(ThreadState::Running);
        ctx = mem->GetCpuContext(thread->Slot());
        CHECK(ctx != nullptr);
        ctx->x[1] = 0x400000ULL;
        kernel->DispatchSvc(ctx, 0x01);  // svcSetHeapSize
        CHECK(ctx->x[0] == 0);
        scratch = abi::kHeapRegionBase + 0x10000;
        Handle sm = ConnectSm(*kernel, ctx);
        bsd = GetService(*kernel, ctx, sm, "bsd:u");
        Handle creator = GetService(*kernel, ctx, sm, "ldn:u");
        ParsedIpcResponse resp{};
        CHECK(SendIpc(*kernel, ctx, creator, IpcRequestBuilder().SetCommand(0), resp));
        CHECK(resp.result.IsSuccess() && resp.move_handles.size() == 1);
        iface = resp.move_handles[0];
    }
    ~GuestClient() { AttachNetwork(*kernel, nullptr); }

    // Returns false when the request parked the thread.
    bool Send(const IpcRequestBuilder& b, ParsedIpcResponse& out) { return SendOn(iface, b, out); }
    bool SendOn(Handle session, const IpcRequestBuilder& b, ParsedIpcResponse& out) {
        u8 msg[0x100]{};
        CHECK(b.Build(msg, sizeof(msg)));
        CHECK(mem->WriteBytes(ctx->tpidrro_el0, msg, sizeof(msg)));
        ctx->x[0] = session;
        ctx->halt_reason = 0;
        kernel->DispatchSvc(ctx, 0x21);
        if (thread->State() == ThreadState::Waiting) return false;
        return ReadReply(out);
    }
    bool Resume(ParsedIpcResponse& out) {
        kernel->PollWaitingThreads();
        if (thread->State() == ThreadState::Waiting) return false;
        return ReadReply(out);
    }
    bool ReadReply(ParsedIpcResponse& out) {
        CHECK(ctx->x[0] == 0);
        u8 reply[0x100]{};
        CHECK(mem->ReadBytes(ctx->tpidrro_el0, reply, sizeof(reply)));
        out = {};
        CHECK(ParsedIpcResponse::Parse(reply, sizeof(reply), false, false, out));
        return true;
    }
    Result Simple(u32 cmd) {
        ParsedIpcResponse r{};
        CHECK(Send(IpcRequestBuilder().SetCommand(cmd), r));
        return r.result;
    }
    u32 GetState() {
        ParsedIpcResponse r{};
        CHECK(Send(IpcRequestBuilder().SetCommand(0), r));
        u32 s = 0xFFFF;
        CHECK(r.ReadOut(0, s));
        return s;
    }
};

}  // namespace ldnt

void TestLdnVirtualNetwork() {
    using namespace ldnt;
    std::printf("[Test 18] LDN virtual network, UDP sockets and ldn:u IPC deferral...\n");

    // ---- state machine between three directly driven networks ----
    {
        VirtualNetwork host, sta, sta2;
        host.Configure(kHostIp, kDefaultNetmask, true);
        sta.Configure(kStaIp, kDefaultNetmask, true);
        sta2.Configure(kSta2Ip, kDefaultNetmask, true);
        const std::vector<VirtualNetwork*> all{&host, &sta, &sta2};

        CHECK(host.LdnOpenAccessPoint() == ldn_result::kInvalidState);  // not initialized
        CHECK(host.LdnInitialize().IsSuccess());
        CHECK(host.LdnOpenAccessPoint().IsSuccess());
        const u8 adv[5] = {'h', 'e', 'l', 'l', 'o'};
        CHECK(host.LdnSetAdvertiseData(adv).IsSuccess());
        SecurityConfig sec{};
        sec.security_mode = 1;
        CHECK(host.LdnCreateNetwork(sec, nullptr, MakeUser("host"), MakeConfig(1)).IsSuccess());
        CHECK(host.LdnState() == State::AccessPointCreated);
        NetworkInfo hinfo{};
        CHECK(host.LdnGetNetworkInfo(hinfo).IsSuccess());
        CHECK(hinfo.ldn.node_count == 1 && hinfo.ldn.nodes[0].ipv4_address == kHostIp);
        CHECK(hinfo.common.channel == 6 && hinfo.common.ssid.length == 32);

        CHECK(sta.LdnInitialize().IsSuccess());
        CHECK(sta.LdnOpenStation().IsSuccess());
        sta.LdnSendScanRequest();
        Pump(all);
        NetworkInfo found[4]{};
        CHECK(sta.LdnCollectScanResults(found, LcidFilter()) == 1);
        CHECK(found[0].ldn.advertise_data_size == 5 && std::memcmp(found[0].ldn.advertise_data, "hello", 5) == 0);
        CHECK(found[0].network_id.session_id.high == hinfo.network_id.session_id.high);
        ScanFilter other = LcidFilter();
        other.network_id.intent_id.local_communication_id = 0x0100000000001234ULL;
        CHECK(sta.LdnCollectScanResults(std::span(found + 1, 3), other) == 0);

        CHECK(sta.LdnBeginConnect(found[0], MakeUser("guest"), 1).IsSuccess());
        CHECK(sta.LdnConnectStatus(false) == VirtualNetwork::kConnectPending);
        CHECK(!sta.ConnectSignal()->IsSignaled());
        Pump(all);
        CHECK(sta.ConnectSignal()->IsSignaled());
        CHECK(sta.LdnConnectStatus(false).IsSuccess());
        CHECK(sta.LdnState() == State::StationConnected);
        CHECK(host.LdnGetNetworkInfo(hinfo).IsSuccess());
        CHECK(hinfo.ldn.node_count == 2 && hinfo.ldn.nodes[1].ipv4_address == kStaIp);
        CHECK(std::memcmp(hinfo.ldn.nodes[1].user_name, "guest", 6) == 0);
        NodeLatestUpdate upd[8]{};
        CHECK(host.LdnGetNetworkInfoLatestUpdate(hinfo, upd).IsSuccess());
        CHECK(upd[0].state_change == node_state_change::kConnect);
        CHECK(upd[1].state_change == node_state_change::kConnect);
        CHECK(host.LdnGetNetworkInfoLatestUpdate(hinfo, upd).IsSuccess());
        CHECK(upd[1].state_change == node_state_change::kNone);
        NetworkInfo sinfo{};
        CHECK(sta.LdnGetNetworkInfo(sinfo).IsSuccess());
        CHECK(sinfo.ldn.node_count == 2);

        // version mismatch is rejected by the host
        CHECK(sta2.LdnInitialize().IsSuccess());
        CHECK(sta2.LdnOpenStation().IsSuccess());
        CHECK(sta2.LdnBeginConnect(found[0], MakeUser("late"), 2).IsSuccess());
        Pump(all);
        CHECK(sta2.ConnectSignal()->IsSignaled());
        CHECK(sta2.LdnConnectStatus(false) == ldn_result::kVersionTooHigh);
        CHECK(sta2.LdnState() == State::StationOpened);

        // ---- UDP over the virtual subnet ----
        CHECK(host.SocketsAvailable() && sta.SocketsAvailable());
        const i32 hs = host.SocketCreate(2, 17);
        const i32 ss = sta.SocketCreate(2, 17);
        const i32 s2 = sta2.SocketCreate(2, 17);
        CHECK(hs > 0 && ss > 0 && s2 > 0);
        CHECK(host.SocketBind(hs, {0, 12345}) == 0);
        CHECK(sta.SocketBind(ss, {0, 12345}) == 0);
        CHECK(sta2.SocketBind(s2, {0, 12345}) == 0);
        const i32 dup = host.SocketCreate(2, 17);
        CHECK(host.SocketBind(dup, {0, 12345}) == -bsd_errno::kAddrInUse);
        host.SocketClose(dup);
        u8 rx[64]{};
        SockAddr from{};
        CHECK(host.SocketRecvFrom(hs, rx, &from, false) == -bsd_errno::kAgain);
        const i32 wait_ids[1] = {hs};
        auto waiter = host.SocketWaiter(wait_ids);
        CHECK(!waiter->IsSignaled());
        const u8 ping[4] = {'p', 'i', 'n', 'g'};
        const SockAddr bcast{0xFFFFFFFFu, 12345};
        CHECK(sta.SocketSendTo(ss, &bcast, ping) == 4);
        Pump(all);
        CHECK(waiter->IsSignaled());
        CHECK(host.SocketPendingBytes(hs) == 4);
        CHECK(host.SocketRecvFrom(hs, rx, &from, false) == 4);
        CHECK(std::memcmp(rx, "ping", 4) == 0 && from.ip == kStaIp && from.port == 12345);
        CHECK(sta2.SocketRecvFrom(s2, rx, &from, false) == 4);  // broadcast reaches every member
        CHECK(sta.SocketRecvFrom(ss, rx, &from, false) == -bsd_errno::kAgain);  // no loopback
        const u8 pong[4] = {'p', 'o', 'n', 'g'};
        const SockAddr to_sta{kStaIp, 12345};
        CHECK(host.SocketSendTo(hs, &to_sta, pong) == 4);
        Pump(all);
        CHECK(sta.SocketRecvFrom(ss, rx, &from, true) == 4);  // peek keeps it queued
        CHECK(sta.SocketRecvFrom(ss, rx, &from, false) == 4);
        CHECK(std::memcmp(rx, "pong", 4) == 0 && from.ip == kHostIp);
        CHECK(sta2.SocketRecvFrom(s2, rx, &from, false) == -bsd_errno::kAgain);  // unicast stays private
        const SockAddr outside{0x08080808u, 53};
        CHECK(sta.SocketSendTo(ss, &outside, ping) == -bsd_errno::kNetUnreach);

        // ---- TCP over the virtual subnet ----
        {
            constexpr u32 kNonBlock = 0x20000000u;
            const i32 listener = host.SocketCreate(1 | kNonBlock, 6);
            CHECK(host.SocketNonBlocking(listener));
            CHECK(host.SocketBind(listener, {0, 0}) == 0);
            CHECK(host.SocketListen(listener, 4) == 0);
            SockAddr at{};
            CHECK(host.SocketGetName(listener, at) == 0 && at.port != 0);
            CHECK(host.SocketAccept(listener, nullptr) == -bsd_errno::kAgain);

            const i32 client = sta.SocketCreate(1, 6);
            CHECK(sta.SocketConnect(client, {kHostIp, at.port}) == -bsd_errno::kInProgress);
            CHECK(!sta.SocketWritable(client));
            const i32 client_ids[1] = {client};
            auto connected = sta.SocketWaiter({}, client_ids);
            CHECK(!connected->IsSignaled());
            Pump(all);
            CHECK(connected->IsSignaled() && sta.SocketConnectStatus(client) == 0);
            CHECK(host.SocketReadable(listener));
            SockAddr peer{};
            const i32 server = host.SocketAccept(listener, &peer);
            CHECK(server > 0 && peer.ip == kStaIp);

            // Bytes arrive in order, and reads need not match writes.
            CHECK(sta.SocketSendTo(client, nullptr, ping) == 4 && sta.SocketSendTo(client, nullptr, pong) == 4);
            Pump(all);
            CHECK(host.SocketPendingBytes(server) == 8);
            CHECK(host.SocketRecvFrom(server, std::span(rx, 6), nullptr, true) == 6);
            CHECK(host.SocketRecvFrom(server, std::span(rx, 6), nullptr, false) == 6);
            CHECK(std::memcmp(rx, "pingpo", 6) == 0);
            CHECK(host.SocketRecvFrom(server, rx, nullptr, false) == 2 && std::memcmp(rx, "ng", 2) == 0);
            CHECK(host.SocketRecvFrom(server, rx, nullptr, false) == -bsd_errno::kAgain);

            // A reader that falls behind stops the writer until it catches up.
            std::vector<u8> bulk(300 * 1024);
            for (std::size_t i = 0; i < bulk.size(); ++i) bulk[i] = static_cast<u8>(i * 7);
            CHECK(host.SocketSendTo(server, nullptr, bulk) == static_cast<i32>(bulk.size()));
            CHECK(host.SocketSendTo(server, nullptr, ping) == -bsd_errno::kAgain && !host.SocketWritable(server));
            Pump(all);
            std::vector<u8> got(bulk.size() + 16);
            CHECK(sta.SocketRecvFrom(client, got, nullptr, false) == static_cast<i32>(bulk.size()));
            got.resize(bulk.size());
            CHECK(got == bulk);
            Pump(all);
            CHECK(host.SocketWritable(server));

            // Closing delivers what was sent, then end of stream.
            CHECK(host.SocketSendTo(server, nullptr, ping) == 4);
            host.SocketClose(server);
            Pump(all);
            CHECK(sta.SocketRecvFrom(client, rx, nullptr, false) == 4);
            CHECK(sta.SocketRecvFrom(client, rx, nullptr, false) == 0);
            CHECK(sta.SocketSendTo(client, nullptr, ping) == 4);
            Pump(all);
            CHECK(sta.SocketSendTo(client, nullptr, ping) == -bsd_errno::kConnReset);
            sta.SocketClose(client);

            // Nobody listens, then a peer that leaves.
            host.SocketClose(listener);
            const i32 refused = sta.SocketCreate(1, 6);
            CHECK(sta.SocketConnect(refused, {kHostIp, at.port}) == -bsd_errno::kInProgress);
            Pump(all);
            CHECK(sta.SocketWritable(refused) && sta.SocketError(refused, true) == bsd_errno::kConnRefused);
            sta.SocketClose(refused);

            // Two sockets of the same console.
            const i32 own = sta.SocketCreate(1, 6);
            CHECK(sta.SocketBind(own, {0, 4000}) == 0 && sta.SocketListen(own, 1) == 0);
            const i32 self = sta.SocketCreate(1, 6);
            CHECK(sta.SocketConnect(self, {0x7F000001u, 4000}) == -bsd_errno::kInProgress);
            CHECK(sta.SocketConnectStatus(self) == 0);
            const i32 inner = sta.SocketAccept(own, nullptr);
            CHECK(sta.SocketSendTo(self, nullptr, ping) == 4);
            CHECK(sta.SocketRecvFrom(inner, rx, nullptr, false) == 4);
            for (i32 id : {self, inner, own}) sta.SocketClose(id);
        }

        // ---- disconnect, peer loss and destroy ----
        CHECK(sta.LdnDisconnect().IsSuccess());
        CHECK(sta.LdnDisconnectReason() == DisconnectReason::DisconnectedByUser);
        Pump(all);
        CHECK(host.LdnGetNetworkInfoLatestUpdate(hinfo, upd).IsSuccess());
        CHECK(hinfo.ldn.node_count == 1 && upd[1].state_change == node_state_change::kDisconnect);

        CHECK(sta.LdnBeginConnect(found[0], MakeUser("guest"), 1).IsSuccess());
        Pump(all);
        CHECK(sta.LdnState() == State::StationConnected);
        host.OnPeerLost(kStaIp);
        CHECK(host.LdnGetNetworkInfo(hinfo).IsSuccess() && hinfo.ldn.node_count == 1);
        sta.OnPeerLost(kHostIp);
        CHECK(sta.LdnState() == State::StationOpened);
        CHECK(sta.LdnDisconnectReason() == DisconnectReason::SignalLost);

        sta.LdnSendScanRequest();
        Pump(all);
        CHECK(sta.LdnCollectScanResults(found, LcidFilter()) == 1);
        CHECK(sta.LdnBeginConnect(found[0], MakeUser("guest"), 1).IsSuccess());
        Pump(all);
        CHECK(sta.LdnState() == State::StationConnected);
        CHECK(host.LdnDestroyNetwork().IsSuccess());
        Pump(all);
        CHECK(sta.LdnState() == State::StationOpened);
        CHECK(sta.LdnDisconnectReason() == DisconnectReason::DestroyedByUser);

        // frame queue is dropped while offline
        sta.Configure(kStaIp, kDefaultNetmask, false);
        sta.LdnSendScanRequest();
        CHECK(sta.OutboundCount() == 0);
    }

    // ---- disabled: ldn:u answers right away and leaves the network and sockets alone ----
    {
        VirtualNetwork net;
        CHECK(!net.Enabled());
        GuestClient guest(net, false);
        CHECK(guest.Simple(400).IsSuccess());
        CHECK(guest.GetState() == 1 && net.LdnState() == State::None);
        CHECK(guest.Simple(300).IsSuccess());
        ParsedIpcResponse r{};
        CHECK(guest.Send(IpcRequestBuilder().SetCommand(102), r));
        i16 found = -1;
        CHECK(r.result.IsSuccess() && r.ReadOut(0, found) && found == 0);
        CHECK(guest.Simple(301).IsSuccess() && guest.Simple(200).IsSuccess() && guest.Simple(202).IsSuccess());
        CHECK(net.LdnState() == State::None);
        CHECK(guest.SendOn(guest.bsd, IpcRequestBuilder().SetCommand(2).Push<u32>(2).Push<u32>(2).Push<u32>(17), r));
        i32 fd = 0;
        CHECK(r.ReadOut(0, fd) && fd == -1);
    }

    // ---- ldn:u over IPC: a host and a station kernel, Scan and Connect park the caller ----
    {
        VirtualNetwork host_net, sta_net;
        host_net.Configure(kHostIp, kDefaultNetmask, true);
        sta_net.Configure(kStaIp, kDefaultNetmask, true);
        const std::vector<VirtualNetwork*> both{&host_net, &sta_net};
        GuestClient host(host_net);
        GuestClient sta(sta_net);

        CHECK(host.GetState() == 0);
        CHECK(host.Simple(400).IsSuccess());
        CHECK(host.GetState() == 1);
        CHECK(host.Simple(200).IsSuccess());
        CHECK(host.GetState() == 2);
        {
            SecurityConfig sec{};
            sec.security_mode = 1;
            ParsedIpcResponse r{};
            CHECK(host.Send(IpcRequestBuilder()
                                .SetCommand(202)
                                .Push(sec)
                                .Push(MakeUser("host"))
                                .Push<u32>(0)
                                .Push(MakeConfig(3)),
                            r));
            CHECK(r.result.IsSuccess());
        }
        CHECK(host.GetState() == 3);
        {
            ParsedIpcResponse r{};
            CHECK(host.Send(IpcRequestBuilder().SetCommand(2), r));
            u32 ip = 0, mask = 0;
            CHECK(r.ReadOut(0, ip) && r.ReadOut(4, mask));
            CHECK(ip == kHostIp && mask == kDefaultNetmask);
            CHECK(host.Send(IpcRequestBuilder().SetCommand(1).AddRecvBuffer(host.scratch, sizeof(NetworkInfo)), r));
            CHECK(r.result.IsSuccess());
            NetworkInfo info{};
            CHECK(host.mem->ReadBytes(host.scratch, &info, sizeof(info)));
            CHECK(info.network_id.intent_id.local_communication_id == kLcid);
            CHECK(info.network_id.intent_id.scene_id == 7);
            CHECK(info.ldn.nodes[0].ipv4_address == kHostIp && info.ldn.nodes[0].local_communication_version == 3);
        }

        CHECK(sta.Simple(400).IsSuccess());
        CHECK(sta.Simple(300).IsSuccess());
        CHECK(sta.GetState() == 4);
        ParsedIpcResponse r{};
        const ScanFilter filter = LcidFilter();
        auto scan = IpcRequestBuilder()
                        .SetCommand(102)
                        .Push<u16>(0)
                        .Push<u16>(0)
                        .Push<u32>(0)
                        .Push(filter)
                        .AddRecvBuffer(sta.scratch, 4 * sizeof(NetworkInfo));
        CHECK(!sta.Send(scan, r));  // parked for the scan window
        Pump(both);
        CHECK(!sta.Resume(r));  // the window is still open
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(sta.Resume(r));
        CHECK(r.result.IsSuccess());
        i16 count = 0;
        CHECK(r.ReadOut(0, count) && count == 1);
        NetworkInfo target{};
        CHECK(sta.mem->ReadBytes(sta.scratch, &target, sizeof(target)));
        CHECK(target.ldn.nodes[0].ipv4_address == kHostIp);

        // Connect: X buffer carries the NetworkInfo; reply arrives after the host's SyncNetwork
        CHECK(sta.mem->WriteBytes(sta.scratch + 0x4000, &target, sizeof(target)));
        SecurityConfig sec{};
        sec.security_mode = 1;
        auto connect = IpcRequestBuilder()
                           .SetCommand(302)
                           .Push(sec)
                           .Push(MakeUser("guest"))
                           .Push<u32>(3)
                           .Push<u32>(0)
                           .AddSendStatic(sta.scratch + 0x4000, static_cast<u16>(sizeof(NetworkInfo)));
        CHECK(!sta.Send(connect, r));
        CHECK(!sta.Resume(r));
        Pump(both);
        CHECK(sta.Resume(r));
        CHECK(r.result.IsSuccess());
        CHECK(sta.GetState() == 5);
        {
            ParsedIpcResponse g{};
            CHECK(host.Send(IpcRequestBuilder()
                                .SetCommand(101)
                                .AddRecvBuffer(host.scratch, sizeof(NetworkInfo))
                                .AddRecvBuffer(host.scratch + 0x1000, 8 * sizeof(NodeLatestUpdate)),
                            g));
            CHECK(g.result.IsSuccess());
            NetworkInfo info{};
            NodeLatestUpdate upd[8]{};
            CHECK(host.mem->ReadBytes(host.scratch, &info, sizeof(info)));
            CHECK(host.mem->ReadBytes(host.scratch + 0x1000, upd, sizeof(upd)));
            CHECK(info.ldn.node_count == 2 && info.ldn.nodes[1].ipv4_address == kStaIp);
            CHECK(upd[1].state_change == node_state_change::kConnect);
        }

        // a connect nobody answers times out through the parked deadline
        CHECK(sta.Simple(304).IsSuccess());
        CHECK(host.Simple(204).IsSuccess());
        Pump(both);
        host_net.Configure(kHostIp, kDefaultNetmask, false);  // host leaves the room
        CHECK(!sta.Send(connect, r));
        Pump(both);
        CHECK(!sta.Resume(r));
        sta_net.OnPeerLost(kHostIp);
        CHECK(sta.Resume(r));
        CHECK(r.result == ldn_result::kConnectNotFound);
        CHECK(sta.GetState() == 4);
    }
    // ---- bsd:u virtual UDP sockets, blocking recv and poll through the deferral ----
    {
        VirtualNetwork net_a, net_b;
        GuestClient a(net_a);
        GuestClient b(net_b);
        const std::vector<VirtualNetwork*> both{&net_a, &net_b};
        auto pair = [](const ParsedIpcResponse& r) {
            i32 ret = 0, err = 0;
            CHECK(r.ReadOut(0, ret) && r.ReadOut(4, err));
            return std::pair<i32, i32>{ret, err};
        };
        auto sockaddr = [](u32 ip, u16 port) {
            std::array<u8, 16> s{};
            s[0] = 16;
            s[1] = 2;
            s[2] = static_cast<u8>(port >> 8);
            s[3] = static_cast<u8>(port);
            s[4] = static_cast<u8>(ip >> 24);
            s[5] = static_cast<u8>(ip >> 16);
            s[6] = static_cast<u8>(ip >> 8);
            s[7] = static_cast<u8>(ip);
            return s;
        };
        ParsedIpcResponse r{};
        // offline and no ldn network: sockets stay unreachable
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(2).Push<u32>(2).Push<u32>(2).Push<u32>(17), r));
        CHECK(pair(r).first == -1 && pair(r).second == 51);

        net_a.Configure(kHostIp, kDefaultNetmask, true);
        net_b.Configure(kStaIp, kDefaultNetmask, true);
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(2).Push<u32>(2).Push<u32>(2).Push<u32>(17), r));
        const i32 fa = pair(r).first;
        CHECK(fa >= 3 && pair(r).second == 0);
        CHECK(b.SendOn(b.bsd, IpcRequestBuilder().SetCommand(2).Push<u32>(2).Push<u32>(2).Push<u32>(17), r));
        const i32 fb = pair(r).first;
        CHECK(fb >= 3);

        auto bind_any = sockaddr(0, 7000);
        CHECK(a.mem->WriteBytes(a.scratch, bind_any.data(), 16));
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(13).Push<i32>(fa).AddSendBuffer(a.scratch, 16), r));
        CHECK(pair(r).first == 0);
        CHECK(b.mem->WriteBytes(b.scratch, bind_any.data(), 16));
        CHECK(b.SendOn(b.bsd, IpcRequestBuilder().SetCommand(13).Push<i32>(fb).AddSendBuffer(b.scratch, 16), r));
        CHECK(pair(r).first == 0);

        // GetSockName reports the virtual address
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(16).Push<i32>(fa).AddRecvBuffer(a.scratch + 0x100, 16), r));
        u8 name[16]{};
        CHECK(a.mem->ReadBytes(a.scratch + 0x100, name, 16));
        CHECK(name[1] == 2 && name[2] == 0x1B && name[3] == 0x58 && name[4] == 10 && name[5] == 114 && name[7] == 1);

        // blocking RecvFrom on b parks until a's datagram arrives
        auto recv_from = IpcRequestBuilder()
                             .SetCommand(9)
                             .Push<i32>(fb)
                             .Push<u32>(0)
                             .AddRecvBuffer(b.scratch + 0x200, 0x100)
                             .AddRecvBuffer(b.scratch + 0x400, 16);
        CHECK(!b.SendOn(b.bsd, recv_from, r));
        CHECK(!b.Resume(r));
        const char msg[] = "lap 1";
        auto to_b = sockaddr(kStaIp, 7000);
        CHECK(a.mem->WriteBytes(a.scratch + 0x20, msg, sizeof(msg)));
        CHECK(a.mem->WriteBytes(a.scratch + 0x40, to_b.data(), 16));
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder()
                                  .SetCommand(11)
                                  .Push<i32>(fa)
                                  .Push<u32>(0)
                                  .AddSendBuffer(a.scratch + 0x20, sizeof(msg))
                                  .AddSendBuffer(a.scratch + 0x40, 16),
                              r));
        CHECK(pair(r).first == static_cast<i32>(sizeof(msg)));
        Pump(both);
        CHECK(b.Resume(r));
        CHECK(pair(r).first == static_cast<i32>(sizeof(msg)) && pair(r).second == 0);
        char got[sizeof(msg)]{};
        CHECK(b.mem->ReadBytes(b.scratch + 0x200, got, sizeof(got)));
        CHECK(std::memcmp(got, msg, sizeof(msg)) == 0);
        u8 from[16]{};
        CHECK(b.mem->ReadBytes(b.scratch + 0x400, from, 16));
        CHECK(from[4] == 10 && from[5] == 114 && from[7] == 1 && from[2] == 0x1B && from[3] == 0x58);

        // non-blocking recv reports EAGAIN (Linux errno numbering)
        CHECK(b.SendOn(b.bsd, IpcRequestBuilder().SetCommand(20).Push<i32>(fb).Push<i32>(4).Push<i32>(0x800), r));
        CHECK(pair(r).first == 0);
        CHECK(b.SendOn(b.bsd, IpcRequestBuilder().SetCommand(20).Push<i32>(fb).Push<i32>(3).Push<i32>(0), r));
        CHECK(pair(r).first == 0x800);
        CHECK(b.SendOn(b.bsd, recv_from, r));
        CHECK(pair(r).first == -1 && pair(r).second == bsd_errno::kAgain);

        // Poll with a timeout parks, then wakes when data lands; an empty poll times out
        const i32 pfd[2] = {fb, 0x0001};
        CHECK(b.mem->WriteBytes(b.scratch + 0x600, pfd, 8));
        auto poll = IpcRequestBuilder()
                        .SetCommand(6)
                        .Push<u32>(1)
                        .Push<i32>(1000)
                        .AddSendBuffer(b.scratch + 0x600, 8)
                        .AddRecvBuffer(b.scratch + 0x700, 8);
        CHECK(!b.SendOn(b.bsd, poll, r));
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder()
                                  .SetCommand(11)
                                  .Push<i32>(fa)
                                  .Push<u32>(0)
                                  .AddSendBuffer(a.scratch + 0x20, sizeof(msg))
                                  .AddSendBuffer(a.scratch + 0x40, 16),
                              r));
        Pump(both);
        CHECK(b.Resume(r));
        CHECK(pair(r).first == 1);
        i32 pout[2]{};
        CHECK(b.mem->ReadBytes(b.scratch + 0x700, pout, 8));
        CHECK(((pout[1] >> 16) & 0x1) == 1);
        CHECK(b.SendOn(b.bsd, recv_from, r));  // drain
        CHECK(pair(r).first == static_cast<i32>(sizeof(msg)));
        auto short_poll = IpcRequestBuilder()
                              .SetCommand(6)
                              .Push<u32>(1)
                              .Push<i32>(20)
                              .AddSendBuffer(b.scratch + 0x600, 8)
                              .AddRecvBuffer(b.scratch + 0x700, 8);
        CHECK(!b.SendOn(b.bsd, short_poll, r));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        CHECK(b.Resume(r));
        CHECK(pair(r).first == 0);

        // sends outside the LDN subnet stay unreachable
        auto outside = sockaddr(0x08080808u, 53);
        CHECK(a.mem->WriteBytes(a.scratch + 0x40, outside.data(), 16));
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder()
                                  .SetCommand(11)
                                  .Push<i32>(fa)
                                  .Push<u32>(0)
                                  .AddSendBuffer(a.scratch + 0x20, sizeof(msg))
                                  .AddSendBuffer(a.scratch + 0x40, 16),
                              r));
        CHECK(pair(r).first == -1 && pair(r).second == bsd_errno::kNetUnreach);

        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(26).Push<i32>(fa), r));
        CHECK(pair(r).first == 0);
        CHECK(a.SendOn(a.bsd, IpcRequestBuilder().SetCommand(16).Push<i32>(fa).AddRecvBuffer(a.scratch + 0x100, 16), r));
        CHECK(pair(r).first == -1 && pair(r).second == bsd_errno::kBadf);
    }
    std::printf("  PASS\n");
}

// ============================================================================
// Friend list: players of the current room, over friend:u IPC
// ============================================================================
void TestFriendList() {
    using namespace ldnt;
    std::printf("[Test 19] Friend list, presence and update notifications...\n");
    VirtualNetwork net;
    GuestClient guest(net);
    Handle sm = ConnectSm(*guest.kernel, guest.ctx);
    Handle factory = GetService(*guest.kernel, guest.ctx, sm, "friend:u");
    const std::array<u8, 16> uid{1, 2, 3};
    auto open = [&](const IpcRequestBuilder& b) {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(factory, b, r));
        CHECK(r.result.IsSuccess() && r.move_handles.size() == 1);
        return r.move_handles[0];
    };
    const Handle friends = open(IpcRequestBuilder().SetCommand(0));
    const Handle notifications = open(IpcRequestBuilder().SetCommand(1).Push(uid));
    auto pop = [&] {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(notifications, IpcRequestBuilder().SetCommand(2), r));
        u32 type = 0xFFFF;
        CHECK(r.ReadOut(0, type));
        return type;
    };
    struct Filter {
        u32 presence = 0;
        u32 flags = 0;
        u64 group = 0;
    };
    auto list = [&](u32 command, i32 offset, Filter filter, u64 size) {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(friends,
                           IpcRequestBuilder().SetCommand(command).Push<i32>(offset).Push<u32>(0).Push(uid)
                               .Push(filter).AddRecvBuffer(guest.scratch, size),
                           r));
        CHECK(r.result.IsSuccess());
        i32 count = -1;
        CHECK(r.ReadOut(0, count));
        return count;
    };

    CHECK(pop() == 0);
    CHECK(list(20108, 0, {}, 0x220 * 4) == 0);
    DefaultFriendList().Set({{.id = 7, .application_id = kLcid, .name = "Ann", .playing = true},
                             {.id = 8, .application_id = 0, .name = "Bo", .playing = false}});
    CHECK(pop() == 1);
    CHECK(pop() == 0);

    CHECK(list(20108, 0, {}, 0x220 * 4) == 2);
    std::array<u8, 0x220> record{};
    CHECK(guest.mem->ReadBytes(guest.scratch, record.data(), record.size()));
    u64 id = 0, title = 0;
    std::memcpy(&id, record.data() + 0x10, 8);
    std::memcpy(&title, record.data() + 0xE0, 8);
    CHECK(std::memcmp(record.data(), uid.data(), 16) == 0 && id == 7 && title == kLcid);
    CHECK(std::strcmp(reinterpret_cast<const char*>(record.data() + 0x18), "Ann") == 0);
    CHECK(record[0x100] == 2 && record[0x21F] == 1);
    CHECK(list(20108, 1, {}, 0x220 * 4) == 1);
    CHECK(list(20108, 5, {}, 0x220 * 4) == 0);
    CHECK(list(20108, 0, {}, 0x220) == 1);
    CHECK(list(20108, 0, {.presence = 2}, 0x220 * 4) == 1);
    CHECK(list(10101, 0, {}, 0x200 * 4) == 2);

    // Records by id, in the layouts of both system versions. The overlay applet names a friend with them.
    CHECK(guest.mem->Write<u64>(guest.scratch, 8));
    for (const auto [command, size] : {std::pair<u32, u64>{10102, 0x200}, {20109, 0x220}}) {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(friends,
                           IpcRequestBuilder().SetCommand(command).Push(uid).AddSendStatic(guest.scratch, 8, 0)
                               .AddRecvBuffer(guest.scratch + 0x1000, size),
                           r));
        CHECK(r.result.IsSuccess());
        CHECK(guest.mem->ReadBytes(guest.scratch + 0x1000, record.data(), 0x40));
        CHECK(std::strcmp(reinterpret_cast<const char*>(record.data() + 0x18), "Bo") == 0);
    }
    {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(friends,
                           IpcRequestBuilder().SetCommand(10110).Push(uid).Push<u64>(8).AddRecvBuffer(guest.scratch, 0x4000),
                           r));
        i32 size = 0;
        CHECK(r.result.IsSuccess() && r.ReadOut(0, size) && size > 0);
        CHECK(guest.mem->ReadOr<u16>(guest.scratch) == 0xD8FF);
    }

    // A friend's own picture replaces the default one, and their game is described by what they sent.
    auto game = std::make_shared<InstalledTitleEntry>();
    game->title_id = 0x0100ABCDEF120000ULL;
    game->name = "Quest";
    DefaultFriendList().Set({{.id = 9, .application_id = game->title_id, .name = "Cy", .playing = true,
                              .image_jpeg = {0xFF, 0xD8, 1, 2}, .title = game}});
    CHECK(DefaultFriendList().FindTitle(game->title_id) == game);
    CHECK(DefaultFriendList().FindTitle(1) == nullptr);
    {
        ParsedIpcResponse r{};
        CHECK(guest.SendOn(friends,
                           IpcRequestBuilder().SetCommand(10110).Push(uid).Push<u64>(9).AddRecvBuffer(guest.scratch, 0x4000),
                           r));
        i32 size = 0;
        CHECK(r.result.IsSuccess() && r.ReadOut(0, size) && size == 4);
        CHECK(guest.mem->ReadOr<u32>(guest.scratch) == 0x0201D8FFu);
    }
    DefaultFriendList().Set({});
}

static void TestMotionAndVibration() {
    std::printf("[TEST] Motion samples and vibration...\n");
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000010000ULL);
    HorizonServices services(kernel, ServiceProfile::Application);
    auto shmem = services.HidSharedMemory();
    const auto read = [&]<typename V>(u64 off, V) {
        V value{};
        std::memcpy(&value, mem.RamData() + shmem->PhysicalPages()[off >> 12] + (off & 0xFFF), sizeof(value));
        return value;
    };
    constexpr u64 kHandheld = 0x9A00 + 8 * 0x5000 + 0x1758 + 0x708;
    const auto newest = [&] { return kHandheld + 0x20 + read(kHandheld + 0x10, u64{}) * 0x68; };

    HostMotionState motion{};
    motion.acceleration = {0.5f, 0.0f, -0.75f};
    motion.angular_velocity = {0.25f, 0.0f, -1.0f};
    motion.delta_seconds = 0.005f;
    for (u32 i = 0; i < 20; ++i) services.PublishMotion(motion);
    u64 entry = newest();
    const u64 sample = read(entry + 0x10, u64{});
    CHECK(read(entry, u64{}) == sample * 2);
    CHECK(read(entry + 0x08, u64{}) / 1000 == 4999 || read(entry + 0x08, u64{}) / 1000 == 5000);
    CHECK(read(entry + 0x18, f32{}) == 0.5f && read(entry + 0x20, f32{}) == -0.75f);
    CHECK(read(entry + 0x24, f32{}) == 0.25f && read(entry + 0x2C, f32{}) == -1.0f);
    CHECK(read(entry + 0x3C, f32{}) == 1.0f);
    CHECK(read(entry + 0x60, u32{}) == 1u);
    CHECK(!services.IsMotionAtRest());

    // Without new samples the sensor settles and keeps reporting.
    for (u32 i = 0; i < 31; ++i) services.PublishPadStates({});
    entry = newest();
    CHECK(read(entry + 0x10, u64{}) == sample + 1);
    CHECK(read(entry + 0x24, f32{}) == 0.0f);
    CHECK(services.IsMotionAtRest());

    constexpr u32 kLeft = 0x00002001u;  // handheld
    constexpr u32 kRight = 0x00010003u;
    services.SetVibration(kLeft, {0.8f, 100.0f, 0.0f, 320.0f});
    services.SetVibration(kLeft, {0.0f, 160.0f, 0.0f, 320.0f});
    services.SetVibration(kRight, {0.0f, 160.0f, 0.5f, 400.0f});
    services.SetVibration(0x00000303u, {1.0f, 160.0f, 1.0f, 320.0f});  // Another player
    auto taken = services.TakeVibration();
    CHECK(taken[0].amplitude_low == 0.8f && taken[0].frequency_low == 100.0f);
    CHECK(taken[1].amplitude_high == 0.5f);
    taken = services.TakeVibration();
    CHECK(taken[0].Strength() == 0.0f && taken[1].amplitude_high == 0.5f);
    CHECK(services.Vibration(kRight).frequency_high == 400.0f);
}

static void TestGuestMemoryGrows() {
    std::printf("[TEST] Guest memory grows on demand...\n");
#if defined(__GLIBC__)
    // Added blocks must lie above the first one, which glibc only does for memory from the heap
    mallopt(M_MMAP_MAX, 0);
    constexpr u64 kSize = 8ULL << 20;
    auto map = [](GuestMemory& mem, u64 index) {
        return mem.MapPages(abi::kHeapRegionBase + index * kSize, kSize, MemoryState::Normal,
                            MemoryPermission::ReadWrite);
    };

    GuestMemory fixed(16ULL << 20);
    CHECK(map(fixed, 0).IsSuccess());
    CHECK(!map(fixed, 1).IsSuccess());

    GuestMemory mem(16ULL << 20);
    mem.SetMaxRam(40ULL << 20);
    for (u64 i = 0; i < 4; ++i) CHECK(map(mem, i).IsSuccess());
    CHECK(!map(mem, 4).IsSuccess());
    CHECK(mem.TotalPhysicalBytes() == 40ULL << 20);
    for (u64 i = 0; i < 4; ++i) {
        const VAddr last = abi::kHeapRegionBase + (i + 1) * kSize - 8;
        u64 value = 1;
        CHECK(mem.ReadBytes(last, &value, sizeof(value)) && value == 0);
        value = i + 1;
        CHECK(mem.WriteBytes(last, &value, sizeof(value)));
    }
    for (u64 i = 0; i < 4; ++i) {
        u64 value = 0;
        CHECK(mem.ReadBytes(abi::kHeapRegionBase + (i + 1) * kSize - 8, &value, sizeof(value)) && value == i + 1);
    }
    mallopt(M_MMAP_MAX, 65536);
#endif
}

static void TestZeroWritesStayUnbacked() {
    std::printf("[TEST] Writing zeros to untouched memory takes no space...\n");
    constexpr u64 kSize = 8ULL << 20;
    GuestMemory mem(32ULL << 20);
    VAddr heap = 0;
    CHECK(mem.SetHeapSize(kSize, heap).IsSuccess());
    const u64 before = mem.UsedPhysicalBytes();
    const std::vector<u8> zeros(kSize, 0);
    CHECK(mem.WriteBytes(heap, zeros.data(), kSize));
    CHECK(mem.UsedPhysicalBytes() == before);

    // Data still lands, and zeros written over it still clear it
    const VAddr va = heap + 0x3008;
    u64 value = 0x1122334455667788ULL;
    CHECK(mem.WriteBytes(va, &value, sizeof(value)));
    CHECK(mem.UsedPhysicalBytes() > before);
    CHECK(mem.ReadBytes(va, &value, sizeof(value)) && value == 0x1122334455667788ULL);
    value = 0;
    CHECK(mem.WriteBytes(va, &value, sizeof(value)));
    value = 1;
    CHECK(mem.ReadBytes(va, &value, sizeof(value)) && value == 0);

    // Read-only memory still refuses zeros
    const VAddr locked = heap + 0x100000;
    CHECK(mem.SetPermission(locked, 0x1000, MemoryPermission::Read).IsSuccess());
    CHECK(!mem.WriteBytes(locked, zeros.data(), 8));
}

static void TestThreadsShareUntouchedPages() {
    std::printf("[TEST] Threads writing to the same untouched pages...\n");
    constexpr u64 kSize = 256ULL << 20;
    constexpr u64 kPages = kSize / abi::kPageSize;
    GuestMemory mem(320ULL << 20);
    VAddr heap = 0;
    CHECK(mem.SetHeapSize(kSize, heap).IsSuccess());

    constexpr u32 kThreads = 4;
    std::atomic<u64> round{0};
    std::atomic<u32> arrived{0};
    std::atomic<u32> failures{0};
    std::vector<std::thread> threads;
    for (u32 t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (u64 page = 0; page < kPages; ++page) {
                // Meet at every page
                if (arrived.fetch_add(1) + 1 == kThreads) {
                    arrived = 0;
                    round = page + 1;
                }
                for (u32 spins = 0; round.load() <= page; ++spins) {
                    if (spins > 10000) std::this_thread::yield();
                }
                // Arrive at different moments while another thread gives the page its memory
                for (volatile u64 wait = page * (t * 37 + 1) % 512; wait > 0; wait = wait - 1) {}
                const VAddr va = heap + page * abi::kPageSize + t * 8;
                const u32 value = t + 1;
                const bool ok = t % 2 == 0 ? mem.WriteBytes(va, &value, sizeof(value)) : mem.AtomicStoreU32(va, value);
                u32 stored = 0;
                if (!ok || !mem.ReadBytes(va, &stored, sizeof(stored)) || stored != value) ++failures;
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    CHECK(failures == 0);
}

void TestPadStatePublishing() {
    std::printf("[Test 19] Pad state hand-off and HID ring samples under concurrent readers...\n");
    static_assert(offsetof(HostPadState, buttons) == 0x00);
    static_assert(offsetof(HostPadState, lstick_x) == 0x04);
    static_assert(offsetof(HostPadState, rstick_x) == 0x0C);
    static_assert(offsetof(HostPadState, flags) == 0x14);
    static_assert(sizeof(HostPadStates) == 0x100);

    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100000000010000ULL);
    HorizonServices services(kernel, ServiceProfile::Application);
    auto shmem = services.HidSharedMemory();
    CHECK(shmem != nullptr);

    constexpr u64 kEntries = 17;
    constexpr u64 kHandheldRing = 0x9A00 + 8 * 0x5000 + 0x378;
    const auto word = [&](u64 off) {
        u8* page = mem.RamData() + shmem->PhysicalPages()[off >> 12];
        return std::atomic_ref<u64>(*reinterpret_cast<u64*>(page + (off & 0xFFF))).load(std::memory_order_acquire);
    };
    const auto entry_off = [](u64 ring, u64 index) { return ring + 0x20 + index * 0x30; };
    const auto pack = [](i32 lo, i32 hi) {
        return static_cast<u64>(static_cast<u32>(lo)) | (static_cast<u64>(static_cast<u32>(hi)) << 32);
    };

    HostPadStates pads{};
    pads[0].buttons = 0x401;  // A + Plus
    pads[0].lstick_x = 1234;
    pads[0].lstick_y = -4321;
    pads[0].flags = 3;
    pads[1].buttons = 0x2;  // No controller there: the connected flag is missing
    services.PublishPadStates(pads);
    const u64 first = entry_off(kHandheldRing, word(kHandheldRing + 0x10));
    CHECK(word(first) == word(first + 8) * 2);
    CHECK(word(first + 0x10) == 0x401);
    CHECK(word(first + 0x18) == pack(1234, -4321));
    const u64 player2 = 0x9A00 + 0x5000 + 0x28;
    CHECK(word(entry_off(player2, word(player2 + 0x10)) + 0x10) == 0);

    // A deflected stick also reports its direction buttons.
    pads[0] = HostPadState{0, 32767, 0, 0, -32767, 1, {}};
    services.PublishPadStates(pads);
    CHECK(word(entry_off(kHandheldRing, word(kHandheldRing + 0x10)) + 0x10) == ((1ULL << 18) | (1ULL << 23)));

    // Past one lap the ring holds 16 consecutive samples and the newest one is at the tail.
    for (i32 i = 0; i < 40; ++i) services.PublishPadStates(pads);
    CHECK(word(kHandheldRing + 0x08) == kEntries);
    CHECK(word(kHandheldRing + 0x18) == kEntries - 1);
    const u64 tail = word(kHandheldRing + 0x10);
    const u64 newest = word(entry_off(kHandheldRing, tail) + 8);
    CHECK(tail == (newest - 1) % kEntries);
    for (u64 age = 0; age < kEntries - 1; ++age) {
        const u64 entry = entry_off(kHandheldRing, (tail + kEntries - age) % kEntries);
        CHECK(word(entry) == (newest - age) * 2);
        CHECK(word(entry + 8) == newest - age);
    }

    // A disconnected slot offers a single Joy-Con sample, because older ones would not be consecutive.
    services.DisconnectNpad(0);
    CHECK(word(0x9A00 + 0xA18 + 0x18) == 1);

    // A guest thread that follows the sampling number protocol never sees a torn or older sample.
    pads[0] = HostPadState{};
    services.PublishPadStates(pads);
    std::atomic<bool> done{false};
    std::atomic<u64> reads{0};
    std::thread reader([&] {
        u64 last = 0;
        while (!done.load(std::memory_order_relaxed)) {
            const u64 entry = entry_off(kHandheldRing, word(kHandheldRing + 0x10));
            const u64 before = word(entry);
            const u64 sample = word(entry + 0x08);
            const u64 buttons = word(entry + 0x10);
            const u64 left = word(entry + 0x18);
            const u64 right = word(entry + 0x20);
            if ((before & 1) != 0 || word(entry) != before) continue;
            CHECK(before == sample * 2);
            CHECK(sample >= last);
            const i32 value = static_cast<i32>(buttons & 0xFFF);
            CHECK(left == pack(value, -value) && right == pack(-value, value));
            last = sample;
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });
    for (i32 i = 0; i < 200000 || reads.load(std::memory_order_relaxed) < 1000; ++i) {
        const i32 value = i & 0xFFF;
        pads[0] = HostPadState{static_cast<u32>(value), value, -value, -value, value, 1, {}};
        services.PublishPadStates(pads);
    }
    done.store(true, std::memory_order_relaxed);
    reader.join();
    std::printf("  PASS\n");
}

static void TestControllerAssignment() {
    std::printf("[TEST] Controllers join, leave and keep their player slot...\n");
    GuestMemory mem(16 * 1024 * 1024);
    HorizonKernel kernel(mem);
    HorizonServices services(kernel);
    services.SetOperationMode(1);
    CHECK(services.ControllerAssignment() == 0xFFFFFFF0u);

    constexpr u32 kLR = (1u << 6) | (1u << 7);
    HostPadStates pads{};
    pads[1].flags = 1;
    pads[2].flags = 1;
    services.PublishPadStates(pads);
    CHECK(services.ControllerAssignment() == 0xFFFFF210u);
    CHECK(services.IsNpadConnected(1) && services.IsNpadConnected(2));

    // The controller applet clears the slots, then L + R picks the order.
    services.StartLrAssignmentMode();
    for (u32 npad = 0; npad < 3; ++npad) services.DisconnectNpad(npad);
    CHECK(services.ControllerAssignment() == ~0u);
    pads[2].buttons = 1;
    services.PublishPadStates(pads);
    CHECK(services.ControllerAssignment() == ~0u);
    pads[2].buttons = kLR;
    services.PublishPadStates(pads);
    pads[0].buttons = kLR;
    services.PublishPadStates(pads);
    CHECK(services.ControllerAssignment() == 0xFFFFF0F1u);
    services.StopLrAssignmentMode();

    // Another guest takes over the same order.
    HorizonKernel game_kernel(mem);
    HorizonServices game(game_kernel);
    game.SetOperationMode(1);
    game.SetControllerAssignment(services.ControllerAssignment());
    CHECK(game.ControllerAssignment() == 0xFFFFF0F1u);
    CHECK(game.IsNpadConnected(0) && game.IsNpadConnected(1) && !game.IsNpadConnected(2));

    // Unplugging frees the slot. A controller that was left out joins with any new button press.
    pads[2] = HostPadState{};
    pads[0].buttons = 0;
    game.PublishPadStates(pads);
    CHECK(!game.IsNpadConnected(0));
    pads[1].buttons = 1;
    game.PublishPadStates(pads);
    CHECK(game.ControllerAssignment() == 0xFFFFFF01u);

    // L + R takes a handheld controller off the console.
    game.SetOperationMode(0);
    CHECK(game.ControllerAssignment() == 0xFFFFFFF8u);
    game.StartLrAssignmentMode();
    pads = {};
    pads[0].buttons = kLR;
    game.PublishPadStates(pads);
    CHECK(game.IsNpadConnected(0) && !game.IsNpadConnected(8));
    std::printf("  PASS\n");
}

static void TestControllerTypes() {
    std::printf("[TEST] Controllers take a type the game supports...\n");
    GuestMemory mem(16 * 1024 * 1024);
    HorizonKernel kernel(mem);
    HorizonServices services(kernel);
    services.SetOperationMode(1);
    const auto shmem = services.HidSharedMemory();
    const auto word = [&](u64 offset) {
        u64 value = 0;
        CHECK(shmem->ReadHost(0x9A00 + offset, &value, sizeof(value)));
        return value;
    };
    constexpr u64 kFullKey = 0x28, kJoyDual = 0x6C8, kJoyLeft = 0xA18, kJoyRight = 0xD68;
    struct Sample {
        u64 buttons;
        i32 lx, ly, rx, ry;
        u32 attributes;
        u64 count;
    };
    const auto newest = [&](u64 ring) {
        const u64 entry = ring + 0x20 + word(ring + 0x10) * 0x30;
        const u64 left = word(entry + 0x18), right = word(entry + 0x20);
        return Sample{word(entry + 0x10), static_cast<i32>(left), static_cast<i32>(left >> 32),
                      static_cast<i32>(right), static_cast<i32>(right >> 32), static_cast<u32>(word(entry + 0x28)),
                      word(ring + 0x18)};
    };
    const auto style = [&] { return static_cast<u32>(word(0)); };
    const auto flags = [](HostControllerType type) { return 1u | (static_cast<u32>(type) << 4); };
    HostPadStates pads{};
    pads[0] = HostPadState{1, 0, 32767, 0, 0, flags(HostControllerType::Automatic), {}};  // A, stick up
    services.PublishPadStates(pads);
    CHECK(style() == 1u && services.ConnectedNpadStyle(0) == 1u && services.ConnectedNpadStyle(8) == 0u);
    CHECK(newest(kFullKey).buttons == (1u | (1u << 17)));

    // Let's Go takes single Joy-Con only. Sideways, A is the X button and up is the stick's left.
    services.SetSupportedNpadStyles(0x3Au);
    CHECK(style() == 0x10u && services.ConnectedNpadStyle(0) == 0x10u);
    CHECK(newest(kFullKey).attributes == 0u && newest(kFullKey).count == 1u);
    services.PublishPadStates(pads);
    Sample right = newest(kJoyRight);
    CHECK(right.buttons == ((1u << 2) | (1u << 20)) && right.rx == -32767 && right.ry == 0);
    CHECK(right.attributes == 0x13u && right.count == 2u);
    services.SetNpadJoyHoldType(0);
    services.PublishPadStates(pads);
    right = newest(kJoyRight);
    CHECK(right.buttons == (1u | (1u << 21)) && right.rx == 0 && right.ry == 32767);

    // The left one, sideways: A is Down, and the D-pad moves the stick.
    services.SetNpadJoyHoldType(1);
    pads[0] = HostPadState{1u | (1u << 14), 0, 0, 0, 0, flags(HostControllerType::JoyLeft), {}};
    services.PublishPadStates(pads);
    CHECK(style() == 8u);
    const Sample left = newest(kJoyLeft);
    CHECK(left.buttons == ((1u << 15) | (1u << 19)) && left.lx == 0 && left.ly == -32767 && left.attributes == 7u);
    CHECK(newest(kJoyRight).attributes == 0u);

    // A pair gets the whole controller. An unsupported choice falls back.
    services.SetSupportedNpadStyles(0x1Fu);
    pads[0] = HostPadState{0x401, 5, 6, 7, 8, flags(HostControllerType::JoyDual), {}};
    services.PublishPadStates(pads);
    CHECK(style() == 4u && newest(kJoyDual).buttons == 0x401u && newest(kJoyDual).ry == 8);
    CHECK(newest(kJoyDual).attributes == 0x17u);
    services.SetSupportedNpadStyles(0x3u);
    CHECK(style() == 1u);

    // Every player keeps their own type, and a real Joy-Con's buttons stay as they are.
    services.SetSupportedNpadStyles(0x1Fu);
    pads[0] = HostPadState{0, 0, 0, 0, 0, flags(HostControllerType::Pro), {}};
    pads[1] = HostPadState{1u, 0, 0, 0, 32767, flags(HostControllerType::JoyRight) | kHostPadSingleJoyCon, {}};
    services.PublishPadStates(pads);
    services.PublishPadStates(pads);
    CHECK(services.ConnectedNpadStyle(0) == 1u && services.ConnectedNpadStyle(1) == 0x10u);
    const Sample second = newest(0x5000 + kJoyRight);
    CHECK(second.buttons == (1u | (1u << 21)) && second.rx == 0 && second.ry == 32767);
    std::printf("  PASS\n");
}

int main() {
    TestControllerTypes();
    TestControllerAssignment();
    TestGuestMemoryAndAliasing();
    TestGuestMemoryGrows();
    TestZeroWritesStayUnbacked();
    TestThreadsShareUntouchedPages();
    TestMotionAndVibration();
    TestHostHelpers();
    TestKernelAndServices();
    TestCryptoVectors();
    TestKeyStoreDerivation();
    TestRetailNsp();
    TestSystemAppletServices();
    TestVgcAndQlaunchRuntime();
    TestPersonalizedTicketRsaOaep();
    TestSystemSettingsAndRtcTimeZone();
    TestSaveDataPersistenceAndMultiProcessAm();
    TestBleHwopusAndPalmaServices();
    TestMultiSessionAudioOutMixer();
    TestCaptureBuffersObserverThumbnailsAndRomFsIndex();
    TestHidNpadConditionAndRoDynamicLoader();
    TestViSharedSurfacesAndSystemBufferSharing();
    TestAddressArbiterAndProcessMemoryAccounting();
    TestLdnVirtualNetwork();
    TestFriendList();
    TestPadStatePublishing();
    std::printf("\nALL RUNTIME TESTS PASSED!\n");
    return 0;
}
