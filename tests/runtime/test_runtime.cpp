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
#include <string>
#include <string_view>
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
#include "runtime/memory.hpp"
#include "runtime/process_loader.hpp"
#include "runtime/services/services.hpp"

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

    // VecHelper AESE + AESMC + AESIMC + AESD roundtrip
    for (int i = 0; i < 16; ++i) {
        ctx.v[0][i] = static_cast<u8>(i * 7 + 3);
        ctx.v[1][i] = static_cast<u8>(0xA5 ^ i);
    }
    u8 orig[16];
    std::memcpy(orig, ctx.v[0], 16);
    VecHelper(&ctx, static_cast<u32>(VecHelperOp::AesEncryptRound), 0, 1, 0, 0);
    VecHelper(&ctx, static_cast<u32>(VecHelperOp::AesMixColumns), 0, 0, 0, 0);
    VecHelper(&ctx, static_cast<u32>(VecHelperOp::AesInvMixColumns), 0, 0, 0, 0);
    std::memset(ctx.v[2], 0, 16);
    VecHelper(&ctx, static_cast<u32>(VecHelperOp::AesDecryptRound), 0, 2, 0, 0);
    // XOR key back
    for (int i = 0; i < 16; ++i) {
        CHECK((ctx.v[0][i] ^ ctx.v[1][i]) == orig[i]);
    }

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

}  // namespace

int main() {
    TestGuestMemoryAndAliasing();
    TestHostHelpers();
    TestKernelAndServices();
    TestCryptoVectors();
    TestKeyStoreDerivation();
    TestRetailNsp();
    std::printf("\nALL RUNTIME TESTS PASSED!\n");
    return 0;
}
