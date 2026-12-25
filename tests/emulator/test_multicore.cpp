#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common/abi.hpp"
#include "emulator/emulator.hpp"
#include "recompiler/recompiler.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/memory.hpp"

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

bool ContainsSequence(const std::vector<u8>& haystack, std::initializer_list<u8> needle) {
    if (needle.size() == 0 || haystack.size() < needle.size()) return false;
    const std::vector<u8> pat(needle);
    for (std::size_t i = 0; i + pat.size() <= haystack.size(); ++i) {
        if (std::memcmp(haystack.data() + i, pat.data(), pat.size()) == 0) {
            return true;
        }
    }
    return false;
}

void TestMultiCoreConcurrencyStress() {
    std::printf("[TEST] Multi-Core Concurrency Stress (Excl CAS, Horizon Mutex, Dispatch, NVN Double-Buffer)...\n");

    wasmnx::emulator::WasmNxEmulator emu(32ULL * 1024 * 1024);
    auto& mem = emu.Memory();
    auto& kernel = emu.Kernel();

    constexpr VAddr kSharedVa = abi::kHeapRegionBase;
    VAddr heap_base = 0;
    CHECK(mem.SetHeapSize(0x200000ULL, heap_base).IsSuccess());
    CHECK(heap_base == kSharedVa);

    // 1. 4-thread lock-free ExclRead/ExclWrite atomic counter stress (32-bit, 64-bit, 128-bit)
    constexpr VAddr kCnt32Va  = kSharedVa + 0x100;
    constexpr VAddr kCnt64Va  = kSharedVa + 0x140;
    constexpr VAddr kCnt128Va = kSharedVa + 0x180;
    CHECK(mem.AtomicStoreU32(kCnt32Va, 0u));
    u64 z64 = 0;
    CHECK(mem.Write(kCnt64Va, z64));
    U128 z128{0, 0};
    CHECK(mem.Write(kCnt128Va, z128));

    constexpr int kNumWorkers = 4;
    constexpr int kItersPerWorker = 4000;

    std::array<Handle, kNumWorkers> th_handles{};
    std::array<abi::CpuContext*, kNumWorkers> th_ctxs{};
    for (int i = 0; i < kNumWorkers; ++i) {
        std::shared_ptr<KThread> th;
        CHECK(kernel.CreateThread(0x08001000ULL, static_cast<u64>(i),
                                  abi::kStackRegionBase + 0x10000ULL * static_cast<u64>(i + 1),
                                  44, i % 3, th_handles[static_cast<std::size_t>(i)], &th).IsSuccess());
        th->SetState(ThreadState::Running);
        th_ctxs[static_cast<std::size_t>(i)] = mem.GetCpuContext(th->Slot());
        CHECK(th_ctxs[static_cast<std::size_t>(i)] != nullptr);
    }

    {
        // A thread pinned by affinity mask alone runs on, and reports, a core from its mask
        std::shared_ptr<KThread> pinned;
        Handle pinned_handle = kInvalidHandle;
        CHECK(kernel.CreateThread(0x08001000ULL, 0, abi::kStackRegionBase + 0x80000ULL, 44, 0,
                                  pinned_handle, &pinned).IsSuccess());
        pinned->SetState(ThreadState::Running);
        abi::CpuContext* ctx = mem.GetCpuContext(pinned->Slot());
        for (const auto& [mask, core] : std::vector<std::pair<u64, u64>>{{4, 2}, {2, 1}, {6, 1}}) {
            ctx->x[0] = pinned_handle;
            ctx->x[1] = static_cast<u32>(-1);
            ctx->x[2] = mask;
            emu.HandleSvc(ctx, 0x0F);
            CHECK(ctx->x[0] == 0);
            emu.HandleSvc(ctx, 0x10);
            CHECK(ctx->x[0] == core);
        }
        pinned->SetState(ThreadState::Terminated);
    }

    {
        std::vector<std::thread> threads;
        for (int t = 0; t < kNumWorkers; ++t) {
            threads.emplace_back([&, t]() {
                HorizonKernel::SetCurrentWorkerCoreId(static_cast<u32>(t % 3));
                abi::CpuContext* ctx = th_ctxs[static_cast<std::size_t>(t)];
                // SvcGetCurrentProcessorNumber reports the guest core of the calling thread
                emu.HandleSvc(ctx, 0x10);
                CHECK(ctx->x[0] == static_cast<u64>(t % 3));

                for (int i = 0; i < kItersPerWorker; ++i) {
                    for (;;) {
                        const u64 cur = mem.ExclRead(ctx, kCnt32Va, 4);
                        if (mem.ExclWrite(ctx, kCnt32Va, cur + 1, 4) == 0) break;
                    }
                    for (;;) {
                        const u64 cur = mem.ExclRead(ctx, kCnt64Va, 8);
                        if (mem.ExclWrite(ctx, kCnt64Va, cur + 1, 8) == 0) break;
                    }
                    if ((i & 3) == 0) {
                        for (;;) {
                            const U128 cur = mem.ExclRead128(ctx, kCnt128Va);
                            CHECK(cur.lo == cur.hi);
                            if (mem.ExclWrite128(ctx, kCnt128Va, cur.lo + 1, cur.hi + 1) == 0) break;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }

    u32 final32 = 0;
    u64 final64 = 0;
    U128 final128{};
    CHECK(mem.AtomicLoadU32(kCnt32Va, final32));
    CHECK(mem.Read(kCnt64Va, final64));
    CHECK(mem.Read(kCnt128Va, final128));
    CHECK(final32 == static_cast<u32>(kNumWorkers * kItersPerWorker));
    CHECK(final64 == static_cast<u64>(kNumWorkers * kItersPerWorker));
    CHECK(final128.lo == static_cast<u64>(kNumWorkers * (kItersPerWorker / 4)));
    CHECK(final128.hi == final128.lo);

    // 2. 4-thread Horizon userspace CAS + SvcArbitrateLock/Unlock mutex stress
    constexpr VAddr kMutexVa = kSharedVa + 0x200;
    CHECK(mem.AtomicStoreU32(kMutexVa, 0u));
    u64 guarded_sum = 0;
    constexpr int kLockIters = 1000;
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < kNumWorkers; ++t) {
            threads.emplace_back([&, t]() {
                HorizonKernel::SetCurrentWorkerCoreId(static_cast<u32>(t % 3));
                abi::CpuContext* ctx = th_ctxs[static_cast<std::size_t>(t)];
                const Handle my_tag = th_handles[static_cast<std::size_t>(t)];
                for (int i = 0; i < kLockIters; ++i) {
                    for (;;) {
                        u32 expected = 0;
                        if (mem.AtomicCasU32(kMutexVa, expected, my_tag)) {
                            break;
                        }
                        if ((expected & kHandleWaitMask) == 0) {
                            if (!mem.AtomicCasU32(kMutexVa, expected, expected | kHandleWaitMask)) {
                                continue;
                            }
                        }
                        ctx->halt_reason = 0;
                        ctx->x[0] = expected & ~kHandleWaitMask;
                        ctx->x[1] = kMutexVa;
                        ctx->x[2] = my_tag;
                        emu.HandleSvc(ctx, 0x1A);  // svcArbitrateLock
                        if (ctx->halt_reason == static_cast<u32>(abi::HaltReason::Yield)) {
                            while (kernel.Process().ThreadAtSafe(static_cast<u32>(t))->State() != ThreadState::Running) {
                                std::this_thread::yield();
                            }
                            ctx->halt_reason = 0;
                            break;
                        }
                    }

                    guarded_sum += 1;

                    u32 expected = my_tag;
                    if (!mem.AtomicCasU32(kMutexVa, expected, 0u)) {
                        ctx->x[0] = kMutexVa;
                        emu.HandleSvc(ctx, 0x1B);  // svcArbitrateUnlock
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    CHECK(guarded_sum == static_cast<u64>(kNumWorkers * kLockIters));
    u32 mutex_after = 1;
    CHECK(mem.AtomicLoadU32(kMutexVa, mutex_after));
    CHECK(mutex_after == 0u);

    // 3. Concurrent ResolvePc + RegisterDispatchSlot + UnregisterDispatchRange across 4 threads
    for (u32 i = 0; i < 1024; ++i) {
        emu.RegisterDispatchSlot(0x08000000ULL + i * 4ULL, 100u + i);
    }
    {
        std::atomic<bool> done{false};
        std::thread writer([&]() {
            HorizonKernel::SetCurrentWorkerCoreId(3);
            for (int r = 0; r < 64; ++r) {
                emu.RegisterDispatchSlot(0x09000000ULL + static_cast<u64>(r) * 4ULL, 5000u + static_cast<u32>(r));
                emu.UnregisterDispatchRange(0x09000000ULL, 0x09001000ULL);
            }
            done.store(true, std::memory_order_release);
        });
        std::vector<std::thread> readers;
        for (int t = 0; t < 3; ++t) {
            readers.emplace_back([&, t]() {
                HorizonKernel::SetCurrentWorkerCoreId(static_cast<u32>(t));
                while (!done.load(std::memory_order_acquire)) {
                    for (u32 i = 0; i < 256; ++i) {
                        const i32 slot = emu.ResolvePc(0x08000000ULL + i * 4ULL);
                        CHECK(slot == static_cast<i32>(100u + i));
                    }
                    (void)emu.ResolvePc(0x09000004ULL);
                }
            });
        }
        writer.join();
        for (auto& r : readers) r.join();
    }
    for (u32 c = 0; c < 3; ++c) {
        HorizonKernel::SetCurrentWorkerCoreId(c);
        CHECK(emu.ResolvePc(0x09000004ULL) == 0);
    }

    // 4. Double-buffered GPU staging bank alternation
    {
        u32 bank0 = 99;
        auto s0 = *emu.DrainGpuCommandsBank(bank0);
        CHECK(bank0 == 0u);
        u32 bank1 = 99;
        auto s1 = *emu.DrainGpuCommandsBank(bank1);
        CHECK(bank1 == 1u);
        emu.CompleteGpuDrain(bank0);
        emu.CompleteGpuDrain(bank1);
        u32 bank2 = 99;
        auto s2 = *emu.DrainGpuCommandsBank(bank2);
        CHECK(bank2 == 0u);
        emu.CompleteGpuDrain(bank2);
        (void)s0; (void)s1; (void)s2;
    }

    std::printf("  PASS\n");
}

void TestRecompilerAtomicMemoryEmission() {
    std::printf("[TEST] Recompiler Ordered LDAR/STLR & Atomic HaltReason Emission...\n");

    // Tiny AArch64 function using LDAR (32-bit), STLR (64-bit), and RET:
    //   0x00: 0x88DFFC01  ldar w1, [x0]
    //   0x04: 0xC89FFC02  stlr x2, [x0]
    //   0x08: 0xD65F03C0  ret
    const u32 code[3] = {
        0x88DFFC01u,
        0xC89FFC02u,
        0xD65F03C0u,
    };
    std::vector<u8> raw(sizeof(code));
    std::memcpy(raw.data(), code, sizeof(code));

    wasmnx::recompiler::RecompileOptions opts;
    opts.base_vaddr = 0x08000000ULL;
    opts.memory_mode = abi::MemoryMode::PageTable;
    opts.extra_entry_offsets = {0};

    auto res = wasmnx::recompiler::RecompileRaw(raw, opts);
    CHECK(res.ok);
    CHECK(!res.wasm_binary.empty());
    // Must contain i32.atomic.load (0xFE 0x10) and i64.atomic.store (0xFE 0x18)
    CHECK(ContainsSequence(res.wasm_binary, {0xFE, 0x10}));
    CHECK(ContainsSequence(res.wasm_binary, {0xFE, 0x18}));
    std::printf("  PASS\n");
}

}  // namespace

int main() {
    TestMultiCoreConcurrencyStress();
    TestRecompilerAtomicMemoryEmission();
    std::printf("\nALL MULTICORE TESTS PASSED!\n");
    return 0;
}
