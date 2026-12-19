// 04_threads_mutex.c - Progressive AArch64 Guest NSO Test #4
// Exercises:
//   - svcCreateThread + svcStartThread + svcExitThread + svcWaitSynchronization
//   - AArch64 LL/SC exclusives (LDAXR / STLXR / CLREX)
//   - Horizon OS userland mutex with svcArbitrateLock / svcArbitrateUnlock
//   - Race-free verification across main thread + worker thread

#include "switch_min.h"

#define ITERATIONS_PER_THREAD 2000u

typedef struct {
    volatile uint32_t lock_word;
    volatile uint32_t atomic_counter;
    volatile uint32_t mutex_a;
    volatile uint32_t mutex_b;
    volatile uint32_t invariant_errors;
    volatile uint32_t worker_started;
} SharedSyncState;

static SharedSyncState g_state;
static uint8_t g_worker_stack[0x4000] __attribute__((aligned(16)));

// =============================================================================
// Inline AArch64 LDAXR / STLXR Primitives
// =============================================================================
static inline uint32_t atomic_fetch_add_u32(volatile uint32_t* ptr, uint32_t delta) {
    uint32_t old_val, new_val, status;
    __asm__ volatile(
        "1:\n"
        "  ldaxr %w0, [%3]\n"
        "  add   %w1, %w0, %w4\n"
        "  stlxr %w2, %w1, [%3]\n"
        "  cbnz  %w2, 1b\n"
        : "=&r"(old_val), "=&r"(new_val), "=&r"(status)
        : "r"(ptr), "r"(delta)
        : "memory");
    return old_val;
}

static inline uint32_t current_mutex_tag(void) {
    uint32_t tag = get_thread_handle();
    return (tag != 0u) ? (tag & ~HANDLE_WAIT_MASK) : 0x00008001u;
}

// Canonical Horizon OS mutex lock: fast-path LDAXR/STLXR, slow-path svcArbitrateLock
static void horizon_mutex_lock(volatile uint32_t* mtx) {
    const uint32_t tag = current_mutex_tag();
    for (;;) {
        uint32_t cur, status;
        __asm__ volatile(
            "ldaxr %w0, [%1]\n"
            : "=&r"(cur)
            : "r"(mtx)
            : "memory");

        if ((cur & ~HANDLE_WAIT_MASK) == tag) {
            __asm__ volatile("clrex" ::: "memory");
            return;
        }

        if (cur == 0u) {
            __asm__ volatile(
                "stlxr %w0, %w1, [%2]\n"
                : "=&r"(status)
                : "r"(tag), "r"(mtx)
                : "memory");
            if (status == 0u) {
                return;
            }
            continue;
        }

        if ((cur & HANDLE_WAIT_MASK) == 0u) {
            uint32_t marked = cur | HANDLE_WAIT_MASK;
            __asm__ volatile(
                "stlxr %w0, %w1, [%2]\n"
                : "=&r"(status)
                : "r"(marked), "r"(mtx)
                : "memory");
            if (status != 0u) {
                continue;
            }
        } else {
            __asm__ volatile("clrex" ::: "memory");
        }

        svcArbitrateLock((Handle)(cur & ~HANDLE_WAIT_MASK), mtx, tag);
    }
}

// Canonical Horizon OS mutex unlock: fast-path LDAXR/STLXR, slow-path svcArbitrateUnlock
static void horizon_mutex_unlock(volatile uint32_t* mtx) {
    const uint32_t tag = current_mutex_tag();
    for (;;) {
        uint32_t cur, status;
        __asm__ volatile(
            "ldaxr %w0, [%1]\n"
            : "=&r"(cur)
            : "r"(mtx)
            : "memory");

        if (cur == tag) {
            __asm__ volatile(
                "stlxr %w0, wzr, [%1]\n"
                : "=&r"(status)
                : "r"(mtx)
                : "memory");
            if (status == 0u) {
                return;
            }
            continue;
        }

        __asm__ volatile("clrex" ::: "memory");
        svcArbitrateUnlock(mtx);
        return;
    }
}

static void run_increments(SharedSyncState* st, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        // 1. Lock-free LDAXR/STLXR atomic increment
        atomic_fetch_add_u32(&st->atomic_counter, 1u);

        // 2. Mutex-protected multi-word critical section with invariant check
        horizon_mutex_lock(&st->lock_word);
        uint32_t a = st->mutex_a;
        uint32_t b = st->mutex_b;
        if (a != b) {
            st->invariant_errors++;
        }
        st->mutex_a = a + 1u;
        if ((i & 31u) == 0u) {
            // Yield inside critical section to actively exercise svcArbitrateLock contention
            svcSleepThread(0);
        }
        st->mutex_b = b + 1u;
        horizon_mutex_unlock(&st->lock_word);

        if ((i & 63u) == 0u) {
            svcSleepThread(0);
        }
    }
}

static void worker_thread_main(void* arg) {
    SharedSyncState* st = (SharedSyncState*)arg;
    atomic_fetch_add_u32(&st->worker_started, 1u);
    run_increments(st, ITERATIONS_PER_THREAD);
    svcExitThread();
}

uint64_t main(uint64_t arg0, uint64_t arg1) {
    (void)arg0;
    (void)arg1;

    Handle worker_h = INVALID_HANDLE;
    void* stack_top = (void*)(g_worker_stack + sizeof(g_worker_stack));

    Result rc = svcCreateThread(&worker_h, worker_thread_main, &g_state, stack_top, 44, 1);
    if (R_FAILED(rc) || worker_h == INVALID_HANDLE) {
        debug_puts("04_threads_mutex: FAIL svcCreateThread\n");
        return 1ULL;
    }

    rc = svcStartThread(worker_h);
    if (R_FAILED(rc)) {
        svcCloseHandle(worker_h);
        debug_puts("04_threads_mutex: FAIL svcStartThread\n");
        return 2ULL;
    }

    // Run identical increment loop concurrently on main thread
    run_increments(&g_state, ITERATIONS_PER_THREAD);

    // Wait for worker thread to terminate (thread handle becomes signaled on svcExitThread)
    int32_t wait_idx = -1;
    for (;;) {
        rc = svcWaitSynchronization(&wait_idx, &worker_h, 1, -1LL);
        if (R_SUCCEEDED(rc)) {
            break;
        }
        svcSleepThread(1000LL);
    }

    svcCloseHandle(worker_h);

    const uint32_t expected = ITERATIONS_PER_THREAD * 2u;
    if (g_state.worker_started != 1u ||
        g_state.atomic_counter != expected ||
        g_state.mutex_a != expected ||
        g_state.mutex_b != expected ||
        g_state.invariant_errors != 0u) {
        char msg[64] = "04_threads_mutex: FAIL got=0x0000000000000000\n";
        char hex[17];
        fmt_hex64(hex, ((uint64_t)g_state.atomic_counter << 32) | (uint64_t)g_state.mutex_a);
        for (int i = 0; i < 16; ++i) {
            msg[29 + i] = hex[i];
        }
        debug_puts(msg);
        return 3ULL;
    }

    debug_puts("04_threads_mutex: PASS total=4000\n");
    return 0;
}
