#pragma once

#include <atomic>
#include <mutex>

#include "common/types.hpp"

namespace wasmnx {

/// A mutex for short calls that sometimes covers long work. The long holder checks Contended()
/// between steps and lets the others in with YieldToWaiters().
class YieldingMutex {
public:
    void lock() {
        if (mutex_.try_lock()) return;
        waiters_.fetch_add(1, std::memory_order_acq_rel);
        // Most holders finish within a few microseconds, sooner than a thread can sleep and wake.
        bool locked = false;
        for (u32 i = 0; i < kLockSpins && !locked; ++i) {
            locked = mutex_.try_lock();
        }
        if (!locked) mutex_.lock();
        waiters_.fetch_sub(1, std::memory_order_acq_rel);
    }

    bool try_lock() { return mutex_.try_lock(); }
    void unlock() { mutex_.unlock(); }

    bool Contended() const { return waiters_.load(std::memory_order_relaxed) != 0; }

    /// Must be called by the holder, which holds the mutex again afterwards.
    void YieldToWaiters() {
        mutex_.unlock();
        for (u32 i = 0; i < kYieldSpins && Contended(); ++i) {
        }
        mutex_.lock();
    }

private:
    static constexpr u32 kLockSpins = 2000;
    static constexpr u32 kYieldSpins = 20000;

    std::mutex mutex_;
    std::atomic<u32> waiters_{0};
};

}  // namespace wasmnx
