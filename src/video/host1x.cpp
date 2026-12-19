#include "video/host1x.hpp"

#include <bit>

namespace wasmnx::video {

Host1xDevice::Host1xDevice() {
    // Reserve syncpoint 0 (invalid/unused) and VBlank syncpoints 26, 27
    syncpt_allocated_[0] = true;
    syncpt_allocated_[kVBlank0Syncpt] = true;
    syncpt_allocated_[kVBlank1Syncpt] = true;
}

void Host1xDevice::RegisterEngine(Host1xClassId class_id, IHost1xEngine* engine) {
    if (class_id == Host1xClassId::Nvdec) {
        nvdec_engine_ = engine;
    } else if (class_id == Host1xClassId::Vic) {
        vic_engine_ = engine;
    }
}

void Host1xDevice::ParseAndExecuteGathers(std::span<const u32> words) {
    // Reset per-gather transient packet state while preserving engine registers and active class
    pending_count_ = 0;
    pending_mask_ = 0;
    waiting_wide_count_ = false;

    for (u32 word : words) {
        StepWord(word);
    }
}

void Host1xDevice::StepWord(u32 word) {
    if (waiting_wide_count_) {
        pending_count_ = word;
        waiting_wide_count_ = false;
        return;
    }

    if (pending_mask_ != 0) {
        const u32 lsb = static_cast<u32>(std::countr_zero(pending_mask_));
        pending_mask_ &= ~(1u << lsb);
        DispatchClassWrite(current_offset_ + lsb, word);
        return;
    }

    if (pending_count_ != 0) {
        --pending_count_;
        DispatchClassWrite(current_offset_, word);
        if (incrementing_) {
            ++current_offset_;
        }
        return;
    }

    const auto opcode = static_cast<Host1xOpCode>((word >> 28) & 0xFu);
    switch (opcode) {
        case Host1xOpCode::SetClass: {
            pending_mask_ = word & 0x3Fu;
            active_class_ = static_cast<Host1xClassId>((word >> 6) & 0x3FFu);
            current_offset_ = (word >> 16) & 0xFFFu;
            break;
        }
        case Host1xOpCode::Incr:
        case Host1xOpCode::NonIncr: {
            pending_count_ = word & 0xFFFFu;
            current_offset_ = (word >> 16) & 0xFFFu;
            incrementing_ = (opcode == Host1xOpCode::Incr);
            break;
        }
        case Host1xOpCode::Mask: {
            pending_mask_ = word & 0xFFFFu;
            current_offset_ = (word >> 16) & 0xFFFu;
            break;
        }
        case Host1xOpCode::Imm: {
            const u32 data = word & 0xFFFu;
            current_offset_ = (word >> 16) & 0xFFFu;
            DispatchClassWrite(current_offset_, data);
            break;
        }
        case Host1xOpCode::IncrW:
        case Host1xOpCode::NonIncrW: {
            current_offset_ = word & 0xFFFu;
            incrementing_ = (opcode == Host1xOpCode::IncrW);
            waiting_wide_count_ = true;
            break;
        }
        case Host1xOpCode::Extend: {
            // Sub-ops: 0 = AcquireMlock, 1 = ReleaseMlock (no-op in synchronous host execution)
            break;
        }
        default:
            break;
    }
}

void Host1xDevice::DispatchClassWrite(u32 reg_word_offset, u32 data) {
    if (active_class_ == Host1xClassId::Host1x) {
        if (reg_word_offset == kThiIncrSyncptWord) {
            IncrementSyncpt(data & 0xFFu, 1);
        } else if (reg_word_offset == kHost1xPayload32) {
            host1x_syncpt_payload32_ = data;
        } else if (reg_word_offset == kHost1xWaitSyncpt32) {
            u32 dummy = 0;
            SyncptWait(data & 0xFFu, host1x_syncpt_payload32_, dummy);
        }
        return;
    }

    IHost1xEngine* engine = nullptr;
    u32* method0 = nullptr;
    if (active_class_ == Host1xClassId::Nvdec) {
        engine = nvdec_engine_;
        method0 = &nvdec_method0_;
    } else if (active_class_ == Host1xClassId::Vic) {
        engine = vic_engine_;
        method0 = &vic_method0_;
    }

    if (reg_word_offset == kThiIncrSyncptWord) {
        // THI INCR_SYNCPT: bits [7:0] = syncpt id, bits [15:8] = cond (0=Imm, 1=OpDone)
        IncrementSyncpt(data & 0xFFu, 1);
        return;
    }

    if (!engine || !method0) {
        return;
    }

    if (reg_word_offset == kThiMethod0Word) {
        *method0 = data;
    } else if (reg_word_offset == kThiMethod1Word) {
        engine->WriteRegister((*method0) * 4u, data);
    } else if (reg_word_offset >= 0x40u) {
        // Direct class register write (engine registers start at byte offset 0x100 = word 0x40)
        engine->WriteRegister(reg_word_offset * 4u, data);
    }
}

u32 Host1xDevice::AllocateSyncpoint(bool /*client_managed*/) {
    for (u32 i = 1; i < kMaxSyncpoints; ++i) {
        if (!syncpt_allocated_[i]) {
            syncpt_allocated_[i] = true;
            return i;
        }
    }
    return 1;
}

u32 Host1xDevice::GetOrAllocateModuleSyncpoint(u32 module_slot) {
    if (module_slot >= module_syncpoints_.size()) {
        return AllocateSyncpoint(false);
    }
    if (module_syncpoints_[module_slot] == 0) {
        module_syncpoints_[module_slot] = AllocateSyncpoint(false);
    }
    return module_syncpoints_[module_slot];
}

u32 Host1xDevice::IncrementSyncpt(u32 id, u32 count) {
    if (id >= kMaxSyncpoints) return 0;
    syncpt_min_[id] += count;
    if (static_cast<i32>(syncpt_min_[id] - syncpt_max_[id]) > 0) {
        syncpt_max_[id] = syncpt_min_[id];
    }
    return syncpt_min_[id];
}

u32 Host1xDevice::IncrementSyncptMax(u32 id, u32 count) {
    if (id >= kMaxSyncpoints) return 0;
    syncpt_max_[id] += count;
    return syncpt_max_[id];
}

void Host1xDevice::AdvanceMinToMax(u32 id) {
    if (id >= kMaxSyncpoints) return;
    if (static_cast<i32>(syncpt_max_[id] - syncpt_min_[id]) > 0) {
        syncpt_min_[id] = syncpt_max_[id];
    }
}

u32 Host1xDevice::SyncptRead(u32 id) const {
    return id < kMaxSyncpoints ? syncpt_min_[id] : 0;
}

u32 Host1xDevice::SyncptReadMax(u32 id) const {
    return id < kMaxSyncpoints ? syncpt_max_[id] : 0;
}

bool Host1xDevice::SyncptWait(u32 id, u32 threshold, u32& out_value) {
    if (id >= kMaxSyncpoints) {
        out_value = 0;
        return false;
    }
    // Since Host1x executes synchronously on submit and JSPI drains WebCodecs before returning,
    // advance min to at least threshold if the threshold has been scheduled (<= max).
    if (static_cast<i32>(syncpt_min_[id] - threshold) < 0 &&
        static_cast<i32>(syncpt_max_[id] - threshold) >= 0) {
        syncpt_min_[id] = threshold;
    }
    out_value = syncpt_min_[id];
    return static_cast<i32>(syncpt_min_[id] - threshold) >= 0;
}

}  // namespace wasmnx::video
