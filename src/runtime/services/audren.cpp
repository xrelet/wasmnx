#include "runtime/services/services.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#ifdef WASMNX_HAS_AUDIO_DSP
#include "audio/audren_dsp.hpp"
#endif

namespace wasmnx::runtime {

namespace {

constexpr u32 kOutputSampleRate = 48000;
constexpr u32 kTargetBufferedFrames = 4800;  // ~100 ms steady-state jitter cushion at 48 kHz
constexpr u32 kMaxBufferedFrames = 7680;     // ~160 ms hard ceiling
constexpr u32 kMaxStagedFrames = 16384;      // Per-session 48 kHz staging cap

void ResampleStereoTo48k(const f32* stereo,
                         u32 frames,
                         u32 src_rate,
                         f64& phase,
                         f32& prev_l,
                         f32& prev_r,
                         std::vector<f32>& dst) {
    if (frames == 0 || !stereo) return;
    if (src_rate == 0 || src_rate == kOutputSampleRate) {
        dst.insert(dst.end(), stereo, stereo + static_cast<std::size_t>(frames) * 2u);
        prev_l = stereo[(frames - 1) * 2 + 0];
        prev_r = stereo[(frames - 1) * 2 + 1];
        return;
    }
    const f64 ratio = static_cast<f64>(src_rate) / static_cast<f64>(kOutputSampleRate);
    const std::size_t est = static_cast<std::size_t>(std::ceil(static_cast<f64>(frames) / ratio) + 4.0) * 2u;
    dst.reserve(dst.size() + est);
    while (phase < static_cast<f64>(frames)) {
        const i64 idx = static_cast<i64>(std::floor(phase));
        const f32 frac = static_cast<f32>(phase - static_cast<f64>(idx));
        const f32 l0 = (idx < 0) ? prev_l : stereo[static_cast<std::size_t>(idx) * 2 + 0];
        const f32 r0 = (idx < 0) ? prev_r : stereo[static_cast<std::size_t>(idx) * 2 + 1];
        const std::size_t i1 = static_cast<std::size_t>(std::min<i64>(idx + 1, static_cast<i64>(frames) - 1));
        const f32 l1 = stereo[i1 * 2 + 0];
        const f32 r1 = stereo[i1 * 2 + 1];
        dst.push_back(l0 + (l1 - l0) * frac);
        dst.push_back(r0 + (r1 - r0) * frac);
        phase += ratio;
    }
    phase -= static_cast<f64>(frames);
    prev_l = stereo[(frames - 1) * 2 + 0];
    prev_r = stereo[(frames - 1) * 2 + 1];
}

struct StereoFifo48k {
    std::vector<f32> samples;  // interleaved L, R
    std::size_t read_frames = 0;

    u32 AvailableFrames() const {
        const std::size_t total = samples.size() / 2u;
        return (total > read_frames) ? static_cast<u32>(total - read_frames) : 0u;
    }

    void AppendResampled(const f32* stereo, u32 frames, u32 src_rate,
                         f64& phase, f32& prev_l, f32& prev_r) {
        if (read_frames > 0 && read_frames * 2u >= samples.size()) {
            samples.clear();
            read_frames = 0;
        }
        ResampleStereoTo48k(stereo, frames, src_rate, phase, prev_l, prev_r, samples);
        const u32 avail = AvailableFrames();
        if (avail > kMaxStagedFrames) {
            read_frames += (avail - kMaxStagedFrames);
            Compact();
        }
    }

    u32 MixAndConsume(f32* mix_buf, u32 max_frames, bool write_output) {
        const u32 avail = AvailableFrames();
        const u32 take = std::min(avail, max_frames);
        if (take == 0) return 0;
        if (write_output && mix_buf) {
            const f32* src = samples.data() + read_frames * 2u;
            for (u32 i = 0; i < take * 2u; ++i) {
                mix_buf[i] += src[i];
            }
        }
        read_frames += take;
        if (read_frames * 2u >= samples.size()) {
            samples.clear();
            read_frames = 0;
        } else if (read_frames >= 4096) {
            Compact();
        }
        return take;
    }

    void Clear() {
        samples.clear();
        read_frames = 0;
    }

private:
    void Compact() {
        if (read_frames == 0) return;
        const std::size_t rem_floats = samples.size() - read_frames * 2u;
        if (rem_floats > 0) {
            std::memmove(samples.data(), samples.data() + read_frames * 2u, rem_floats * sizeof(f32));
        }
        samples.resize(rem_floats);
        read_frames = 0;
    }
};

struct AudioRendererPaceState;
struct AudioOutQueueState;

class AudioSessionMixer;

#pragma pack(push, 1)
struct AudioRendererConfigRaw {
    u32 sample_rate = 48000;
    u32 sample_count = 240;
    u32 mix_buffer_count = 24;
    u32 sub_mix_count = 0;
    u32 voice_count = 24;
    u32 sink_count = 1;
    u32 effect_count = 0;
    u32 perf_frames_count = 0;
    u8 voice_drop_enabled = 0;
    u8 unknown21 = 0;
    u8 rendering_device = 0;
    u8 execution_mode = 0;
    u32 splitter_count = 0;
    i32 splitter_dest_count = 0;
    u32 external_context_size = 0;
    u32 revision = 0x31564552u;  // "REV1"
};
static_assert(sizeof(AudioRendererConfigRaw) == 0x34);

struct UpdateDataHeaderRaw {
    i32 revision = 0x31564552;
    u32 behaviour_size = 0;
    u32 memory_pools_size = 0;
    u32 voices_size = 0;
    u32 voice_resources_size = 0;
    u32 effects_size = 0;
    u32 mixes_size = 0;
    u32 sinks_size = 0;
    u32 perf_buffer_size = 0;
    u32 splitter_size = 0;
    u32 render_info_size = 0;
    i32 reserved[4]{};
    u32 total_size = sizeof(UpdateDataHeaderRaw);
};
static_assert(sizeof(UpdateDataHeaderRaw) == 0x40);

struct MemoryPoolInParam {
    u64 cpu_address;
    u64 size;
    u32 state;  // 2 = RequestDetach, 4 = RequestAttach
    u32 reserved[3];
};
static_assert(sizeof(MemoryPoolInParam) == 0x20);

struct MemoryPoolOutStatus {
    u32 state;  // 3 = Detached, 5 = Attached
    u32 reserved[3];
};
static_assert(sizeof(MemoryPoolOutStatus) == 0x10);

struct WaveBufferRaw {
    u64 address;
    u64 size;
    i32 start_sample_offset;
    i32 end_sample_offset;
    u8 is_looping;
    u8 is_end_of_stream;
    u8 sent_to_server;
    u8 reserved0;
    i32 loop_count;
    u64 context_address;
    u64 context_size;
    i32 loop_start_sample_offset;
    i32 loop_end_sample_offset;
};
static_assert(sizeof(WaveBufferRaw) == 0x38);

struct VoiceInParamRaw {
    i32 id;
    i32 node_id;
    u8 is_new;
    u8 in_use;
    u8 play_state;     // 0 = Started, 1 = Stopped, 2 = Paused
    u8 sample_format;  // 1 = PcmInt8, 2 = PcmInt16, 3 = PcmInt24, 4 = PcmInt32, 5 = PcmFloat, 6 = Adpcm
    u32 sample_rate;
    u32 priority;
    u32 sorting_order;
    u32 channel_count;
    f32 pitch;
    f32 volume;
    u8 biquads[24];
    u32 wave_buffers_count;
    u32 wave_buffers_index;
    u32 reserved1;
    u64 data_source_state_addr;
    u64 data_source_state_size;
    i32 mix_id;
    u32 splitter_id;
    WaveBufferRaw wave_buffers[4];
    i32 channel_resource_ids[6];
    u8 tail[0x18];
};
static_assert(sizeof(VoiceInParamRaw) == 0x170);

struct VoiceOutStatusRaw {
    u64 played_sample_count = 0;
    u32 played_wave_buffers_count = 0;
    u8 voice_drop_flag = 0;
    u8 reserved[3]{};
};
static_assert(sizeof(VoiceOutStatusRaw) == 0x10);
#pragma pack(pop)

struct VoicePlaybackState {
    u32 active_wb_idx = 0;
    f64 sample_cursor = 0.0;
    u64 played_samples = 0;
    u32 played_wave_buffers = 0;
    std::array<bool, 4> wb_consumed{};
};

// ============================================================================
// IAudioDevice
// ============================================================================
class AudioDeviceService final : public IService {
public:
    AudioDeviceService() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IAudioDevice"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // ListAudioDeviceName
            case 6: {  // ListAudioDeviceNameAuto
                char name[0x100] = "AudioStereoJackOutput";
                ctx.WriteOutAutoBuffer(name, sizeof(name), 0);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 1:    // SetAudioDeviceOutputVolume
            case 7: {  // SetAudioDeviceOutputVolumeAuto
                volume_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                return svc_result::kSuccess;
            }
            case 2:    // GetAudioDeviceOutputVolume
            case 8: {  // GetAudioDeviceOutputVolumeAuto
                ctx.resp.Push<f32>(volume_);
                return svc_result::kSuccess;
            }
            case 3:    // GetActiveAudioDeviceName
            case 10: { // GetActiveAudioDeviceNameAuto
                char name[0x100] = "AudioStereoJackOutput";
                ctx.WriteOutAutoBuffer(name, sizeof(name), 0);
                return svc_result::kSuccess;
            }
            case 4:    // QueryAudioDeviceSystemEvent
            case 11: { // QueryAudioDeviceInputEvent
                return ctx.PushCopyHandle(event_.readable);
            }
            case 5: {  // GetActiveChannelCount -> u32
                ctx.resp.Push<u32>(2);
                return svc_result::kSuccess;
            }
            case 12: { // QueryAudioDeviceOutputEvent
                return ctx.PushCopyHandle(event_.readable);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
    f32 volume_ = 1.0f;
};

// ============================================================================
// Shared Per-VSync Stereo Mixer (mixes all active IAudioOut & IAudioRenderer)
// ============================================================================
struct AudioRendererPaceState {
    KEventPair system_event;
    u32 sample_rate = 48000;
    u32 sample_count = 240;
    f64 credit_frames = 480.0;
    StereoFifo48k staged_48k;
    bool started = false;
};

struct PendingAudioOutBuffer {
    u64 tag = 0;
    u32 frames = 0;
    u32 pushed_frames = 0;
    std::vector<f32> pcm;  // interleaved stereo f32 (frames * 2)
};

struct AudioOutQueueState {
    KEventPair release_event;
    std::vector<PendingAudioOutBuffer> pending;
    std::vector<u64> released_tags;
    f64 credit_frames = 0.0;
    u64 played_frames = 0;
    u32 sample_rate = 48000;
    f64 resample_phase = 0.0;
    f32 resample_prev_l = 0.0f;
    f32 resample_prev_r = 0.0f;
    StereoFifo48k staged_48k;
    bool started = false;
};

void DrainAudioOutPendingToStaged(AudioOutQueueState& q) {
    if (q.pending.empty()) return;
    const u32 budget = static_cast<u32>(std::max(0.0, std::floor(q.credit_frames)));
    if (budget == 0) return;

    bool released_any = false;
    u32 drained_total = 0;
    while (!q.pending.empty() && drained_total < budget) {
        auto& front = q.pending.front();
        if (front.frames == 0 || front.pcm.empty()) {
            q.released_tags.push_back(front.tag);
            q.pending.erase(q.pending.begin());
            released_any = true;
            continue;
        }
        const u32 rem = front.frames - front.pushed_frames;
        const u32 take = std::min(rem, budget - drained_total);
        q.staged_48k.AppendResampled(
            front.pcm.data() + static_cast<std::size_t>(front.pushed_frames) * 2u,
            take,
            q.sample_rate,
            q.resample_phase,
            q.resample_prev_l,
            q.resample_prev_r);
        front.pushed_frames += take;
        drained_total += take;
        q.played_frames += take;
        if (front.pushed_frames >= front.frames) {
            q.released_tags.push_back(front.tag);
            q.pending.erase(q.pending.begin());
            released_any = true;
        }
    }
    q.credit_frames = std::max(0.0, q.credit_frames - static_cast<f64>(drained_total));
    if (released_any && q.release_event.writable) {
        q.release_event.writable->Signal();
    }
}

class AudioSessionMixer {
public:
    std::recursive_mutex& Mutex() { return mutex_; }

    void RegisterOut(const std::shared_ptr<AudioOutQueueState>& q) {
        std::lock_guard lock(mutex_);
        out_sessions_.push_back(q);
    }

    void RegisterRenderer(const std::shared_ptr<AudioRendererPaceState>& p) {
        std::lock_guard lock(mutex_);
        ren_sessions_.push_back(p);
    }

    void OnRendererProduced(AudioRendererPaceState& pace,
                            const f32* stereo,
                            u32 frames,
                            u32 src_rate,
                            f64& phase,
                            f32& prev_l,
                            f32& prev_r,
                            HorizonServices& services) {
        if (frames == 0 || !stereo) return;
        std::lock_guard lock(mutex_);
        // Synchronous single-renderer shortcut before the first VSync tick (keeps direct IPC unit tests working).
        if (!has_tick_ && CountActiveStreams() <= 1u) {
            std::vector<f32> tmp;
            ResampleStereoTo48k(stereo, frames, src_rate, phase, prev_l, prev_r, tmp);
            if (!tmp.empty()) {
                services.AudioRing().PushFramesF32(tmp.data(), static_cast<u32>(tmp.size() / 2u));
            }
            return;
        }
        pace.staged_48k.AppendResampled(stereo, frames, src_rate, phase, prev_l, prev_r);
    }

    void Tick(HorizonServices& services) {
        std::lock_guard lock(mutex_);
        PruneExpired();
        bool any_started = false;
        bool any_queued_audio = false;
        for (const auto& wq : out_sessions_) {
            if (auto q = wq.lock(); q && q->started) {
                any_started = true;
                if (!q->pending.empty() || q->staged_48k.AvailableFrames() > 0) {
                    any_queued_audio = true;
                }
            }
        }
        for (const auto& wp : ren_sessions_) {
            if (auto p = wp.lock(); p && p->started) {
                any_started = true;
                if (p->staged_48k.AvailableFrames() > 0) {
                    any_queued_audio = true;
                }
            }
        }

        if (!any_started) {
            has_tick_ = false;
            frame_accum_48k_ = 0.0;
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        f64 dt_sec = 1.0 / 60.0;
        if (has_tick_) {
            dt_sec = std::chrono::duration<f64>(now - last_tick_).count();
            dt_sec = std::clamp(dt_sec, 0.0, 0.08);
        }
        last_tick_ = now;
        has_tick_ = true;

        const u32 total_buffered = services.TotalBufferedAudioFrames();
        f64 add_48k = dt_sec * static_cast<f64>(kOutputSampleRate);
        if (any_queued_audio && total_buffered < kTargetBufferedFrames) {
            const f64 deficit = static_cast<f64>(kTargetBufferedFrames - total_buffered);
            add_48k += std::min<f64>(480.0, deficit * 0.25);
        }

        frame_accum_48k_ += add_48k;
        const u32 mix_frames = std::min<u32>(4800u, static_cast<u32>(std::floor(frame_accum_48k_)));
        if (mix_frames == 0) return;
        frame_accum_48k_ -= static_cast<f64>(mix_frames);

        const bool write_output =
            (total_buffered < kMaxBufferedFrames) &&
            (services.AudioRing().AvailableWriteFrames() >= mix_frames);
        if (write_output) {
            mix_buf_.assign(static_cast<std::size_t>(mix_frames) * 2u, 0.0f);
        }

        u32 mixed_frames = 0;
        // Advance every started IAudioOut independently at real-time speed so concurrent streams
        // (e.g., main game audio + libmovie audio) mix cleanly and never starve one another.
        for (const auto& wq : out_sessions_) {
            auto q = wq.lock();
            if (!q || !q->started) continue;
            const f64 scale = static_cast<f64>(q->sample_rate) / static_cast<f64>(kOutputSampleRate);
            const f64 src_add = static_cast<f64>(mix_frames) * scale;
            const f64 max_credit = static_cast<f64>(q->sample_rate) * 0.12;
            if (!q->pending.empty() || q->staged_48k.AvailableFrames() > 0) {
                q->credit_frames = std::min(max_credit, q->credit_frames + src_add);
                DrainAudioOutPendingToStaged(*q);
            } else {
                q->credit_frames = std::min(max_credit, std::min(q->credit_frames + src_add, 1920.0 * scale));
            }
            const u32 taken = q->staged_48k.MixAndConsume(
                write_output ? mix_buf_.data() : nullptr, mix_frames, write_output);
            if (taken > mixed_frames) {
                mixed_frames = taken;
            }
        }

        for (const auto& wp : ren_sessions_) {
            auto p = wp.lock();
            if (!p || !p->started) continue;
            const f64 scale = static_cast<f64>(p->sample_rate) / static_cast<f64>(kOutputSampleRate);
            const f64 sample_cnt = static_cast<f64>(p->sample_count);
            const f64 max_credit = std::max<f64>(3840.0, sample_cnt * 16.0);
            p->credit_frames = std::min(max_credit, p->credit_frames + static_cast<f64>(mix_frames) * scale);
            if (p->credit_frames >= sample_cnt && p->system_event.writable) {
                p->system_event.writable->Signal();
            }
            const u32 taken = p->staged_48k.MixAndConsume(
                write_output ? mix_buf_.data() : nullptr, mix_frames, write_output);
            if (taken > mixed_frames) {
                mixed_frames = taken;
            }
        }

        // Only push the frames actually mixed so short staging ticks (e.g. 3*240=720 < 800
        // or an audout buffer boundary) never inject hard zero-silence gaps into the PCM stream.
        if (write_output && mixed_frames > 0) {
            const std::size_t sample_count = static_cast<std::size_t>(mixed_frames) * 2u;
            for (std::size_t i = 0; i < sample_count; ++i) {
                mix_buf_[i] = std::clamp(mix_buf_[i], -1.0f, 1.0f);
            }
            services.AudioRing().PushFramesF32(mix_buf_.data(), mixed_frames);
        }
    }

private:
    void PruneExpired() {
        out_sessions_.erase(
            std::remove_if(out_sessions_.begin(), out_sessions_.end(),
                           [](const auto& w) { return w.expired(); }),
            out_sessions_.end());
        ren_sessions_.erase(
            std::remove_if(ren_sessions_.begin(), ren_sessions_.end(),
                           [](const auto& w) { return w.expired(); }),
            ren_sessions_.end());
    }

    u32 CountActiveStreams() const {
        u32 n = 0;
        for (const auto& wq : out_sessions_) {
            if (auto q = wq.lock(); q && q->started) ++n;
        }
        for (const auto& wp : ren_sessions_) {
            if (auto p = wp.lock(); p && p->started) ++n;
        }
        return n;
    }

    mutable std::recursive_mutex mutex_;
    std::vector<std::weak_ptr<AudioOutQueueState>> out_sessions_;
    std::vector<std::weak_ptr<AudioRendererPaceState>> ren_sessions_;
    std::vector<f32> mix_buf_;
    bool has_tick_ = false;
    std::chrono::steady_clock::time_point last_tick_{};
    f64 frame_accum_48k_ = 0.0;
};

// ============================================================================
// IAudioRenderer
// ============================================================================
class AudioRendererService final : public IService {
public:
    AudioRendererService(HorizonServices& services,
                         std::shared_ptr<AudioSessionMixer> mixer,
                         AudioRendererConfigRaw cfg)
        : services_(services),
          mixer_(std::move(mixer)),
          cfg_(cfg),
          pace_(std::make_shared<AudioRendererPaceState>()) {
        if (cfg_.sample_rate == 0) cfg_.sample_rate = 48000;
        if (cfg_.sample_count == 0) cfg_.sample_count = 240;
        if (cfg_.voice_count == 0) cfg_.voice_count = 24;
        services_.AudioRing().SetSampleRate(kOutputSampleRate);
        voice_states_.resize(std::min<u32>(cfg_.voice_count, 512));
        pace_->system_event = KEventPair::Create(true);
        pace_->sample_rate = cfg_.sample_rate;
        pace_->sample_count = cfg_.sample_count;
        pace_->credit_frames = 3600.0;
        mixer_->RegisterRenderer(pace_);
    }

    const char* Name() const override { return "IAudioRenderer"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetSampleRate
                ctx.resp.Push<i32>(static_cast<i32>(cfg_.sample_rate));
                return svc_result::kSuccess;
            case 1:  // GetSampleCount
                ctx.resp.Push<i32>(static_cast<i32>(cfg_.sample_count));
                return svc_result::kSuccess;
            case 2:  // GetMixBufferCount
                ctx.resp.Push<i32>(static_cast<i32>(cfg_.mix_buffer_count));
                return svc_result::kSuccess;
            case 3: {  // GetState (0 = Started, 1 = Stopped)
                std::lock_guard lock(mixer_->Mutex());
                ctx.resp.Push<i32>(pace_->started ? 0 : 1);
                return svc_result::kSuccess;
            }
            case 4:  // RequestUpdateAudioRenderer
            case 10: // RequestUpdateAudioRendererAuto
                return HandleUpdate(ctx, ctx.req.command_id == 10);
            case 5: {  // Start
                std::lock_guard lock(mixer_->Mutex());
                pace_->started = true;
                pace_->credit_frames = 2400.0;
                if (pace_->system_event.writable) pace_->system_event.writable->Signal();
                return svc_result::kSuccess;
            }
            case 6: {  // Stop
                std::lock_guard lock(mixer_->Mutex());
                pace_->started = false;
                pace_->staged_48k.Clear();
                return svc_result::kSuccess;
            }
            case 7:  // QuerySystemEvent -> CopyHandle
                return ctx.PushCopyHandle(pace_->system_event.readable);
            case 8:  // SetRenderingTimeLimit
                rendering_time_limit_ = ctx.req.ReadArgOr<i32>(0, 100);
                return svc_result::kSuccess;
            case 9:  // GetRenderingTimeLimit
                ctx.resp.Push<i32>(rendering_time_limit_);
                return svc_result::kSuccess;
            case 11: // ExecuteAudioRendererRendering
                return svc_result::kSuccess;
            case 12: // SetVoiceDropParameter
                return svc_result::kSuccess;
            case 13: // GetVoiceDropParameter
                ctx.resp.Push<f32>(1.0f);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    Result HandleUpdate(IpcContext& ctx, bool auto_buf) {
        std::vector<u8> input = auto_buf ? ctx.ReadInAutoBuffer(0) : ctx.ReadInBuffer(0);
        if (input.size() < sizeof(UpdateDataHeaderRaw)) {
            return audio_result::kInsufficientBuffer;
        }

#ifdef WASMNX_HAS_AUDIO_DSP
        if (!dsp_init_attempted_) {
            dsp_init_attempted_ = true;
            auto candidate = std::make_unique<audio::AudioRendererDsp>();
            std::array<u8, sizeof(AudioRendererConfigRaw)> cfg_bytes{};
            std::memcpy(cfg_bytes.data(), &cfg_, sizeof(cfg_bytes));
            const Result init_r = candidate->Initialize(cfg_bytes, audio::GuestMemory::Bind(ctx.memory));
            if (init_r.IsSuccess()) {
                dsp_ = std::move(candidate);
            } else {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "[audren] DSP init failed rev=0x%08x err=0x%x",
                              cfg_.revision, init_r.raw);
                ctx.kernel.AppendLog(msg);
            }
        }
        if (dsp_) {
            std::vector<u8> dsp_out(dsp_->OutputSize(), 0);
            const Result upd_r = dsp_->RequestUpdateAudioRenderer(input, dsp_out);
            if (upd_r.IsFailure() && std::has_single_bit(++dsp_rejected_updates_)) {
                LogRejectedUpdate(ctx, input, upd_r);
            }
            dsp_in_use_ = dsp_in_use_ || upd_r.IsSuccess();
            if (dsp_in_use_ && upd_r.IsFailure()) {
                // Streams go permanently out of step if the game sees any other
                // playback counters, so keep reporting and playing the DSP's own.
                dsp_->WriteStatus(dsp_out);
            }
            if (dsp_in_use_) {
                return FinishDspUpdate(ctx, auto_buf, dsp_out);
            }
        }
#endif

        UpdateDataHeaderRaw in_hdr{};
        std::memcpy(&in_hdr, input.data(), sizeof(in_hdr));

        // Walk input sections in official Horizon order:
        // Behaviour -> MemoryPools -> VoiceResources -> Voices -> Effects -> Mixes -> Sinks -> Splitter
        std::size_t in_pos = sizeof(UpdateDataHeaderRaw);
        auto take_section = [&](u32 sz) -> std::span<const u8> {
            if (sz == 0 || in_pos + sz > input.size()) return {};
            auto sp = std::span<const u8>(input.data() + in_pos, sz);
            in_pos += sz;
            return sp;
        };

        (void)take_section(in_hdr.behaviour_size);
        auto mempool_bytes = take_section(in_hdr.memory_pools_size);
        (void)take_section(in_hdr.voice_resources_size);
        auto voice_bytes = take_section(in_hdr.voices_size);
        auto effect_bytes = take_section(in_hdr.effects_size);
        (void)take_section(in_hdr.mixes_size);
        auto sink_bytes = take_section(in_hdr.sinks_size);
        (void)take_section(in_hdr.splitter_size);

        // Process memory pools
        std::size_t pool_count = mempool_bytes.size() / sizeof(MemoryPoolInParam);
        std::vector<MemoryPoolOutStatus> pool_out(pool_count);
        for (std::size_t i = 0; i < pool_count; ++i) {
            MemoryPoolInParam mp{};
            std::memcpy(&mp, mempool_bytes.data() + i * sizeof(MemoryPoolInParam), sizeof(mp));
            // 4 = RequestAttach -> 5 = Attached; 2 = RequestDetach -> 3 = Detached
            pool_out[i].state = (mp.state == 4) ? 5u : ((mp.state == 2) ? 3u : mp.state);
        }

        // Mix active voices into stereo float32 buffer
        const u32 frames = cfg_.sample_count;
        std::vector<f32> mix_lr(static_cast<std::size_t>(frames) * 2, 0.0f);

        std::size_t voice_count = voice_bytes.size() / sizeof(VoiceInParamRaw);
        if (voice_states_.size() < voice_count) {
            voice_states_.resize(voice_count);
        }
        std::vector<VoiceOutStatusRaw> voice_out(voice_count);

        for (std::size_t v = 0; v < voice_count; ++v) {
            VoiceInParamRaw vp{};
            std::memcpy(&vp, voice_bytes.data() + v * sizeof(VoiceInParamRaw), sizeof(vp));
            auto& st = voice_states_[v];

            if (vp.is_new) {
                st = {};
                st.active_wb_idx = vp.wave_buffers_index & 3u;
            }

            if (vp.in_use && vp.play_state == 0 && pace_->started) {
                u32 wb_idx = st.active_wb_idx & 3u;
                const auto& wb = vp.wave_buffers[wb_idx];
                if (wb.address != 0 && wb.size > 0 && wb.end_sample_offset > wb.start_sample_offset) {
                    u32 ch = std::clamp<u32>(vp.channel_count, 1, 2);
                    f64 step = static_cast<f64>(vp.sample_rate > 0 ? vp.sample_rate : cfg_.sample_rate) /
                               static_cast<f64>(cfg_.sample_rate) *
                               static_cast<f64>(vp.pitch > 0.0f ? vp.pitch : 1.0f);
                    f32 vol = vp.volume;
                    i32 start_s = wb.start_sample_offset;
                    i32 end_s = wb.end_sample_offset;
                    i32 len_s = end_s - start_s;

                    // Decode PCM16 / PCM8 / Float32 from GuestMemory
                    for (u32 f = 0; f < frames; ++f) {
                        i32 s_idx = start_s + static_cast<i32>(st.sample_cursor);
                        if (s_idx >= end_s) {
                            if (wb.is_looping && len_s > 0) {
                                st.sample_cursor = std::fmod(st.sample_cursor, static_cast<f64>(len_s));
                                s_idx = start_s + static_cast<i32>(st.sample_cursor);
                            } else {
                                if (!st.wb_consumed[wb_idx]) {
                                    st.wb_consumed[wb_idx] = true;
                                    st.played_wave_buffers++;
                                    st.active_wb_idx = (wb_idx + 1) & 3u;
                                    st.sample_cursor = 0.0;
                                    if (wb.is_end_of_stream) {
                                        st.played_samples = 0;
                                    }
                                }
                                break;
                            }
                        }

                        f32 sl = 0.0f, sr = 0.0f;
                        if (vp.sample_format == 2) {  // PCM16
                            u64 byte_off = static_cast<u64>(s_idx) * ch * 2;
                            if (byte_off + ch * 2 <= wb.size) {
                                i16 s[2]{};
                                if (ctx.memory.ReadBytes(wb.address + byte_off, s, ch * 2)) {
                                    sl = static_cast<f32>(s[0]) / 32768.0f;
                                    sr = (ch > 1) ? (static_cast<f32>(s[1]) / 32768.0f) : sl;
                                }
                            }
                        } else if (vp.sample_format == 5) {  // Float32
                            u64 byte_off = static_cast<u64>(s_idx) * ch * 4;
                            if (byte_off + ch * 4 <= wb.size) {
                                f32 s[2]{};
                                if (ctx.memory.ReadBytes(wb.address + byte_off, s, ch * 4)) {
                                    sl = s[0];
                                    sr = (ch > 1) ? s[1] : sl;
                                }
                            }
                        } else if (vp.sample_format == 1) {  // PCM8
                            u64 byte_off = static_cast<u64>(s_idx) * ch;
                            if (byte_off + ch <= wb.size) {
                                i8 s[2]{};
                                if (ctx.memory.ReadBytes(wb.address + byte_off, s, ch)) {
                                    sl = static_cast<f32>(s[0]) / 128.0f;
                                    sr = (ch > 1) ? (static_cast<f32>(s[1]) / 128.0f) : sl;
                                }
                            }
                        }

                        mix_lr[f * 2 + 0] += sl * vol;
                        mix_lr[f * 2 + 1] += sr * vol;
                        st.sample_cursor += step;
                        st.played_samples++;
                    }
                }
            }

            voice_out[v].played_sample_count = st.played_samples;
            voice_out[v].played_wave_buffers_count = st.played_wave_buffers;
            voice_out[v].voice_drop_flag = 0;
        }

        if (pace_->started) {
            for (f32& s : mix_lr) {
                s = std::clamp(s, -1.0f, 1.0f);
            }
            mixer_->OnRendererProduced(*pace_, mix_lr.data(), frames, cfg_.sample_rate,
                                       resample_phase_, resample_prev_l_, resample_prev_r_,
                                       services_);
            elapsed_frames_++;
            ConsumeFrameAndPaceEvent(frames);
        }

        // Build output buffer: UpdateDataHeader + MemoryPoolsOut + VoicesOut + EffectsOut + SinksOut + PerformanceOut + BehaviourError + RenderInfo
        const u32 rev_num = (cfg_.revision >= 0x30564552u) ? ((cfg_.revision - 0x30564552u) >> 24) : 1u;
        const u32 out_mempool_bytes = static_cast<u32>(pool_out.size() * sizeof(MemoryPoolOutStatus));
        const u32 out_voice_bytes = static_cast<u32>(cfg_.voice_count * sizeof(VoiceOutStatusRaw));
        const u32 out_effect_stride = rev_num >= 9u ? 0x90u : 0x10u;
        const u32 out_effect_bytes = cfg_.effect_count * out_effect_stride;
        const u32 out_sink_bytes = cfg_.sink_count * 0x20u;
        const u32 out_perf_bytes = 0x10u;
        const u32 out_behav_bytes = 0xB0u;  // BehaviourErrorInfoOutStatus
        const u32 out_render_info_bytes = rev_num >= 5u ? 0x10u : 0u;

        UpdateDataHeaderRaw out_hdr{};
        out_hdr.revision = in_hdr.revision;
        out_hdr.behaviour_size = out_behav_bytes;
        out_hdr.memory_pools_size = out_mempool_bytes;
        out_hdr.voices_size = out_voice_bytes;
        out_hdr.effects_size = out_effect_bytes;
        out_hdr.sinks_size = out_sink_bytes;
        out_hdr.perf_buffer_size = out_perf_bytes;
        out_hdr.render_info_size = out_render_info_bytes;
        out_hdr.total_size = sizeof(UpdateDataHeaderRaw) + out_mempool_bytes + out_voice_bytes +
                             out_effect_bytes + out_sink_bytes + out_perf_bytes +
                             out_behav_bytes + out_render_info_bytes;

        std::vector<u8> output(out_hdr.total_size, 0);
        std::size_t pos = 0;
        std::memcpy(output.data() + pos, &out_hdr, sizeof(out_hdr));
        pos += sizeof(out_hdr);
        if (out_mempool_bytes > 0) {
            std::memcpy(output.data() + pos, pool_out.data(), out_mempool_bytes);
            pos += out_mempool_bytes;
        }
        const u32 copy_voice_bytes = static_cast<u32>(
            std::min<std::size_t>(out_voice_bytes, voice_out.size() * sizeof(VoiceOutStatusRaw)));
        if (copy_voice_bytes > 0) {
            std::memcpy(output.data() + pos, voice_out.data(), copy_voice_bytes);
        }
        pos += out_voice_bytes;
        pos += out_effect_bytes;
        pos += out_sink_bytes;
        pos += out_perf_bytes;
        pos += out_behav_bytes;
        if (out_render_info_bytes >= sizeof(u64) && pos + sizeof(u64) <= output.size()) {
            std::memcpy(output.data() + pos, &elapsed_frames_, sizeof(u64));
        }

        if (auto_buf) {
            ctx.WriteOutAutoBuffer(output.data(), output.size(), 0);
        } else {
            ctx.WriteOutBuffer(output.data(), output.size(), 0);
        }
        return svc_result::kSuccess;
    }

#ifdef WASMNX_HAS_AUDIO_DSP
    Result FinishDspUpdate(IpcContext& ctx, bool auto_buf, std::span<const u8> dsp_out) {
        bool is_started = false;
        {
            std::lock_guard lock(mixer_->Mutex());
            is_started = pace_->started;
        }
        if (is_started) {
            audio::StereoFrame frame{};
            const Result render_r = dsp_->RenderFrame(frame);
            if (render_r.IsFailure() && std::has_single_bit(++dsp_failed_frames_)) {
                char msg[96];
                std::snprintf(msg, sizeof(msg), "[audren] DSP frame incomplete err=0x%x (%u so far)",
                              render_r.raw, dsp_failed_frames_);
                ctx.kernel.AppendLog(msg);
            }
            // AudioRendererDsp always renders 240 frames at 48 kHz (OutputRate).
            mixer_->OnRendererProduced(*pace_, frame.data(),
                                       audio::FrameSamples, kOutputSampleRate,
                                       resample_phase_, resample_prev_l_, resample_prev_r_,
                                       services_);
            elapsed_frames_++;
            ConsumeFrameAndPaceEvent(cfg_.sample_count);
        }
        if (auto_buf) {
            ctx.WriteOutAutoBuffer(dsp_out.data(), dsp_out.size(), 0);
        } else {
            ctx.WriteOutBuffer(dsp_out.data(), dsp_out.size(), 0);
        }
        return svc_result::kSuccess;
    }

    void LogRejectedUpdate(IpcContext& ctx, std::span<const u8> input, Result result) const {
        UpdateDataHeaderRaw h{};
        std::memcpy(&h, input.data(), sizeof(h));
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[audren] DSP update failed rev=0x%08x err=0x%x (%u so far) in=%zu hdr(tot=%u beh=%u mp=%u vr=%u v=%u eff=%u mix=%u sink=%u perf=%u spl=%u)",
                      cfg_.revision, result.raw, dsp_rejected_updates_, input.size(), h.total_size,
                      h.behaviour_size, h.memory_pools_size, h.voice_resources_size, h.voices_size,
                      h.effects_size, h.mixes_size, h.sinks_size, h.perf_buffer_size, h.splitter_size);
        ctx.kernel.AppendLog(msg);
    }
#endif

    void ConsumeFrameAndPaceEvent(u32 rendered_frames) {
        std::lock_guard lock(mixer_->Mutex());
        pace_->credit_frames = std::max(0.0, pace_->credit_frames - static_cast<f64>(rendered_frames));
        if (pace_->system_event.writable) {
            if (pace_->credit_frames >= static_cast<f64>(pace_->sample_count)) {
                pace_->system_event.writable->Signal();
            } else {
                pace_->system_event.writable->Clear();
            }
        }
    }

    HorizonServices& services_;
    std::shared_ptr<AudioSessionMixer> mixer_;
    AudioRendererConfigRaw cfg_{};
    std::shared_ptr<AudioRendererPaceState> pace_;
    i32 rendering_time_limit_ = 100;
    u64 elapsed_frames_ = 0;
    f64 resample_phase_ = 0.0;
    f32 resample_prev_l_ = 0.0f;
    f32 resample_prev_r_ = 0.0f;
    std::vector<VoicePlaybackState> voice_states_;
#ifdef WASMNX_HAS_AUDIO_DSP
    bool dsp_init_attempted_ = false;
    bool dsp_in_use_ = false;  // the DSP has accepted an update from this game
    u32 dsp_rejected_updates_ = 0;
    u32 dsp_failed_frames_ = 0;
    std::unique_ptr<audio::AudioRendererDsp> dsp_;
#endif
};

// ============================================================================
// audout:u (IAudioOutManager / IAudioOut)
// ============================================================================
class AudioOutService final : public IService {
public:
    AudioOutService(HorizonServices& services,
                    std::shared_ptr<AudioSessionMixer> mixer,
                    u32 sample_rate,
                    u32 channels)
        : services_(services),
          mixer_(std::move(mixer)),
          sample_rate_(sample_rate ? sample_rate : 48000),
          channels_(channels ? channels : 2),
          queue_(std::make_shared<AudioOutQueueState>()) {
        queue_->release_event = KEventPair::Create(false);
        queue_->sample_rate = sample_rate_;
        services_.AudioRing().SetSampleRate(kOutputSampleRate);
        mixer_->RegisterOut(queue_);
    }

    const char* Name() const override { return "IAudioOut"; }

    Result HandleCommand(IpcContext& ctx) override {
        std::lock_guard lock(mixer_->Mutex());
        switch (ctx.req.command_id) {
            case 0:  // GetAudioOutState (0 = Started, 1 = Stopped)
                ctx.resp.Push<u32>(queue_->started ? 0u : 1u);
                return svc_result::kSuccess;
            case 1:  // Start
                queue_->started = true;
                queue_->credit_frames = std::min<f64>(
                    static_cast<f64>(queue_->sample_rate) * 0.05,
                    std::max(queue_->credit_frames, 800.0));
                if (!queue_->pending.empty()) {
                    DrainAudioOutPendingToStaged(*queue_);
                }
                return svc_result::kSuccess;
            case 2:  // Stop
                queue_->started = false;
                queue_->staged_48k.Clear();
                if (!queue_->pending.empty()) {
                    for (const auto& b : queue_->pending) {
                        queue_->released_tags.push_back(b.tag);
                    }
                    queue_->pending.clear();
                    if (queue_->release_event.writable) {
                        queue_->release_event.writable->Signal();
                    }
                }
                return svc_result::kSuccess;
            case 3:  // AppendAudioOutBuffer
            case 7: {  // AppendAudioOutBufferAuto
                const u64 tag = ctx.req.ReadArgOr<u64>(0, 0);
                std::vector<u8> buf_desc = (ctx.req.command_id == 7) ? ctx.ReadInAutoBuffer(0) : ctx.ReadInBuffer(0);
                u32 frames = 0;
                std::vector<f32> stereo;
                if (buf_desc.size() >= 0x20) {
                    u64 data_addr = 0, buf_cap = 0, data_size = 0, data_offset = 0;
                    std::memcpy(&data_addr, buf_desc.data() + 0x08, 8);
                    std::memcpy(&buf_cap, buf_desc.data() + 0x10, 8);
                    std::memcpy(&data_size, buf_desc.data() + 0x18, 8);
                    if (buf_desc.size() >= 0x28) {
                        std::memcpy(&data_offset, buf_desc.data() + 0x20, 8);
                    }
                    // Horizon's audout ignores AudioUserBuffer.DataOffset (matches Ryujinx & Eden);
                    // data_addr points directly to the PCM samples.
                    const u64 src_addr = data_addr;
                    i32 peak_pcm = 0;
                    if (data_addr != 0 && data_size >= 4 && data_size <= 512 * 1024) {
                        std::vector<i16> pcm(data_size / 2);
                        if (ctx.memory.ReadBytes(src_addr, pcm.data(), pcm.size() * 2)) {
                            const u32 ch = std::max(1u, channels_);
                            frames = static_cast<u32>(pcm.size() / ch);
                            if (frames > 0) {
                                const f32 scale = volume_ * (1.0f / 32768.0f);
                                stereo.resize(static_cast<std::size_t>(frames) * 2);
                                if (ch == 2) {
                                    for (u32 i = 0; i < frames; ++i) {
                                        peak_pcm = std::max(peak_pcm, std::max(std::abs(static_cast<i32>(pcm[i * 2 + 0])), std::abs(static_cast<i32>(pcm[i * 2 + 1]))));
                                        stereo[i * 2 + 0] = static_cast<f32>(pcm[i * 2 + 0]) * scale;
                                        stereo[i * 2 + 1] = static_cast<f32>(pcm[i * 2 + 1]) * scale;
                                    }
                                } else if (ch == 6) {
                                    // 5.1 downmix: FL, FR, C, LFE, RL, RR
                                    for (u32 i = 0; i < frames; ++i) {
                                        for (u32 c_i = 0; c_i < 6; ++c_i) {
                                            peak_pcm = std::max(peak_pcm, std::abs(static_cast<i32>(pcm[i * 6 + c_i])));
                                        }
                                        const f32 fl = static_cast<f32>(pcm[i * 6 + 0]);
                                        const f32 fr = static_cast<f32>(pcm[i * 6 + 1]);
                                        const f32 c  = static_cast<f32>(pcm[i * 6 + 2]) * 0.7071f;
                                        const f32 rl = static_cast<f32>(pcm[i * 6 + 4]) * 0.7071f;
                                        const f32 rr = static_cast<f32>(pcm[i * 6 + 5]) * 0.7071f;
                                        stereo[i * 2 + 0] = std::clamp((fl + c + rl) * scale, -1.0f, 1.0f);
                                        stereo[i * 2 + 1] = std::clamp((fr + c + rr) * scale, -1.0f, 1.0f);
                                    }
                                } else {
                                    for (u32 i = 0; i < frames; ++i) {
                                        peak_pcm = std::max(peak_pcm, std::abs(static_cast<i32>(pcm[i * ch])));
                                        const f32 s = static_cast<f32>(pcm[i * ch]) * scale;
                                        stereo[i * 2 + 0] = s;
                                        stereo[i * 2 + 1] = s;
                                    }
                                }
                            }
                        }
                    }
                    if (ctx.kernel.TraceIpcEnabled() &&
                        (trace_bufs_logged_ < 4 || (peak_pcm > 0 && trace_nonzero_logged_ < 4))) {
                        ++trace_bufs_logged_;
                        if (peak_pcm > 0) ++trace_nonzero_logged_;
                        char logbuf[192];
                        std::snprintf(logbuf, sizeof(logbuf),
                                      "[audout] buf#%u desc=%zuB addr=0x%llx cap=0x%llx sz=0x%llx off=0x%llx ch=%u frames=%u peak=%d",
                                      trace_bufs_logged_, buf_desc.size(),
                                      static_cast<unsigned long long>(data_addr),
                                      static_cast<unsigned long long>(buf_cap),
                                      static_cast<unsigned long long>(data_size),
                                      static_cast<unsigned long long>(data_offset),
                                      channels_, frames, peak_pcm);
                        ctx.kernel.AppendLog(logbuf);
                    }
                }
                queue_->pending.push_back(PendingAudioOutBuffer{tag, frames, 0u, std::move(stereo)});
                if (queue_->started && queue_->credit_frames >= 1.0) {
                    DrainAudioOutPendingToStaged(*queue_);
                }
                return svc_result::kSuccess;
            }
            case 4:  // RegisterBufferEvent -> CopyHandle
                return ctx.PushCopyHandle(queue_->release_event.readable);
            case 5:  // GetReleasedAudioOutBuffers
            case 8: {  // GetReleasedAudioOutBuffersAuto
                const u64 out_bytes = (ctx.req.command_id == 8)
                    ? ctx.OutAutoBufferSize(0)
                    : ctx.OutBufferSize(0);
                const u32 max_tags = static_cast<u32>(out_bytes / sizeof(u64));
                const u32 count = std::min<u32>(static_cast<u32>(queue_->released_tags.size()), max_tags);
                if (count > 0) {
                    if (ctx.req.command_id == 8) {
                        ctx.WriteOutAutoBuffer(queue_->released_tags.data(), count * sizeof(u64), 0);
                    } else {
                        ctx.WriteOutBuffer(queue_->released_tags.data(), count * sizeof(u64), 0);
                    }
                    queue_->released_tags.erase(
                        queue_->released_tags.begin(),
                        queue_->released_tags.begin() + static_cast<std::ptrdiff_t>(count));
                } else if (out_bytes >= sizeof(u64)) {
                    // nnsdk's nn::audio::GetReleasedAudioOutBuffer reads out_audio_buffer[0]
                    // without clearing its stack slot first; always write 0 when none released.
                    const u64 zero = 0;
                    if (ctx.req.command_id == 8) {
                        ctx.WriteOutAutoBuffer(&zero, sizeof(zero), 0);
                    } else {
                        ctx.WriteOutBuffer(&zero, sizeof(zero), 0);
                    }
                }
                if (queue_->released_tags.empty() && queue_->release_event.readable) {
                    queue_->release_event.readable->Clear();
                }
                ctx.resp.Push<u32>(count);
                return svc_result::kSuccess;
            }
            case 6: {  // ContainsAudioOutBuffer
                const u64 tag = ctx.req.ReadArgOr<u64>(0, 0);
                u32 found = 0;
                for (const auto& b : queue_->pending) {
                    if (b.tag == tag) { found = 1; break; }
                }
                if (!found) {
                    for (u64 t : queue_->released_tags) {
                        if (t == tag) { found = 1; break; }
                    }
                }
                ctx.resp.Push<u32>(found);
                return svc_result::kSuccess;
            }
            case 9: {  // GetAudioOutBufferCount
                ctx.resp.Push<u32>(static_cast<u32>(queue_->pending.size()));
                return svc_result::kSuccess;
            }
            case 10: {  // GetAudioOutPlayedSampleCount
                ctx.resp.Push<u64>(queue_->played_frames);
                return svc_result::kSuccess;
            }
            case 11: {  // FlushAudioOutBuffers -> out bool flushed
                const bool flushed = queue_->started && !queue_->pending.empty();
                if (flushed) {
                    for (const auto& b : queue_->pending) {
                        queue_->released_tags.push_back(b.tag);
                    }
                    queue_->pending.clear();
                    if (queue_->release_event.writable) {
                        queue_->release_event.writable->Signal();
                    }
                }
                ctx.resp.Push<u8>(flushed ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 12:  // SetAudioOutVolume
                volume_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                return svc_result::kSuccess;
            case 13:  // GetAudioOutVolume
                ctx.resp.Push<f32>(volume_);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AudioSessionMixer> mixer_;
    u32 sample_rate_ = 48000;
    u32 channels_ = 2;
    f32 volume_ = 1.0f;
    u32 trace_bufs_logged_ = 0;
    u32 trace_nonzero_logged_ = 0;
    std::shared_ptr<AudioOutQueueState> queue_;
};

class AudioOutManagerService final : public IService {
public:
    AudioOutManagerService(HorizonServices& services, std::shared_ptr<AudioSessionMixer> mixer)
        : services_(services), mixer_(std::move(mixer)) {}
    const char* Name() const override { return "audout:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // ListAudioOuts
            case 2: {  // ListAudioOutsAuto
                char name[0x100] = "AudioStereoJackOutput";
                if (ctx.req.command_id == 2) {
                    ctx.WriteOutAutoBuffer(name, sizeof(name), 0);
                } else {
                    ctx.WriteOutBuffer(name, sizeof(name), 0);
                }
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            case 1:    // OpenAudioOut
            case 3: {  // OpenAudioOutAuto
                const u32 req_sr = ctx.req.ReadArgOr<u32>(0, 48000);
                const u16 req_ch = ctx.req.ReadArgOr<u16>(4, 2);
                const u32 sr = req_sr ? req_sr : 48000;
                const u32 ch = req_ch ? req_ch : 2;
                char name[0x100] = "AudioStereoJackOutput";
                if (ctx.req.command_id == 3) {
                    ctx.WriteOutAutoBuffer(name, sizeof(name), 0);
                } else {
                    ctx.WriteOutBuffer(name, sizeof(name), 0);
                }
                ctx.resp.Push<u32>(sr);
                ctx.resp.Push<u32>(ch);
                ctx.resp.Push<u32>(2);  // PcmInt16
                ctx.resp.Push<u32>(1);  // Stopped
                return ctx.PushInterface(std::make_shared<AudioOutService>(services_, mixer_, sr, ch));
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AudioSessionMixer> mixer_;
};

// ============================================================================
// audren:u (IAudioRendererManager)
// ============================================================================
class AudioRendererManagerService final : public IService {
public:
    AudioRendererManagerService(HorizonServices& services, std::shared_ptr<AudioSessionMixer> mixer)
        : services_(services), mixer_(std::move(mixer)) {}
    const char* Name() const override { return "audren:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // OpenAudioRenderer
            case 3: {  // OpenAudioRendererForManualExecution
                AudioRendererConfigRaw cfg{};
                std::size_t copy_sz = std::min(ctx.req.raw_data.size(), sizeof(cfg));
                if (copy_sz > 0) {
                    std::memcpy(&cfg, ctx.req.raw_data.data(), copy_sz);
                }
                return ctx.PushInterface(std::make_shared<AudioRendererService>(services_, mixer_, cfg));
            }
            case 1: {  // GetAudioRendererWorkBufferSize -> i64
                AudioRendererConfigRaw cfg{};
                std::size_t copy_sz = std::min(ctx.req.raw_data.size(), sizeof(cfg));
                if (copy_sz > 0) {
                    std::memcpy(&cfg, ctx.req.raw_data.data(), copy_sz);
                }
                u64 sz = 0x10000ULL +
                         static_cast<u64>(cfg.voice_count) * 0x1000ULL +
                         static_cast<u64>(cfg.mix_buffer_count) * 0x800ULL +
                         static_cast<u64>(cfg.effect_count) * 0x1000ULL;
                sz = (sz + 0xFFFULL) & ~0xFFFULL;
                ctx.resp.Push<i64>(static_cast<i64>(sz));
                return svc_result::kSuccess;
            }
            case 2:  // GetAudioDeviceService
            case 4:  // GetAudioDeviceServiceWithRevisionInfo
                return ctx.PushInterface(std::make_shared<AudioDeviceService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AudioSessionMixer> mixer_;
};

}  // namespace

void RegisterAudrenServices(HorizonKernel& kernel, HorizonServices& services) {
    auto mixer = std::make_shared<AudioSessionMixer>();
    HorizonServices* svc_ptr = &services;
    services.AddVsyncHook([mixer, svc_ptr]() {
        mixer->Tick(*svc_ptr);
    });
    kernel.RegisterService("audren:u", [&services, mixer]() {
        return std::make_shared<AudioRendererManagerService>(services, mixer);
    });
    kernel.RegisterService("audout:u", [&services, mixer]() {
        return std::make_shared<AudioOutManagerService>(services, mixer);
    });
}

}  // namespace wasmnx::runtime
