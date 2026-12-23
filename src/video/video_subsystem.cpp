#include "video/video_subsystem.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace wasmnx::video {

namespace {

constexpr u32 kNvHostCustomMagic = 0x00u;
constexpr u32 kNvHostMagic       = 0x48u;
constexpr u32 kNvGpuMagic        = 0x47u;

struct SubmitHeader {
    u32 cmdbufs_count = 0;
    u32 relocs_count = 0;
    u32 syncpt_incrs_count = 0;
    u32 fences_count = 0;
};
static_assert(sizeof(SubmitHeader) == 16);

struct SubmitCmdBuf {
    i32 mem = 0;
    u32 offset = 0;
    u32 words_count = 0;
};
static_assert(sizeof(SubmitCmdBuf) == 12);

struct SubmitReloc {
    i32 cmdbuf_mem = 0;
    u32 cmdbuf_offset = 0;
    i32 target = 0;
    u32 target_offset = 0;
};
static_assert(sizeof(SubmitReloc) == 16);

struct SubmitSyncptIncr {
    u32 id = 0;
    u32 incrs = 0;
    u32 reserved1 = 0;
    u32 reserved2 = 0;
    u32 reserved3 = 0;
};
static_assert(sizeof(SubmitSyncptIncr) == 20);

#pragma pack(push, 1)
struct MapCmdBufHeader {
    i32 num_entries = 0;
    i32 data_address = 0;
    u8 attach_host_ch_das = 0;
    u8 pad1 = 0;
    u16 pad2 = 0;
};
#pragma pack(pop)
static_assert(sizeof(MapCmdBufHeader) == 12);

struct MapCmdBufEntry {
    i32 map_handle = 0;
    i32 map_address = 0;
};
static_assert(sizeof(MapCmdBufEntry) == 8);

struct GetParamArgs {
    u32 parameter = 0;
    u32 value = 0;
};
static_assert(sizeof(GetParamArgs) == 8);

struct NvFenceArgs {
    u32 id = 0;
    u32 value = 0;
};
static_assert(sizeof(NvFenceArgs) == 8);

struct SyncptWaitArgs {
    NvFenceArgs fence{};
    i32 timeout = 0;
};
static_assert(sizeof(SyncptWaitArgs) == 12);

struct SyncptWaitExArgs {
    SyncptWaitArgs input{};
    u32 value = 0;
};
static_assert(sizeof(SyncptWaitExArgs) == 16);

std::string HexU64(u64 val) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(val));
    return buf;
}

}  // namespace

VideoSubsystem::VideoSubsystem()
    : mapper_(),
      nvmap_(mapper_),
      host1x_(),
      nvdec_(mapper_, [this](VideoDecodeJob&& j) { OnDecodeJob(std::move(j)); }),
      vic_(mapper_, [this](VicBlitJob&& j) { OnVicBlitJob(std::move(j)); }) {
    host1x_.RegisterEngine(Host1xClassId::Nvdec, &nvdec_);
    host1x_.RegisterEngine(Host1xClassId::Vic, &vic_);
}

VideoSubsystem::VideoSubsystem(DeviceMemoryMapper::GuestReadFn read_fn,
                               DeviceMemoryMapper::GuestWriteFn write_fn)
    : VideoSubsystem() {
    SetGuestMemoryCallbacks(std::move(read_fn), std::move(write_fn));
}

void VideoSubsystem::SetGuestMemoryCallbacks(DeviceMemoryMapper::GuestReadFn read_fn,
                                             DeviceMemoryMapper::GuestWriteFn write_fn) {
    mapper_.SetGuestCallbacks(std::move(read_fn), std::move(write_fn));
}

void VideoSubsystem::SetFindNvnTextureCallback(FindNvnTextureFn fn) {
    find_nvn_texture_ = std::move(fn);
}

bool VideoSubsystem::HandlesDevicePath(std::string_view device_path) {
    return device_path == "/dev/nvmap" ||
           device_path == "/dev/nvhost-nvdec" ||
           device_path == "/dev/nvhost-vic" ||
           device_path == "/dev/nvhost-ctrl";
}

u32 VideoSubsystem::HandleIoctl(std::string_view device_path,
                                u32 ioctl_cmd,
                                u8* args, std::size_t args_size,
                                std::span<const u8> inline_in,
                                std::span<u8> /*inline_out*/) {
    if (device_path == "/dev/nvmap") {
        return nvmap_.HandleIoctl(ioctl_cmd, args, args_size);
    }
    if (device_path == "/dev/nvhost-nvdec" || device_path == "/dev/nvhost-vic") {
        return HandleChannelIoctl(device_path, ioctl_cmd, args, args_size, inline_in);
    }
    if (device_path == "/dev/nvhost-ctrl") {
        return HandleCtrlIoctl(ioctl_cmd, args, args_size);
    }
    return kNvResultSuccess;
}

u32 VideoSubsystem::HandleChannelIoctl(std::string_view device_path,
                                       u32 ioctl_cmd,
                                       u8* args, std::size_t args_size,
                                       std::span<const u8> inline_in) {
    const u32 type = (ioctl_cmd >> 8) & 0xFFu;
    const u32 nr = ioctl_cmd & 0xFFu;

    if (type == kNvHostCustomMagic) {
        switch (nr) {
            case 0x01:  // NVHOST_IOCTL_CHANNEL_SUBMIT
            case 0x0B:  // NVHOST_IOCTL_CHANNEL_SUBMIT_EXT
                return HandleChannelSubmit(args, args_size, inline_in);
            case 0x02: {  // NVHOST_IOCTL_CHANNEL_GET_SYNCPOINT
                if (args_size < sizeof(GetParamArgs)) return kNvResultInvalidSize;
                GetParamArgs a{};
                std::memcpy(&a, args, sizeof(a));
                const u32 base_slot = (device_path == "/dev/nvhost-vic") ? 16u : 0u;
                a.value = host1x_.GetOrAllocateModuleSyncpoint(base_slot + (a.parameter & 0xFu));
                std::memcpy(args, &a, sizeof(a));
                return kNvResultSuccess;
            }
            case 0x03: {  // NVHOST_IOCTL_CHANNEL_GET_WAITBASE
                if (args_size < sizeof(GetParamArgs)) return kNvResultInvalidSize;
                GetParamArgs a{};
                std::memcpy(&a, args, sizeof(a));
                a.value = 0;
                std::memcpy(args, &a, sizeof(a));
                return kNvResultSuccess;
            }
            case 0x07:  // SET_SUBMIT_TIMEOUT
                return kNvResultSuccess;
            case 0x09:  // MAP_CMD_BUFFER
                return HandleMapCommandBuffer(args, args_size, false);
            case 0x0A:  // UNMAP_CMD_BUFFER
                return HandleMapCommandBuffer(args, args_size, true);
            default:
                return kNvResultSuccess;
        }
    }

    if (type == kNvHostMagic || type == kNvGpuMagic) {
        // SET_NVMAP_FD (0x01), SET_TIMEOUT (0x03), ALLOC_OBJ_CTX (0x09),
        // SET_ERROR_NOTIFIER (0x0C), SET_PRIORITY (0x0D), SET_TIMESLICE (0x1D), etc.
        return kNvResultSuccess;
    }

    return kNvResultSuccess;
}

u32 VideoSubsystem::HandleChannelSubmit(u8* args, std::size_t args_size, std::span<const u8> inline_in) {
    if (!args || args_size < sizeof(SubmitHeader)) {
        return kNvResultInvalidSize;
    }

    SubmitHeader hdr{};
    std::memcpy(&hdr, args, sizeof(hdr));

    // Guard against bogus counts
    if (hdr.cmdbufs_count > 1024u || hdr.relocs_count > 4096u ||
        hdr.syncpt_incrs_count > 256u || hdr.fences_count > 256u) {
        return kNvResultInvalidValue;
    }

    const std::size_t cmdbufs_bytes = static_cast<std::size_t>(hdr.cmdbufs_count) * sizeof(SubmitCmdBuf);
    const std::size_t relocs_bytes = static_cast<std::size_t>(hdr.relocs_count) * sizeof(SubmitReloc);
    const std::size_t shifts_bytes = static_cast<std::size_t>(hdr.relocs_count) * sizeof(u32);
    const std::size_t incrs_bytes = static_cast<std::size_t>(hdr.syncpt_incrs_count) * sizeof(SubmitSyncptIncr);
    const std::size_t fences_bytes = static_cast<std::size_t>(hdr.fences_count) * sizeof(u32);
    const std::size_t payload_bytes = cmdbufs_bytes + relocs_bytes + shifts_bytes + incrs_bytes + fences_bytes;

    const u8* payload_base = nullptr;
    u8* fences_out = nullptr;
    if (sizeof(SubmitHeader) + payload_bytes <= args_size) {
        payload_base = args + sizeof(SubmitHeader);
        fences_out = args + sizeof(SubmitHeader) + cmdbufs_bytes + relocs_bytes + shifts_bytes + incrs_bytes;
    } else if (inline_in.size() >= payload_bytes) {
        payload_base = inline_in.data();
    } else {
        return kNvResultInvalidSize;
    }

    std::size_t off = 0;
    std::vector<SubmitCmdBuf> cmdbufs(hdr.cmdbufs_count);
    if (cmdbufs_bytes > 0) {
        std::memcpy(cmdbufs.data(), payload_base + off, cmdbufs_bytes);
        off += cmdbufs_bytes;
    }

    std::vector<SubmitReloc> relocs(hdr.relocs_count);
    if (relocs_bytes > 0) {
        std::memcpy(relocs.data(), payload_base + off, relocs_bytes);
        off += relocs_bytes;
    }

    std::vector<u32> reloc_shifts(hdr.relocs_count);
    if (shifts_bytes > 0) {
        std::memcpy(reloc_shifts.data(), payload_base + off, shifts_bytes);
        off += shifts_bytes;
    }

    std::vector<SubmitSyncptIncr> syncpt_incrs(hdr.syncpt_incrs_count);
    if (incrs_bytes > 0) {
        std::memcpy(syncpt_incrs.data(), payload_base + off, incrs_bytes);
        off += incrs_bytes;
    }

    // Reserve fence thresholds upfront (matches Tegra nvhost ABI & Ryujinx)
    std::vector<u32> thresholds(hdr.fences_count, 0);
    for (u32 i = 0; i < hdr.syncpt_incrs_count; ++i) {
        const u32 thresh = host1x_.IncrementSyncptMax(syncpt_incrs[i].id, syncpt_incrs[i].incrs);
        if (i < thresholds.size()) {
            thresholds[i] = thresh;
        }
    }
    if (fences_out && fences_bytes > 0) {
        std::memcpy(fences_out, thresholds.data(), fences_bytes);
    }

    // Execute each gather command buffer (applying any explicit nvhost relocs on our local copy)
    for (const auto& cb : cmdbufs) {
        if (cb.words_count == 0 || cb.words_count > (1u << 20)) continue;
        VAddr cb_va = 0;
        if (!nvmap_.ResolveHandleOffset(cb.mem, cb.offset, cb_va)) {
            if (cb.mem == 0 && cb.offset != 0) {
                cb_va = mapper_.ResolveIovaToGuestVa(cb.offset);
            } else {
                continue;
            }
        }

        std::vector<u32> words(cb.words_count);
        if (!mapper_.ReadDeviceBytes(cb_va, words.data(), words.size() * sizeof(u32))) {
            continue;
        }

        // Apply any relocations targeting this command buffer slice
        for (std::size_t r = 0; r < relocs.size(); ++r) {
            const auto& rel = relocs[r];
            if (rel.cmdbuf_mem == cb.mem &&
                rel.cmdbuf_offset >= cb.offset &&
                rel.cmdbuf_offset + 4u <= cb.offset + cb.words_count * 4u) {
                const u32 target_iova = nvmap_.EnsureMappedIova(rel.target);
                if (target_iova != 0) {
                    const u32 shift = reloc_shifts[r] & 31u;
                    const u64 addr = static_cast<u64>(target_iova) + rel.target_offset;
                    const std::size_t widx = (rel.cmdbuf_offset - cb.offset) / 4u;
                    words[widx] = static_cast<u32>(addr >> shift);
                }
            }
        }

        host1x_.ParseAndExecuteGathers(words);
    }

    // Advance syncpoints for this submission (commands ran synchronously; WebCodecs drains on SVC exit)
    for (const auto& incr : syncpt_incrs) {
        host1x_.AdvanceMinToMax(incr.id);
    }

    return kNvResultSuccess;
}

u32 VideoSubsystem::HandleMapCommandBuffer(u8* args, std::size_t args_size, bool unmap) {
    if (!args || args_size < sizeof(MapCmdBufHeader)) {
        return kNvResultInvalidSize;
    }
    MapCmdBufHeader hdr{};
    std::memcpy(&hdr, args, sizeof(hdr));
    if (hdr.num_entries < 0) return kNvResultInvalidValue;

    const std::size_t count = static_cast<std::size_t>(hdr.num_entries);
    if (sizeof(MapCmdBufHeader) + count * sizeof(MapCmdBufEntry) > args_size) {
        return kNvResultInvalidSize;
    }

    u8* entry_ptr = args + sizeof(MapCmdBufHeader);
    for (std::size_t i = 0; i < count; ++i) {
        MapCmdBufEntry e{};
        std::memcpy(&e, entry_ptr + i * sizeof(MapCmdBufEntry), sizeof(e));
        if (!unmap) {
            const u32 iova = nvmap_.EnsureMappedIova(e.map_handle);
            if (iova == 0) {
                return kNvResultInvalidValue;
            }
            e.map_address = static_cast<i32>(iova);
            std::memcpy(entry_ptr + i * sizeof(MapCmdBufEntry), &e, sizeof(e));
        }
    }
    return kNvResultSuccess;
}

u32 VideoSubsystem::HandleCtrlIoctl(u32 ioctl_cmd, u8* args, std::size_t args_size) {
    const u32 type = (ioctl_cmd >> 8) & 0xFFu;
    const u32 nr = ioctl_cmd & 0xFFu;
    if (type != kNvHostCustomMagic) {
        return kNvResultSuccess;
    }

    switch (nr) {
        case 0x14: {  // SYNCPT_READ
            if (args_size < sizeof(NvFenceArgs)) return kNvResultInvalidSize;
            NvFenceArgs a{};
            std::memcpy(&a, args, sizeof(a));
            a.value = host1x_.SyncptRead(a.id);
            std::memcpy(args, &a, sizeof(a));
            return kNvResultSuccess;
        }
        case 0x15: {  // SYNCPT_INCR
            if (args_size < sizeof(u32)) return kNvResultInvalidSize;
            u32 id = 0;
            std::memcpy(&id, args, sizeof(id));
            host1x_.IncrementSyncpt(id, 1);
            return kNvResultSuccess;
        }
        case 0x16: {  // SYNCPT_WAIT
            if (args_size < sizeof(SyncptWaitArgs)) return kNvResultInvalidSize;
            SyncptWaitArgs a{};
            std::memcpy(&a, args, sizeof(a));
            u32 cur = 0;
            host1x_.SyncptWait(a.fence.id, a.fence.value, cur);
            return kNvResultSuccess;
        }
        case 0x19:    // SYNCPT_WAITEX
        case 0x1D:    // EVENT_WAIT
        case 0x1E: {  // EVENT_WAIT_ASYNC
            if (args_size < sizeof(SyncptWaitExArgs)) return kNvResultInvalidSize;
            SyncptWaitExArgs a{};
            std::memcpy(&a, args, sizeof(a));
            u32 cur = 0;
            host1x_.SyncptWait(a.input.fence.id, a.input.fence.value, cur);
            a.value = cur;
            std::memcpy(args, &a, sizeof(a));
            return kNvResultSuccess;
        }
        case 0x1A: {  // SYNCPT_READ_MAX
            if (args_size < sizeof(NvFenceArgs)) return kNvResultInvalidSize;
            NvFenceArgs a{};
            std::memcpy(&a, args, sizeof(a));
            a.value = host1x_.SyncptReadMax(a.id);
            std::memcpy(args, &a, sizeof(a));
            return kNvResultSuccess;
        }
        default:
            return kNvResultSuccess;
    }
}

void VideoSubsystem::OnDecodeJob(VideoDecodeJob&& job) {
    VideoJob wrapper{};
    wrapper.kind = VideoJobKind::Decode;
    wrapper.decode = std::move(job);
    std::lock_guard lock(jobs_mutex_);
    pending_jobs_.push_back(std::move(wrapper));
}

void VideoSubsystem::OnVicBlitJob(VicBlitJob&& job) {
    const bool is_nv12 = (job.dst_pixel_format == static_cast<u32>(VicPixelFormat::Y8___U8V8_N420) ||
                          job.dst_pixel_format == static_cast<u32>(VicPixelFormat::Y8___V8U8_N420));
    if (!is_nv12 && find_nvn_texture_ && job.dst_luma_va != 0) {
        job.dst_tex_id = find_nvn_texture_(job.dst_luma_va);
    }
    VideoJob wrapper{};
    wrapper.kind = VideoJobKind::VicBlit;
    wrapper.vic_blit = std::move(job);
    std::lock_guard lock(jobs_mutex_);
    pending_jobs_.push_back(std::move(wrapper));
}

u32 VideoSubsystem::PendingJobCount() const {
    std::lock_guard lock(jobs_mutex_);
    return static_cast<u32>(pending_jobs_.size());
}

bool VideoSubsystem::PopNextJob(VideoJob& out) {
    std::lock_guard lock(jobs_mutex_);
    if (pending_jobs_.empty()) {
        out = {};
        return false;
    }
    out = std::move(pending_jobs_.front());
    pending_jobs_.pop_front();
    return true;
}

void VideoSubsystem::ClearPendingJobs() {
    std::lock_guard lock(jobs_mutex_);
    pending_jobs_.clear();
}

std::string VideoSubsystem::SerializeJobToJson(const VideoJob& job) {
    if (job.kind == VideoJobKind::Decode) {
        const auto& d = job.decode;
        const char* codec_name = (d.codec == VideoCodec::H264) ? "h264"
                               : (d.codec == VideoCodec::Vp8)  ? "vp8"
                               : (d.codec == VideoCodec::Vp9)  ? "vp9"
                                                               : "unknown";
        const u64 data_ptr = d.bitstream.empty()
                                 ? 0ULL
                                 : static_cast<u64>(reinterpret_cast<uintptr_t>(d.bitstream.data()));
        std::string s;
        s.reserve(352);
        s += "{\"kind\":\"decode\"";
        s += ",\"codec\":\""; s += codec_name; s += "\"";
        s += ",\"codec_str\":\""; s += d.codec_str; s += "\"";
        s += ",\"is_keyframe\":"; s += (d.is_keyframe ? "true" : "false");
        s += ",\"is_hidden\":"; s += (d.is_hidden ? "true" : "false");
        s += ",\"reorder_frames\":"; s += std::to_string(d.reorder_frames);
        s += ",\"surface_key\":\""; s += HexU64(d.surface_key); s += "\"";
        s += ",\"luma_va\":\""; s += HexU64(d.luma_va); s += "\"";
        s += ",\"chroma_va\":\""; s += HexU64(d.chroma_va); s += "\"";
        s += ",\"width\":"; s += std::to_string(d.width);
        s += ",\"height\":"; s += std::to_string(d.height);
        s += ",\"output_surface_index\":"; s += std::to_string(d.output_surface_index);
        s += ",\"frame_index\":"; s += std::to_string(d.frame_index);
        s += ",\"data_ptr\":"; s += std::to_string(data_ptr);
        s += ",\"data_size\":"; s += std::to_string(d.bitstream.size());
        s += "}";
        return s;
    }

    if (job.kind == VideoJobKind::VicBlit) {
        const auto& v = job.vic_blit;
        std::string s;
        s.reserve(384);
        s += "{\"kind\":\"vic_blit\"";
        s += ",\"surface_key\":\""; s += HexU64(v.src_surface_key); s += "\"";
        s += ",\"src_luma_va\":\""; s += HexU64(v.src_luma_va); s += "\"";
        s += ",\"src_chroma_va\":\""; s += HexU64(v.src_chroma_va); s += "\"";
        s += ",\"src_width\":"; s += std::to_string(v.src_width);
        s += ",\"src_height\":"; s += std::to_string(v.src_height);
        s += ",\"crop_x\":"; s += std::to_string(v.crop_x);
        s += ",\"crop_y\":"; s += std::to_string(v.crop_y);
        s += ",\"crop_w\":"; s += std::to_string(v.crop_w);
        s += ",\"crop_h\":"; s += std::to_string(v.crop_h);
        s += ",\"dst_tex_id\":"; s += std::to_string(v.dst_tex_id);
        s += ",\"dst_va\":\""; s += HexU64(v.dst_luma_va); s += "\"";
        s += ",\"dst_chroma_va\":\""; s += HexU64(v.dst_chroma_va); s += "\"";
        s += ",\"dst_width\":"; s += std::to_string(v.dst_width);
        s += ",\"dst_height\":"; s += std::to_string(v.dst_height);
        s += ",\"dst_stride\":"; s += std::to_string(v.dst_stride);
        s += ",\"dst_chroma_stride\":"; s += std::to_string(v.dst_chroma_stride);
        s += ",\"dst_pixel_format\":"; s += std::to_string(v.dst_pixel_format);
        s += ",\"dst_block_linear\":"; s += (v.dst_block_linear ? "true" : "false");
        s += ",\"dst_gob_height_log2\":"; s += std::to_string(v.dst_gob_height_log2);
        s += "}";
        return s;
    }

    return "{}";
}

}  // namespace wasmnx::video
