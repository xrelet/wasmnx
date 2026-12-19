#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

#include "common/types.hpp"
#include "video/host1x.hpp"
#include "video/nvdec.hpp"
#include "video/nvmap.hpp"
#include "video/vic.hpp"

namespace wasmnx::video {

enum class VideoJobKind : u32 {
    None    = 0,
    Decode  = 1,
    VicBlit = 2,
};

struct VideoJob {
    VideoJobKind kind = VideoJobKind::None;
    VideoDecodeJob decode{};
    VicBlitJob vic_blit{};
};

// Unified NVDEC + VIC + Host1x + nvmap subsystem owned by HorizonServices
class VideoSubsystem {
public:
    using FindNvnTextureFn = std::function<u32(VAddr guest_va)>;

    VideoSubsystem();
    explicit VideoSubsystem(DeviceMemoryMapper::GuestReadFn read_fn,
                            DeviceMemoryMapper::GuestWriteFn write_fn = {});

    void SetGuestMemoryCallbacks(DeviceMemoryMapper::GuestReadFn read_fn,
                                 DeviceMemoryMapper::GuestWriteFn write_fn = {});
    void SetFindNvnTextureCallback(FindNvnTextureFn fn);

    // Component accessors
    DeviceMemoryMapper& Mapper() { return mapper_; }
    const DeviceMemoryMapper& Mapper() const { return mapper_; }
    NvMapManager& NvMap() { return nvmap_; }
    const NvMapManager& NvMap() const { return nvmap_; }
    Host1xDevice& Host1x() { return host1x_; }
    const Host1xDevice& Host1x() const { return host1x_; }
    NvdecDevice& Nvdec() { return nvdec_; }
    VicDevice& Vic() { return vic_; }

    // Returns true if device_path is handled by VideoSubsystem (/dev/nvmap, /dev/nvhost-nvdec,
    // /dev/nvhost-vic, /dev/nvhost-ctrl).
    static bool HandlesDevicePath(std::string_view device_path);

    // Unified nvdrv ioctl entrypoint for video/host1x/nvmap devices. Returns NvResult.
    u32 HandleIoctl(std::string_view device_path,
                    u32 ioctl_cmd,
                    u8* args, std::size_t args_size,
                    std::span<const u8> inline_in = {},
                    std::span<u8> inline_out = {});

    // Ordered pending job queue (exact submission order: NVDEC decode before dependent VIC blit)
    u32 PendingJobCount() const;
    bool PopNextJob(VideoJob& out);
    void ClearPendingJobs();

    // Serialize a popped VideoJob to JSON for the WASM->JS WebCodecs bridge.
    // Note: data_ptr points directly into job.decode.bitstream.data() inside WASM linear memory.
    static std::string SerializeJobToJson(const VideoJob& job);

private:
    u32 HandleChannelIoctl(std::string_view device_path,
                           u32 ioctl_cmd,
                           u8* args, std::size_t args_size,
                           std::span<const u8> inline_in);
    u32 HandleChannelSubmit(u8* args, std::size_t args_size, std::span<const u8> inline_in);
    u32 HandleMapCommandBuffer(u8* args, std::size_t args_size, bool unmap);
    u32 HandleCtrlIoctl(u32 ioctl_cmd, u8* args, std::size_t args_size);

    void OnDecodeJob(VideoDecodeJob&& job);
    void OnVicBlitJob(VicBlitJob&& job);

    DeviceMemoryMapper mapper_;
    NvMapManager nvmap_;
    Host1xDevice host1x_;
    NvdecDevice nvdec_;
    VicDevice vic_;

    FindNvnTextureFn find_nvn_texture_;
    std::deque<VideoJob> pending_jobs_;
    mutable std::mutex jobs_mutex_;
};

}  // namespace wasmnx::video
