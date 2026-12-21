#include "runtime/services/services.hpp"

#include <array>
#include <cstring>
#include <mutex>
#include <vector>

namespace wasmnx::runtime {

namespace {

constexpr u32 kDisplayWidth = 1280;
constexpr u32 kDisplayHeight = 720;

struct ParcelHeader {
    u32 payload_size = 0;
    u32 payload_offset = 0x10;
    u32 objects_size = 0;
    u32 objects_offset = 0x10;
};
static_assert(sizeof(ParcelHeader) == 0x10);

class ParcelReader {
public:
    explicit ParcelReader(const std::vector<u8>& raw) : raw_(raw) {
        if (raw_.size() >= sizeof(ParcelHeader)) {
            std::memcpy(&hdr_, raw_.data(), sizeof(ParcelHeader));
            if (hdr_.payload_offset <= raw_.size()) {
                payload_start_ = hdr_.payload_offset;
                payload_end_ = std::min<std::size_t>(raw_.size(), hdr_.payload_offset + hdr_.payload_size);
                pos_ = payload_start_;
            }
        }
    }

    template <typename T>
    T Read() {
        T v{};
        if (pos_ + sizeof(T) <= payload_end_) {
            std::memcpy(&v, raw_.data() + pos_, sizeof(T));
            pos_ += (sizeof(T) + 3) & ~std::size_t{3};
        }
        return v;
    }

    std::vector<u8> ReadBytes(std::size_t len) {
        std::vector<u8> out;
        if (pos_ + len <= payload_end_) {
            out.assign(raw_.begin() + static_cast<std::ptrdiff_t>(pos_),
                       raw_.begin() + static_cast<std::ptrdiff_t>(pos_ + len));
            pos_ += (len + 3) & ~std::size_t{3};
        }
        return out;
    }

    void SkipInterfaceToken() {
        (void)Read<u32>();  // strict policy
        i32 len = Read<i32>();
        if (len >= 0) {
            std::size_t byte_len = static_cast<std::size_t>(len + 1) * 2;
            std::size_t aligned = (byte_len + 3) & ~std::size_t{3};
            if (pos_ + aligned <= payload_end_) {
                pos_ += aligned;
            }
        }
    }

private:
    const std::vector<u8>& raw_;
    ParcelHeader hdr_{};
    std::size_t payload_start_ = 0;
    std::size_t payload_end_ = 0;
    std::size_t pos_ = 0;
};

class ParcelWriter {
public:
    template <typename T>
    void Write(const T& v) {
        std::size_t start = payload_.size();
        std::size_t aligned = (sizeof(T) + 3) & ~std::size_t{3};
        payload_.resize(start + aligned, 0);
        std::memcpy(payload_.data() + start, &v, sizeof(T));
    }

    void WriteBytes(const void* data, std::size_t len) {
        std::size_t start = payload_.size();
        std::size_t aligned = (len + 3) & ~std::size_t{3};
        payload_.resize(start + aligned, 0);
        if (len > 0 && data) {
            std::memcpy(payload_.data() + start, data, len);
        }
    }

    void WriteObjectOffset(u32 off) {
        objects_.push_back(off);
    }

    std::vector<u8> Finalize() const {
        ParcelHeader hdr{};
        hdr.payload_size = static_cast<u32>(payload_.size());
        hdr.payload_offset = sizeof(ParcelHeader);
        hdr.objects_size = static_cast<u32>(objects_.size() * sizeof(u32));
        hdr.objects_offset = hdr.payload_offset + hdr.payload_size;

        std::vector<u8> out(hdr.objects_offset + hdr.objects_size, 0);
        std::memcpy(out.data(), &hdr, sizeof(hdr));
        if (!payload_.empty()) {
            std::memcpy(out.data() + hdr.payload_offset, payload_.data(), payload_.size());
        }
        if (!objects_.empty()) {
            std::memcpy(out.data() + hdr.objects_offset, objects_.data(), hdr.objects_size);
        }
        return out;
    }

private:
    std::vector<u8> payload_;
    std::vector<u32> objects_;
};

// Builds the exact Switch NativeWindow Parcel returned by vi OpenLayer / CreateStrayLayer
std::vector<u8> BuildNativeWindowParcel(i32 binder_id) {
    ParcelWriter pw;
    // FlatBinderObject (0x28 bytes)
    pw.Write<i32>(2);                      // BinderTypeHandle
    pw.Write<i32>(0);                      // Flags
    pw.Write<i64>(binder_id);              // BinderId
    pw.Write<i64>(0);                      // Cookie
    char svc_name[8] = {'d', 'i', 's', 'p', 'd', 'r', 'v', '\0'};
    pw.WriteBytes(svc_name, 8);
    pw.Write<u64>(0);                      // Padding (total 0x28 bytes)
    pw.WriteObjectOffset(0);               // 1 binder object at payload offset 0
    return pw.Finalize();
}

// Shared BufferQueue state per binder ID (handles nvnWindow SetPreallocatedBuffer -> Dequeue -> Queue)
struct BinderQueueState {
    std::mutex mutex;
    std::array<std::vector<u8>, 64> slots;
    std::array<bool, 64> slot_present{};
    i32 buffer_count = 3;
    i32 next_dequeue_slot = 0;
};

BinderQueueState& GlobalBinderQueue() {
    static BinderQueueState state;
    return state;
}

class HosBinderDriverService final : public IService {
public:
    explicit HosBinderDriverService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IHOSBinderDriver"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // TransactParcel (MapAlias A/B)
            case 3:  // TransactParcelAuto (AutoSelect A/X -> B/C)
                return HandleTransactParcel(ctx, ctx.req.command_id == 3);
            case 1:  // AdjustRefcount
                return svc_result::kSuccess;
            case 2: {  // GetNativeHandle(i32 binder_id, u32 type_id) -> CopyHandle
                return ctx.PushCopyHandle(services_.BufferFreeEvent().readable);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    Result HandleTransactParcel(IpcContext& ctx, bool auto_buf) {
        // Args: i32 binder_id (@0), u32 code (@4), u32 flags (@8)
        u32 code = ctx.req.ReadArgOr<u32>(4);
        std::vector<u8> in_bytes = auto_buf ? ctx.ReadInAutoBuffer(0) : ctx.ReadInBuffer(0);

        ParcelReader pr(in_bytes);
        pr.SkipInterfaceToken();

        ParcelWriter pw;
        auto& bq = GlobalBinderQueue();
        std::lock_guard lock(bq.mutex);

        switch (code) {
            case 1: {  // REQUEST_BUFFER(i32 slot) -> StrongPointer<GraphicBuffer>, status
                i32 slot = pr.Read<i32>();
                if (slot >= 0 && slot < 64 && bq.slot_present[slot]) {
                    pw.Write<u32>(1);  // has_object
                    pw.Write<u32>(static_cast<u32>(bq.slots[slot].size()));
                    pw.Write<u32>(0);  // fd_count
                    pw.WriteBytes(bq.slots[slot].data(), bq.slots[slot].size());
                } else {
                    pw.Write<u32>(0);  // null strong pointer
                }
                pw.Write<i32>(0);  // Status::Success
                break;
            }
            case 2: {  // SET_BUFFER_COUNT(i32 count)
                i32 count = pr.Read<i32>();
                if (count > 0 && count <= 64) bq.buffer_count = count;
                pw.Write<i32>(0);
                break;
            }
            case 3: {  // DEQUEUE_BUFFER(bool async, u32 w, u32 h, u32 fmt, u32 usage)
                i32 slot = bq.next_dequeue_slot;
                i32 max_slots = bq.buffer_count > 0 ? bq.buffer_count : 3;
                // Prefer populated preallocated slots if any exist
                for (i32 tries = 0; tries < 64; ++tries) {
                    i32 cand = (bq.next_dequeue_slot + tries) % max_slots;
                    if (bq.slot_present[cand]) {
                        slot = cand;
                        break;
                    }
                }
                bq.next_dequeue_slot = (slot + 1) % max_slots;

                pw.Write<i32>(slot);
                // StrongPointer<AndroidFence> (size=0x24: is_valid=0, 4x SyncPoint{id=0xFFFFFFFF, thresh=0})
                pw.Write<u32>(1);     // has_object
                pw.Write<u32>(0x24);  // flattened size
                pw.Write<u32>(0);     // fd_count
                pw.Write<u32>(0);     // is_valid = 0
                for (int i = 0; i < 4; ++i) {
                    pw.Write<u32>(0xFFFFFFFFu);  // NvFence::InvalidId
                    pw.Write<u32>(0u);
                }
                pw.Write<i32>(0);  // Status::Success
                break;
            }
            case 4:  // DETACH_BUFFER
            case 8:  // CANCEL_BUFFER
            case 11: // DISCONNECT
            case 12: // SET_SIDEBAND_STREAM
            case 13: // ALLOCATE_BUFFERS
                pw.Write<i32>(0);
                break;
            case 6: {  // ATTACH_BUFFER
                pw.Write<i32>(0);  // slot 0
                pw.Write<i32>(0);  // Status::Success
                break;
            }
            case 7: {  // QUEUE_BUFFER(i32 slot, QueueBufferInput) -> QueueBufferOutput, status
                services_.IncrementQueuedFrames();
                if (services_.BufferFreeEvent().writable) {
                    services_.BufferFreeEvent().writable->Signal();
                }
                pw.Write<u32>(kDisplayWidth);
                pw.Write<u32>(kDisplayHeight);
                pw.Write<u32>(0);  // transform_hint
                pw.Write<u32>(0);  // num_pending_buffers
                pw.Write<i32>(0);  // Status::Success
                break;
            }
            case 9: {  // QUERY(NativeWindowAttribute what) -> i32 value, status
                u32 what = pr.Read<u32>();
                i32 val = 0;
                switch (what) {
                    case 0: val = static_cast<i32>(kDisplayWidth); break;   // Width
                    case 1: val = static_cast<i32>(kDisplayHeight); break;  // Height
                    case 2: val = 1; break;                                 // Format: RGBA_8888
                    case 3: val = 1; break;                                 // MinUndequeuedBuffers
                    case 4: val = 0; break;                                 // QueuesToWindowComposer
                    case 5: val = 0; break;                                 // ConcreteType
                    case 6: val = static_cast<i32>(kDisplayWidth); break;   // DefaultWidth
                    case 7: val = static_cast<i32>(kDisplayHeight); break;  // DefaultHeight
                    case 8: val = 0; break;                                 // TransformHint
                    case 12: val = bq.buffer_count; break;                  // MaxBufferCount
                    default: val = 0; break;
                }
                pw.Write<i32>(val);
                pw.Write<i32>(0);
                break;
            }
            case 10: {  // CONNECT(has_listener, api, producer_controlled_by_app) -> QueueBufferOutput, status
                pw.Write<u32>(kDisplayWidth);
                pw.Write<u32>(kDisplayHeight);
                pw.Write<u32>(0);  // transform_hint
                pw.Write<u32>(0);  // num_pending_buffers
                pw.Write<i32>(0);  // Status::Success
                break;
            }
            case 14: {  // SET_PREALLOCATED_BUFFER(i32 slot, StrongPointer<GraphicBuffer>)
                i32 slot = pr.Read<i32>();
                u32 has_obj = pr.Read<u32>();
                if (slot >= 0 && slot < 64) {
                    if (has_obj != 0) {
                        u32 flat_size = pr.Read<u32>();
                        (void)pr.Read<u32>();  // fd_count
                        bq.slots[slot] = pr.ReadBytes(flat_size);
                        bq.slot_present[slot] = true;
                    } else {
                        bq.slots[slot].clear();
                        bq.slot_present[slot] = false;
                    }
                }
                pw.Write<i32>(0);
                break;
            }
            default:
                pw.Write<i32>(0);
                break;
        }

        auto out_parcel = pw.Finalize();
        if (auto_buf) {
            ctx.WriteOutAutoBuffer(out_parcel.data(), out_parcel.size(), 0);
        } else {
            ctx.WriteOutBuffer(out_parcel.data(), out_parcel.size(), 0);
        }
        return svc_result::kSuccess;
    }

    HorizonServices& services_;
};

struct ViDisplayInfo {
    char name[0x40] = "Default";
    u8 layer_limit_enabled = 1;
    u8 pad[7]{};
    u64 layer_limit_max = 1;
    u64 width = 1920;
    u64 height = 1080;
};
static_assert(sizeof(ViDisplayInfo) == 0x60);

struct ViDisplayModeInfo {
    u32 width = kDisplayWidth;
    u32 height = kDisplayHeight;
    f32 refresh_rate = 60.0f;
    u32 unknown = 0;
};
static_assert(sizeof(ViDisplayModeInfo) == 0x10);

struct SharedMemorySlot {
    u64 buffer_offset = 0;
    u64 size = 0;
    i32 width = 0;
    i32 height = 0;
};
static_assert(sizeof(SharedMemorySlot) == 0x18);

struct SharedMemoryPoolLayout {
    i32 num_slots = 0;
    u32 pad = 0;
    std::array<SharedMemorySlot, 16> slots{};
};
static_assert(sizeof(SharedMemoryPoolLayout) == 0x188);

struct SharedNvFence {
    i32 id = -1;
    u32 value = 0;
};
static_assert(sizeof(SharedNvFence) == 0x08);

struct SharedAndroidFence {
    u32 num_fences = 0;
    std::array<SharedNvFence, 4> fences{};
};
static_assert(sizeof(SharedAndroidFence) == 0x24);

// Exact Tegra X1 Block Linear swizzle for 1280x720 RGBA8 (gob_y=16, 80 GOBs wide x 90 GOBs tall = 0x3C0000 B).
void SwizzleRgba8_1280x720_Gob16(const u8* linear_src, std::size_t linear_sz, u8* bl_dst) {
    constexpr u32 kW = HorizonServices::kSharedSlotWidth;
    constexpr u32 kH = HorizonServices::kSharedSlotHeight;
    constexpr u32 kRowStride = kW * 4u;             // 5120 B
    constexpr u32 kGobStride = 64u;
    constexpr u32 kGobHeight = 8u;
    constexpr u32 kGobSize = 512u;
    constexpr u32 kGobY = 16u;                      // 16 GOBs per block row = 128 lines
    constexpr u32 kGobsX = kRowStride / kGobStride; // 80
    constexpr u32 kGobsY = kH / kGobHeight;         // 90
    constexpr u32 kGobXStep = kGobSize * kGobY;     // 8192 B
    constexpr u32 kRobSize = kGobXStep * kGobsX;    // 655360 B (6 * 655360 = 0x3C0000)

    std::memset(bl_dst, 0, HorizonServices::kSharedSlotSize);
    if (!linear_src || linear_sz == 0) return;

    for (u32 yh = 0; yh < kGobsY; ++yh) {
        const std::size_t y_bl_base =
            static_cast<std::size_t>(yh >> 4) * kRobSize +
            static_cast<std::size_t>(yh & 15u) * kGobSize;
        const std::size_t y_lin_base = static_cast<std::size_t>(yh * kGobHeight) * kRowStride;
        for (u32 gx = 0; gx < kGobsX; ++gx) {
            u8* gob = bl_dst + y_bl_base + static_cast<std::size_t>(gx) * kGobXStep;
            const std::size_t x_lin_base = y_lin_base + static_cast<std::size_t>(gx) * kGobStride;
            for (u32 y = 0; y < kGobHeight; ++y) {
                const std::size_t row_off = x_lin_base + static_cast<std::size_t>(y) * kRowStride;
                if (row_off + kGobStride > linear_sz) continue;
                const u8* src_row = linear_src + row_off;
                const std::size_t y_off = ((y >> 1) * 64u) + ((y & 1u) * 16u);
                std::memcpy(gob + y_off + 0u,   src_row + 0u,  16u);
                std::memcpy(gob + y_off + 32u,  src_row + 16u, 16u);
                std::memcpy(gob + y_off + 256u, src_row + 32u, 16u);
                std::memcpy(gob + y_off + 288u, src_row + 48u, 16u);
            }
        }
    }
}

u8 DecodeSharedColorChannel(u32 raw) {
    if (raw == 0u) return 0u;
    if (raw <= 255u) return static_cast<u8>(raw);
    f32 f = 0.0f;
    std::memcpy(&f, &raw, sizeof(f));
    if (f <= 0.0f) return 0u;
    if (f >= 1.0f) return 255u;
    return static_cast<u8>(f * 255.0f + 0.5f);
}

class SystemDisplayService final : public IService {
public:
    explicit SystemDisplayService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ISystemDisplayService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1200: {  // GetZOrderCountMin -> i64
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 1202: {  // GetZOrderCountMax -> i64
                ctx.resp.Push<i64>(100);
                return svc_result::kSuccess;
            }
            case 1203: {  // GetDisplayLogicalResolution -> i32 w, i32 h
                ctx.resp.Push<i32>(static_cast<i32>(kDisplayWidth));
                ctx.resp.Push<i32>(static_cast<i32>(kDisplayHeight));
                return svc_result::kSuccess;
            }
            case 1204:  // SetDisplayMagnification
            case 2201:  // SetLayerPosition
            case 2203:  // SetLayerSize
            case 2205:  // SetLayerZ
            case 2207:  // SetLayerVisibility
            case 2209:  // SetLayerAlpha
            case 2210:  // SetLayerPositionAndSize
            case 2401:  // CloseIndirectLayer
            case 2402:  // FlipIndirectLayer
                return svc_result::kSuccess;
            case 2010: {  // CreateManagedLayer -> u64 layer_id
                ctx.resp.Push<u64>(next_layer_id_++);
                return svc_result::kSuccess;
            }
            case 2204: {  // GetLayerZ -> i64
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 2312: {  // CreateStrayLayer -> layer_id, parcel_size
                auto parcel = BuildNativeWindowParcel(1);
                ctx.WriteOutAutoBuffer(parcel.data(), parcel.size(), 0);
                ctx.resp.Push<u64>(next_layer_id_++);
                ctx.resp.Push<u64>(parcel.size());
                return svc_result::kSuccess;
            }
            case 2400: {  // OpenIndirectLayer -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 3000: {  // ListDisplayModes -> (u64 count, OutBuf DisplayModeInfo[])
                ViDisplayModeInfo mode{};
                if (ctx.OutAutoBufferSize(0) >= sizeof(mode)) {
                    ctx.WriteOutAutoBuffer(&mode, sizeof(mode), 0);
                    ctx.resp.Push<u64>(1);
                } else {
                    ctx.resp.Push<u64>(0);
                }
                return svc_result::kSuccess;
            }
            case 3200: {  // GetDisplayMode -> width, height, refresh_rate(f32), unknown
                ViDisplayModeInfo mode{};
                ctx.resp.Push(mode);
                return svc_result::kSuccess;
            }
            case 3201: {  // GetDisplayPowerState -> u32 (1 = On)
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            case 8225: {  // GetSharedBufferMemoryHandleId(u64 buffer_id @ 0, u64 aruid @ 8) -> (i32 nvmap_id, u64 size, OutBuf Layout)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                SharedMemoryPoolLayout layout{};
                layout.num_slots = static_cast<i32>(HorizonServices::kSharedTotalSlots);
                for (u32 i = 0; i < HorizonServices::kSharedTotalSlots; ++i) {
                    layout.slots[i].buffer_offset =
                        static_cast<u64>(i) * HorizonServices::kSharedSlotSize;
                    layout.slots[i].size = HorizonServices::kSharedSlotSize;
                    layout.slots[i].width = static_cast<i32>(HorizonServices::kSharedSlotWidth);
                    layout.slots[i].height = static_cast<i32>(HorizonServices::kSharedSlotHeight);
                }
                if (ctx.OutBufferSize(0) >= sizeof(layout)) {
                    ctx.WriteOutBuffer(&layout, sizeof(layout), 0);
                } else if (ctx.OutAutoBufferSize(0) >= sizeof(layout)) {
                    ctx.WriteOutAutoBuffer(&layout, sizeof(layout), 0);
                }
                ctx.resp.Push<i32>(services_.SharedBufferNvMapId());
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<u64>(HorizonServices::kSharedTotalSize);
                return svc_result::kSuccess;
            }
            case 8250:  // OpenSharedLayer(u64 layer_id @ 0, u64 aruid @ 8)
            case 8251:  // CloseSharedLayer(u64 layer_id @ 0)
            case 8252:  // ConnectSharedLayer(u64 layer_id @ 0)
            case 8253:  // DisconnectSharedLayer(u64 layer_id @ 0)
                return svc_result::kSuccess;
            case 8254: {  // AcquireSharedFrameBuffer(u64 layer_id @ 0) -> (AndroidFence 0x24B, i32 slots[4], pad4, i64 target_slot)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                SharedAndroidFence fence{};
                fence.num_fences = 0;
                for (auto& f : fence.fences) {
                    f.id = -1;
                    f.value = 0;
                }
                const std::array<i32, 4> slots = {3, 4, -1, -1};
                const i64 target_slot = services_.AcquireNextSharedPresentSlot();
                ctx.resp.Push(fence);
                ctx.resp.Push(slots);
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<i64>(target_slot);
                return svc_result::kSuccess;
            }
            case 8255: {  // PresentSharedFrameBuffer(AndroidFence, CropRect, transform, swap_interval, pad, layer_id, slot_index)
                services_.IncrementQueuedFrames();
                auto& ev = services_.SharedBufferAcquirableEvent();
                if (ev.writable) ev.writable->Signal();
                return svc_result::kSuccess;
            }
            case 8256: {  // GetSharedFrameBufferAcquirableEvent(u64 layer_id @ 0) -> CopyHandle
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                return ctx.PushCopyHandle(services_.SharedBufferAcquirableEvent().readable);
            }
            case 8257: {  // FillSharedFrameBufferColor(u32/f32 r, g, b, a, u64 layer_id, i64 slot_index)
                const u8 r = DecodeSharedColorChannel(ctx.req.ReadArgOr<u32>(0x00, 0));
                const u8 g = DecodeSharedColorChannel(ctx.req.ReadArgOr<u32>(0x04, 0));
                const u8 b = DecodeSharedColorChannel(ctx.req.ReadArgOr<u32>(0x08, 0));
                const u8 a = DecodeSharedColorChannel(ctx.req.ReadArgOr<u32>(0x0C, 255));
                const i64 slot_index = ctx.req.ReadArgOr<i64>(0x18, -1);
                const u32 rgba32 = static_cast<u32>(r) |
                                   (static_cast<u32>(g) << 8) |
                                   (static_cast<u32>(b) << 16) |
                                   (static_cast<u32>(a) << 24);
                services_.FillSharedBufferSlotColor(slot_index, rgba32);
                return svc_result::kSuccess;
            }
            case 8258: {  // CancelSharedFrameBuffer(u64 layer_id, i64 slot_index)
                auto& ev = services_.SharedBufferAcquirableEvent();
                if (ev.writable) ev.writable->Signal();
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u64 next_layer_id_ = 1;
};

class ManagerDisplayService final : public IService {
public:
    const char* Name() const override { return "IManagerDisplayService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1102: {  // GetDisplayResolution
                ctx.resp.Push<u64>(kDisplayWidth);
                ctx.resp.Push<u64>(kDisplayHeight);
                return svc_result::kSuccess;
            }
            case 2010: {  // CreateManagedLayer -> u64 layer_id
                ctx.resp.Push<u64>(next_layer_id_++);
                return svc_result::kSuccess;
            }
            case 2011:  // DestroyManagedLayer
            case 6000:  // AddToLayerStack
            case 6001:  // RemoveFromLayerStack
            case 6002:  // SetLayerVisibility
            case 6003:  // SetLayerConfig
                return svc_result::kSuccess;
            case 2012: {  // CreateStrayLayer -> u64 layer_id, u64 parcel_size
                auto parcel = BuildNativeWindowParcel(1);
                ctx.WriteOutAutoBuffer(parcel.data(), parcel.size(), 0);
                ctx.resp.Push<u64>(next_layer_id_++);
                ctx.resp.Push<u64>(parcel.size());
                return svc_result::kSuccess;
            }
            case 2050: {  // CreateIndirectLayer -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u64 next_layer_id_ = 1;
};

class ApplicationDisplayService final : public IService {
public:
    explicit ApplicationDisplayService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IApplicationDisplayService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 100:  // GetRelayService
            case 103:  // GetIndirectDisplayTransactionService
                return ctx.PushInterface(std::make_shared<HosBinderDriverService>(services_));
            case 101:  // GetSystemDisplayService
                return ctx.PushInterface(std::make_shared<SystemDisplayService>(services_));
            case 102:  // GetManagerDisplayService
                return ctx.PushInterface(std::make_shared<ManagerDisplayService>());
            case 1000: {  // ListDisplays -> (u64 count, OutBuf DisplayInfo[])
                ViDisplayInfo info{};
                if (ctx.OutAutoBufferSize(0) >= sizeof(info)) {
                    ctx.WriteOutAutoBuffer(&info, sizeof(info), 0);
                    ctx.resp.Push<u64>(1);
                } else {
                    ctx.resp.Push<u64>(0);
                }
                return svc_result::kSuccess;
            }
            case 1010:  // OpenDisplay
            case 1011: {  // OpenDefaultDisplay
                ctx.resp.Push<u64>(1);  // Default display ID = 1
                return svc_result::kSuccess;
            }
            case 1020:  // CloseDisplay
            case 1101:  // SetDisplayEnabled
            case 2021:  // CloseLayer
            case 2031:  // DestroyStrayLayer
            case 2101:  // SetLayerScalingMode
                return svc_result::kSuccess;
            case 1102: {  // GetDisplayResolution
                ctx.resp.Push<u64>(kDisplayWidth);
                ctx.resp.Push<u64>(kDisplayHeight);
                return svc_result::kSuccess;
            }
            case 2020: {  // OpenLayer -> out u64 native_window_size + OutBuffer parcel
                auto parcel = BuildNativeWindowParcel(1);
                ctx.WriteOutAutoBuffer(parcel.data(), parcel.size(), 0);
                ctx.resp.Push<u64>(parcel.size());
                return svc_result::kSuccess;
            }
            case 2030: {  // CreateStrayLayer -> out u64 layer_id, u64 native_window_size + OutBuffer parcel
                auto parcel = BuildNativeWindowParcel(1);
                ctx.WriteOutAutoBuffer(parcel.data(), parcel.size(), 0);
                ctx.resp.Push<u64>(next_layer_id_++);
                ctx.resp.Push<u64>(parcel.size());
                return svc_result::kSuccess;
            }
            case 2102: {  // ConvertScalingMode
                ctx.resp.Push<u64>(ctx.req.ReadArgOr<u32>(0));
                return svc_result::kSuccess;
            }
            case 2103: {  // GetDefaultDisplayPanelIdentifier (21.0.0+)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 2450: {  // GetIndirectLayerImageMap -> size, stride
                ctx.resp.Push<u64>(0);
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 2460: {  // GetIndirectLayerImageRequiredMemoryInfo -> size, alignment
                ctx.resp.Push<u64>(0x20000);
                ctx.resp.Push<u64>(0x1000);
                return svc_result::kSuccess;
            }
            case 5202:    // GetDisplayVsyncEvent
            case 5203: {  // GetDisplayVsyncEventForDebug
                return ctx.PushCopyHandle(services_.VsyncEvent().readable);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u64 next_layer_id_ = 1;
};

class ViRootService final : public IService {
public:
    ViRootService(const char* name, HorizonServices& services) : name_(name), services_(services) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // vi:u GetDisplayServiceWithWorkaround / GetDisplayService
            case 1:  // vi:s / vi:u GetDisplayService
            case 2:  // vi:m GetDisplayService
                return ctx.PushInterface(std::make_shared<ApplicationDisplayService>(services_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    const char* name_;
    HorizonServices& services_;
};

}  // namespace

void RegisterViAndBinderServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("vi:u", [&services]() { return std::make_shared<ViRootService>("vi:u", services); });
    kernel.RegisterService("dispdrv", [&services]() { return std::make_shared<HosBinderDriverService>(services); });
    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("vi:m", [&services]() { return std::make_shared<ViRootService>("vi:m", services); });
        kernel.RegisterService("vi:s", [&services]() { return std::make_shared<ViRootService>("vi:s", services); });
    }
}

Result HorizonServices::EnsureSharedBufferSession() {
    if (!AllowSystemAppletServices()) {
        return am_result::kNotSupported;
    }
    bool newly_created = false;
    {
        std::lock_guard lock(shared_buf_mutex_);
        if (shared_buf_.enabled) {
            return svc_result::kSuccess;
        }
        VAddr va = 0;
        Result fr = kernel_.Memory().FindFreeRange(
            abi::kAliasRegionBase, abi::kAliasRegionSize,
            kSharedTotalSize, 0x10000ULL, va);
        if (fr.IsFailure()) {
            return fr;
        }
        Result mr = kernel_.Memory().MapDemandZeroPages(
            va, kSharedTotalSize, MemoryState::Io, MemoryPermission::ReadWrite);
        if (mr.IsFailure()) {
            return mr;
        }
        const i32 nvmap_id = Video().NvMap().RegisterPreallocatedBuffer(va, kSharedTotalSize, 0x10000u);
        if (nvmap_id <= 0) {
            kernel_.Memory().UnmapPages(va, kSharedTotalSize);
            return svc_result::kOutOfResource;
        }
        shared_buf_.enabled = true;
        shared_buf_.buffer_id = 1;
        shared_buf_.layer_id = 1;
        shared_buf_.guest_va = va;
        shared_buf_.nvmap_id = nvmap_id;
        shared_buf_.next_present_idx = 0;
        shared_buf_.acquirable_event = KEventPair::Create(true);  // Starts signaled
        newly_created = true;
    }
    if (newly_created) {
        // Seed capture slots with any already-provided capture frames (or clean dark backdrop).
        WriteSharedCaptureSlot(0u, 1u, 0u);  // LastApplication
        WriteSharedCaptureSlot(1u, 0u, 1u);  // LastForeground
        WriteSharedCaptureSlot(2u, 2u, 0u);  // CallerApplet
    }
    return svc_result::kSuccess;
}

bool HorizonServices::SharedBufferEnabled() const {
    std::lock_guard lock(shared_buf_mutex_);
    return shared_buf_.enabled;
}

u64 HorizonServices::SharedBufferId() const {
    std::lock_guard lock(shared_buf_mutex_);
    return shared_buf_.buffer_id;
}

u64 HorizonServices::SharedLayerId() const {
    std::lock_guard lock(shared_buf_mutex_);
    return shared_buf_.layer_id;
}

i32 HorizonServices::SharedBufferNvMapId() const {
    std::lock_guard lock(shared_buf_mutex_);
    return shared_buf_.nvmap_id;
}

VAddr HorizonServices::SharedBufferGuestVa() const {
    std::lock_guard lock(shared_buf_mutex_);
    return shared_buf_.guest_va;
}

i64 HorizonServices::AcquireNextSharedPresentSlot() {
    std::lock_guard lock(shared_buf_mutex_);
    const u32 slot = kSharedCaptureSlotCount + (shared_buf_.next_present_idx % kSharedPresentSlotCount);
    shared_buf_.next_present_idx = (shared_buf_.next_present_idx + 1u) % kSharedPresentSlotCount;
    return static_cast<i64>(slot);
}

KEventPair& HorizonServices::SharedBufferAcquirableEvent() {
    std::lock_guard lock(shared_buf_mutex_);
    if (!shared_buf_.acquirable_event.readable) {
        shared_buf_.acquirable_event = KEventPair::Create(true);
    }
    return shared_buf_.acquirable_event;
}

bool HorizonServices::WriteSharedCaptureSlot(u32 pool_slot, u32 primary_kind, u32 fallback_kind) {
    if (pool_slot >= kSharedCaptureSlotCount) return false;
    VAddr base_va = 0;
    {
        std::lock_guard lock(shared_buf_mutex_);
        if (!shared_buf_.enabled || shared_buf_.guest_va == 0) return false;
        base_va = shared_buf_.guest_va;
    }
    const VAddr slot_va = base_va + static_cast<u64>(pool_slot) * kSharedSlotSize;
    std::vector<u8> linear = CopyCaptureImage(primary_kind);
    if (linear.empty() && fallback_kind != primary_kind) {
        linear = CopyCaptureImage(fallback_kind);
    }
    std::vector<u8> swizzled(kSharedSlotSize);
    if (!linear.empty()) {
        SwizzleRgba8_1280x720_Gob16(linear.data(), linear.size(), swizzled.data());
    } else {
        // Uniform dark slate fallback (#181C24FF) — invariant under Tegra block-linear swizzle.
        const u32 dark_px = 0xFF241C18u;
        for (std::size_t off = 0; off < kSharedSlotSize; off += 4) {
            std::memcpy(swizzled.data() + off, &dark_px, 4);
        }
    }
    if (!kernel_.Memory().WriteBytes(slot_va, swizzled.data(), swizzled.size())) {
        return false;
    }
    NotifyHostRamWrite(slot_va, kSharedSlotSize);
    return true;
}

bool HorizonServices::FillSharedBufferSlotColor(i64 slot_index, u32 rgba32) {
    if (slot_index < 0 || static_cast<u64>(slot_index) >= kSharedTotalSlots) return false;
    VAddr base_va = 0;
    {
        std::lock_guard lock(shared_buf_mutex_);
        if (!shared_buf_.enabled || shared_buf_.guest_va == 0) return false;
        base_va = shared_buf_.guest_va;
    }
    const VAddr slot_va = base_va + static_cast<u64>(slot_index) * kSharedSlotSize;
    std::vector<u8> buf(kSharedSlotSize);
    for (std::size_t off = 0; off < kSharedSlotSize; off += 4) {
        std::memcpy(buf.data() + off, &rgba32, 4);
    }
    if (!kernel_.Memory().WriteBytes(slot_va, buf.data(), buf.size())) {
        return false;
    }
    NotifyHostRamWrite(slot_va, kSharedSlotSize);
    return true;
}

void HorizonServices::RefreshSharedCaptureSlotForKind(u32 capture_kind) {
    if (!SharedBufferEnabled()) return;
    // Map capture kind -> shared buffer pool slot:
    //   kind 0 (LastForeground)  -> pool slot 1 (and fallback for slot 0/2 when empty)
    //   kind 1 (LastApplication) -> pool slot 0
    //   kind 2 (CallerApplet)    -> pool slot 2
    if (capture_kind == 0u) {
        WriteSharedCaptureSlot(1u, 0u, 1u);
        if (CopyCaptureImage(2u).empty()) WriteSharedCaptureSlot(2u, 2u, 0u);
        if (CopyCaptureImage(1u).empty()) WriteSharedCaptureSlot(0u, 1u, 0u);
    } else if (capture_kind == 1u) {
        WriteSharedCaptureSlot(0u, 1u, 0u);
    } else if (capture_kind == 2u) {
        WriteSharedCaptureSlot(2u, 2u, 0u);
    }
}

}  // namespace wasmnx::runtime
