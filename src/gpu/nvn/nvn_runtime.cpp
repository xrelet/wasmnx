#include "gpu/nvn/nvn_runtime.hpp"

#include "common/content_hash.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#ifdef WASMNX_HAS_YUZU_SHADER_WGSL
#include "shader_wgsl/maxwell_to_wgsl.hpp"
#endif

namespace wasmnx::gpu {

namespace {

constexpr size_t kLargeShaderSize = 96 * 1024;
constexpr size_t kMaxLargeShaderVariants = 512;
constexpr size_t kMaxSampleAnswerTimes = 65536;
constexpr std::chrono::milliseconds kSampleAnswerLifetime{500};

i32 NormalizePoolFlags(i32 flags) {
    i32 cpu = (flags & kNvnPoolCpuUncached) ? kNvnPoolCpuUncached
            : (flags & kNvnPoolCpuCached)   ? kNvnPoolCpuCached
            : (flags & kNvnPoolCpuNoAccess) ? kNvnPoolCpuNoAccess
                                            : kNvnPoolCpuUncached;
    i32 gpu = (flags & kNvnPoolGpuCached)   ? kNvnPoolGpuCached
            : (flags & kNvnPoolGpuUncached) ? kNvnPoolGpuUncached
            : (flags & kNvnPoolGpuNoAccess) ? kNvnPoolGpuNoAccess
                                            : kNvnPoolGpuCached;
    if (flags & kNvnPoolPhysical) gpu = kNvnPoolGpuNoAccess;
    if (flags & kNvnPoolVirtual) cpu = kNvnPoolCpuNoAccess;
    return (flags & ~0x3F) | cpu | gpu;
}

void GetTexStorageExtents(i32 target, i32 w, i32 h, i32 d, i32 levels,
                          u32& out_w, u32& out_h, u32& out_d, u32& out_layers, u32& out_levels) {
    out_w = static_cast<u32>(std::max(1, w));
    const u32 uh = static_cast<u32>(std::max(1, h));
    const u32 ud = static_cast<u32>(std::max(1, d));
    out_levels = static_cast<u32>(std::max(1, levels));
    switch (target) {
        case kNvnTarget1D:
            out_h = 1; out_d = 1; out_layers = 1; break;
        case kNvnTarget1DArray:
            out_h = 1; out_d = 1; out_layers = uh; break;
        case kNvnTarget3D:
            out_h = uh; out_d = ud; out_layers = 1; break;
        case kNvnTarget2DArray:
            out_h = uh; out_d = 1; out_layers = ud; break;
        case kNvnTarget2DMultisample:
            out_h = uh; out_d = 1; out_layers = 1; out_levels = 1; break;
        case kNvnTarget2DMultisampleArray:
            out_h = uh; out_d = 1; out_layers = ud; out_levels = 1; break;
        case kNvnTargetRectangle:
            out_h = uh; out_d = 1; out_layers = 1; out_levels = 1; break;
        case kNvnTargetCubemap:
            out_h = uh; out_d = 1; out_layers = 6; break;
        case kNvnTargetCubemapArray:
            out_h = uh; out_d = 1; out_layers = ud; break;
        default:
            out_h = uh; out_d = 1; out_layers = 1; break;
    }
}

void GetSampleGrid(i32 samples, u32& sx, u32& sy) {
    switch (samples) {
        case 2: sx = 2; sy = 1; break;
        case 4: sx = 2; sy = 2; break;
        case 8: sx = 4; sy = 2; break;
        case 16: sx = 4; sy = 4; break;
        default: sx = 1; sy = 1; break;
    }
}

}  // namespace

const CompiledWgslShader* NvnRuntime::GetCompiledShader(u32 shader_id) const {
    auto it = compiled_shaders_.find(shader_id);
    return it != compiled_shaders_.end() ? &it->second : nullptr;
}

u32 NvnRuntime::FindTextureIdAtGuestVa(VAddr guest_va) const {
    if (guest_va == 0) return 0;
    for (const auto& [tid, tex] : textures_) {
        if (tex.cpu_va == guest_va || tex.gpu_va == guest_va) {
            return tid;
        }
        if (tex.pool_id != 0) {
            auto pit = pools_.find(tex.pool_id);
            if (pit != pools_.end()) {
                const auto& pool = pit->second;
                if ((pool.cpu_va != 0 && pool.cpu_va + tex.pool_offset == guest_va) ||
                    (pool.gpu_va != 0 && pool.gpu_va + tex.pool_offset == guest_va)) {
                    return tid;
                }
            }
        }
    }
    return 0;
}

void NvnRuntime::MarkTextureHostVideoOwned(u32 tex_id) {
    auto it = textures_.find(tex_id);
    if (it != textures_.end()) {
        it->second.dirty_upload = false;
        it->second.initial_pool_upload = false;
        it->second.host_video_owned = true;
        EnsureHostTextureCreated(it->second);
    }
}

void NvnRuntime::MarkRangeDirtyFromHost(VAddr guest_va, u64 size) {
    if (guest_va == 0 || size == 0) return;
    const VAddr end_va = guest_va + size;
    for (auto& [tid, tex] : textures_) {
        VAddr tex_va = tex.cpu_va;
        if (tex_va == 0 && tex.pool_id != 0) {
            if (auto pit = pools_.find(tex.pool_id); pit != pools_.end() && pit->second.cpu_va != 0) {
                tex_va = pit->second.cpu_va + tex.pool_offset;
            }
        }
        if (tex_va == 0) continue;
        const u64 tex_sz = tex.storage_size > 0 ? tex.storage_size : 0x1000ULL;
        if (tex_va < end_va && guest_va < tex_va + tex_sz) {
            tex.host_video_owned = false;
            tex.gpu_rendered = false;
            tex.dirty_from_uncached_bind = false;
            tex.last_upload_hash = 0;
            tex.last_uncached_check_seq = 0;
            MarkTextureDirty(tex);
        }
    }
    for (auto& [pid, pool] : pools_) {
        if (pool.cpu_va == 0 || pool.size == 0) continue;
        if (pool.cpu_va < end_va && guest_va < pool.cpu_va + pool.size) {
            const VAddr lo = std::max(guest_va, pool.cpu_va);
            const VAddr hi = std::min(end_va, pool.cpu_va + pool.size);
            if (hi > lo) {
                pool.dirty_ranges.push_back({lo - pool.cpu_va, hi - lo});
                pool.uploaded_initial_slices.clear();
                pool.uploaded_cpu_slices.Invalidate(lo - pool.cpu_va, hi - lo);
                pool.cpu_flush_epoch += 1;
                MarkPoolDirty(pool);
            }
        }
    }
}

bool NvnRuntime::PopPendingReadback(PendingGpuReadback& out) {
    if (pending_readbacks_.empty()) {
        return false;
    }
    out = pending_readbacks_.front();
    pending_readbacks_.pop_front();
    pending_readback_count_.fetch_sub(1, std::memory_order_acq_rel);
    return true;
}

void NvnRuntime::QueueReadback(const PendingGpuReadback& job) {
    pending_readbacks_.push_back(job);
    pending_readback_count_.fetch_add(1, std::memory_order_acq_rel);
}

std::string NvnRuntime::SerializeReadbackToJson(const PendingGpuReadback& job) {
    std::string s;
    s.reserve(256);
    s += "{\"texId\":";
    s += std::to_string(job.tex_id);
    s += ",\"x\":";
    s += std::to_string(job.x);
    s += ",\"y\":";
    s += std::to_string(job.y);
    s += ",\"width\":";
    s += std::to_string(job.width);
    s += ",\"height\":";
    s += std::to_string(job.height);
    s += ",\"mip\":";
    s += std::to_string(job.mip);
    s += ",\"layer\":";
    s += std::to_string(job.layer);
    s += ",\"dstCpuVa\":";
    s += std::to_string(job.dst_cpu_va);
    s += ",\"dstMaxBytes\":";
    s += std::to_string(job.dst_max_bytes);
    s += ",\"rowStride\":";
    s += std::to_string(job.row_stride);
    s += ",\"flags\":";
    s += std::to_string(job.flags);
    s += ",\"format\":";
    s += std::to_string(job.format);
    s += ",\"bpp\":";
    s += std::to_string(job.bpp);
    s += job.reports ? ",\"reports\":true}" : "}";
    return s;
}

void NvnRuntime::MarkPoolDirty(NvnPoolInfo& pool) {
    if (!pool.in_dirty_list) {
        pool.in_dirty_list = true;
        dirty_pool_ids_.push_back(pool.pool_id);
    }
}

void NvnRuntime::MarkTextureDirty(NvnTextureInfo& tex) {
    tex.dirty_upload = true;
    if (tex.host_created && !tex.in_dirty_list) {
        tex.in_dirty_list = true;
        dirty_tex_ids_.push_back(tex.tex_id);
    }
}

void NvnRuntime::EnsureHostTextureCreated(NvnTextureInfo& tex) {
    if (!tex.host_created) {
        tex.host_created = true;
        EmitCreateTextureForInfo(tex);
    }
    if (tex.dirty_upload && !tex.host_video_owned && tex.storage_size > 0 && !tex.in_dirty_list) {
        tex.in_dirty_list = true;
        dirty_tex_ids_.push_back(tex.tex_id);
    }
}

void NvnRuntime::EnsureHostTextureCreatedById(u32 tex_id) {
    if (tex_id == 0) return;
    if (auto it = textures_.find(tex_id); it != textures_.end()) {
        EnsureHostTextureCreated(it->second);
    }
}

void NvnRuntime::MarkTextureGpuRendered(NvnTextureInfo& tex) {
    const bool first_render = !tex.gpu_rendered;
    tex.gpu_rendered = true;
    tex.dirty_upload = false;
    tex.initial_pool_upload = false;
    tex.render_gen += 1;
    tex.last_render_seq = ++render_seq_;
    NoteCpuReadTarget(tex);
    EnsureHostTextureCreated(tex);
    if (first_render && tex.base_tex_id == 0) {
        const u32 base_id = tex.tex_id;
        for (const auto& [aid, ainfo] : textures_) {
            if (ainfo.base_tex_id == base_id &&
                ainfo.view_min_layer == 0 &&
                ainfo.layers == tex.layers) {
                tex_gpu_redirects_[aid] = base_id;
            }
        }
    }
}

u32 NvnRuntime::ResolveBoundTextureId(u32 tex_id) {
    if (tex_id == 0) return 0;
    if (auto rit = tex_gpu_redirects_.find(tex_id); rit != tex_gpu_redirects_.end()) {
        if (textures_.find(rit->second) != textures_.end()) {
            return rit->second;
        }
    }
    auto ait = textures_.find(tex_id);
    if (ait != textures_.end() && ait->second.base_tex_id != 0) {
        auto bit = textures_.find(ait->second.base_tex_id);
        if (bit != textures_.end() && bit->second.gpu_rendered) {
            if (ait->second.view_min_layer == 0 && ait->second.layers == bit->second.layers) {
                tex_gpu_redirects_[tex_id] = bit->first;
                return bit->first;
            }
            // Sub-layer view of a GPU-rendered layered/cubemap RT: sync rendered slice via GPU copy.
            if (ait->second.synced_render_gen != bit->second.render_gen) {
                EnsureHostTextureCreated(bit->second);
                EnsureHostTextureCreated(ait->second);
                ait->second.dirty_upload = false;
                ait->second.initial_pool_upload = false;
                ait->second.gpu_rendered = true;
                const u32 copy_layers = std::min(
                    ait->second.layers,
                    bit->second.layers > ait->second.view_min_layer
                        ? (bit->second.layers - ait->second.view_min_layer)
                        : 1u);
                for (u32 l = 0; l < copy_layers; ++l) {
                    GpuCmdCopyTextureToTexture cpy{};
                    cpy.src_tex = bit->first;
                    cpy.dst_tex = tex_id;
                    cpy.width = std::min(bit->second.width, ait->second.width);
                    cpy.height = std::min(bit->second.height, ait->second.height);
                    cpy.depth = 1;
                    cpy.src_mip = 0;
                    cpy.src_layer = ait->second.view_min_layer + l;
                    cpy.dst_mip = 0;
                    cpy.dst_layer = l;
                    cmd_writer_.EmitCopyTextureToTexture(cpy);
                }
                ait->second.synced_render_gen = bit->second.render_gen;
            }
        }
    }
    SyncTextureAliases(tex_id);
    SyncSampleAliases(tex_id);
    return tex_id;
}

static bool SharesSampleMemory(const NvnTextureInfo& a, const NvnTextureInfo& b) {
    const auto is_flat = [](const NvnTextureInfo& t) {
        return (t.nvn_target == kNvnTarget2D || t.nvn_target == kNvnTarget2DMultisample) && t.base_tex_id == 0 &&
               t.levels == 1 && !t.is_pitch;
    };
    if (!is_flat(a) || !is_flat(b) || a.pool_offset != b.pool_offset || a.nvn_format != b.nvn_format ||
        GetNvnFormatInfo(a.nvn_format).IsDepthStencil()) {
        return false;
    }
    u32 ax = 1, ay = 1, bx = 1, by = 1;
    GetSampleGrid(a.samples, ax, ay);
    GetSampleGrid(b.samples, bx, by);
    return (ax != bx || ay != by) && a.width * ax == b.width * bx && a.height * ay == b.height * by;
}

void NvnRuntime::RefreshAliasPeers(u32 tex_id, NvnTextureInfo& t) {
    if (t.alias_scan_gen == texture_set_gen_) return;
    t.alias_scan_gen = texture_set_gen_;
    t.alias_peers.clear();
    t.sample_peers.clear();
    if (t.base_tex_id != 0 || t.pool_id == 0) return;
    auto pit = textures_by_pool_.find(t.pool_id);
    if (pit == textures_by_pool_.end()) return;
    for (u32 pid : pit->second) {
        if (pid == tex_id) continue;
        auto pt = textures_.find(pid);
        if (pt == textures_.end()) continue;
        const NvnTextureInfo& p = pt->second;
        if (p.base_tex_id == 0 && p.pool_offset == t.pool_offset && p.width == t.width &&
            p.height == t.height && p.depth == t.depth && p.levels == t.levels && p.layers == t.layers &&
            p.nvn_format == t.nvn_format && p.nvn_target == t.nvn_target && p.is_pitch == t.is_pitch) {
            t.alias_peers.push_back(pid);
        } else if (SharesSampleMemory(p, t)) {
            t.sample_peers.push_back(pid);
        }
    }
}

u32 NvnRuntime::CanonicalAliasId(u32 tex_id) {
    auto it = textures_.find(tex_id);
    if (it == textures_.end()) return tex_id;
    RefreshAliasPeers(tex_id, it->second);
    if (it->second.alias_peers.empty()) return tex_id;
    // Textures that share memory and layout but differ only in view swizzle: render into one host
    // texture, preferring the identity-swizzled alias, so writes through any of them land together.
    auto is_identity = [](const NvnTextureInfo& t) {
        return t.swizzle[0] == 2 && t.swizzle[1] == 3 && t.swizzle[2] == 4 && t.swizzle[3] == 5;
    };
    u32 best = tex_id;
    bool best_identity = is_identity(it->second);
    for (u32 pid : it->second.alias_peers) {
        auto pt = textures_.find(pid);
        if (pt == textures_.end()) continue;
        const bool ident = is_identity(pt->second);
        if ((ident && !best_identity) || (ident == best_identity && pid < best)) {
            best = pid;
            best_identity = ident;
        }
    }
    return best;
}

void NvnRuntime::SyncTextureAliases(u32 tex_id) {
    const u32 canon_id = CanonicalAliasId(tex_id);
    if (canon_id == tex_id) return;
    auto it = textures_.find(tex_id);
    auto cit = textures_.find(canon_id);
    if (it == textures_.end() || cit == textures_.end()) return;
    NvnTextureInfo& t = it->second;
    NvnTextureInfo& canon = cit->second;
    if (!canon.gpu_rendered || canon.last_render_seq <= t.alias_synced_seq) return;
    // Copy the rendered data and let the host apply this view's swizzle.
    EnsureHostTextureCreated(canon);
    EnsureHostTextureCreated(t);
    t.dirty_upload = false;
    t.initial_pool_upload = false;
    t.gpu_rendered = true;
    const bool is_3d = (t.nvn_target == kNvnTarget3D);
    for (u32 m = 0; m < t.levels; ++m) {
        const u32 slices = is_3d ? 1u : t.layers;
        for (u32 l = 0; l < slices; ++l) {
            GpuCmdCopyTextureToTexture cpy{};
            cpy.src_tex = canon_id;
            cpy.dst_tex = tex_id;
            cpy.width = std::max(1u, t.width >> m);
            cpy.height = std::max(1u, t.height >> m);
            cpy.depth = is_3d ? std::max(1u, t.depth >> m) : 1u;
            cpy.src_mip = m;
            cpy.dst_mip = m;
            cpy.src_layer = l;
            cpy.dst_layer = l;
            cmd_writer_.EmitCopyTextureToTexture(cpy, kGpuCopyFlagApplyDstSwizzle);
        }
    }
    t.alias_synced_seq = canon.last_render_seq;
}

void NvnRuntime::SyncSampleAliases(u32 tex_id) {
    auto it = textures_.find(tex_id);
    if (it == textures_.end()) return;
    NvnTextureInfo& t = it->second;
    RefreshAliasPeers(tex_id, t);
    NvnTextureInfo* newest = nullptr;
    u64 newest_seq = std::max(t.last_render_seq, t.sample_synced_seq);
    for (const u32 pid : t.sample_peers) {
        auto pt = textures_.find(pid);
        if (pt == textures_.end() || !pt->second.gpu_rendered || pt->second.last_render_seq <= newest_seq) continue;
        newest = &pt->second;
        newest_seq = pt->second.last_render_seq;
    }
    if (newest == nullptr) return;
    // Host targets keep one sample per pixel, so the picture is scaled to the size of the other view.
    EnsureHostTextureCreated(*newest);
    EnsureHostTextureCreated(t);
    t.dirty_upload = false;
    t.initial_pool_upload = false;
    t.gpu_rendered = true;
    t.sample_synced_seq = newest_seq;
    GpuCmdCopyTextureToTexture cpy{};
    cpy.src_tex = newest->tex_id;
    cpy.dst_tex = tex_id;
    cpy.width = newest->width;
    cpy.height = newest->height;
    cpy.depth = 1;
    cpy.dst_width = static_cast<u16>(t.width);
    cpy.dst_height = static_cast<u16>(t.height);
    cmd_writer_.EmitCopyTextureToTexture(cpy, kGpuCopyFlagLinearFilter);
}

void NvnRuntime::RegisterTextureInPoolIndex(u32 pool_id, u32 tex_id) {
    if (pool_id == 0 || tex_id == 0) return;
    ++texture_set_gen_;
    textures_by_pool_[pool_id].push_back(tex_id);
}

void NvnRuntime::UnregisterTextureFromPoolIndex(u32 pool_id, u32 tex_id) {
    if (pool_id == 0 || tex_id == 0) return;
    ++texture_set_gen_;
    auto it = textures_by_pool_.find(pool_id);
    if (it == textures_by_pool_.end()) return;
    auto& vec = it->second;
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == tex_id) {
            vec[i] = vec.back();
            vec.pop_back();
            break;
        }
    }
    if (vec.empty()) {
        textures_by_pool_.erase(it);
    }
}

void NvnRuntime::RebuildPoolGpuRangesIfDirty() const {
    if (!pool_ranges_dirty_) return;
    pool_ranges_.clear();
    pool_ranges_.reserve(pools_.size());
    for (const auto& [id, p] : pools_) {
        if (p.gpu_va != 0 && p.size > 0) {
            PoolGpuRange e{};
            e.gpu_start = p.gpu_va;
            e.gpu_end = p.gpu_va + p.size;
            e.cpu_va = p.cpu_va;
            e.ram_offset = p.guest_ram_offset;
            e.pool_id = id;
            e.cpu_accessible = (p.flags & kNvnPoolCpuNoAccess) == 0 && p.cpu_va != 0;
            pool_ranges_.push_back(e);
        }
    }
    std::sort(pool_ranges_.begin(), pool_ranges_.end(),
              [](const PoolGpuRange& a, const PoolGpuRange& b) {
                  if (a.gpu_start != b.gpu_start) return a.gpu_start < b.gpu_start;
                  return a.gpu_end < b.gpu_end;
              });
    pool_ranges_dirty_ = false;
    pool_mru_count_ = 0;
    pool_mru_next_ = 0;
}

std::optional<NvnRuntime::ResolvedBuffer> NvnRuntime::ResolveGpuAddress(u64 gpu_va) const {
    if (gpu_va == 0) return std::nullopt;
    if (pool_ranges_dirty_) {
        RebuildPoolGpuRangesIfDirty();
    }
    auto make_result = [gpu_va](const PoolGpuRange& e) -> ResolvedBuffer {
        const u64 off = gpu_va - e.gpu_start;
        ResolvedBuffer r;
        r.pool_id = e.pool_id;
        r.offset = off;
        r.max_size = (e.gpu_end - e.gpu_start) - off;
        r.ram_offset = e.ram_offset + off;
        r.cpu_va = e.cpu_va != 0 ? (e.cpu_va + off) : 0;
        r.cpu_accessible = e.cpu_accessible;
        return r;
    };
    for (u32 i = 0; i < pool_mru_count_; ++i) {
        const auto& e = pool_mru_[i];
        if (gpu_va >= e.gpu_start && gpu_va < e.gpu_end) {
            return make_result(e);
        }
    }
    if (pool_ranges_.empty()) return std::nullopt;
    auto it = std::upper_bound(
        pool_ranges_.begin(), pool_ranges_.end(), gpu_va,
        [](u64 va, const PoolGpuRange& e) { return va < e.gpu_start; });
    while (it != pool_ranges_.begin()) {
        --it;
        if (gpu_va < it->gpu_end) {
            if (pool_mru_count_ < pool_mru_.size()) {
                pool_mru_[pool_mru_count_++] = *it;
            } else {
                pool_mru_[pool_mru_next_] = *it;
                pool_mru_next_ = (pool_mru_next_ + 1u) % static_cast<u32>(pool_mru_.size());
            }
            return make_result(*it);
        }
        if (it->gpu_end <= it->gpu_start) continue;
        break;
    }
    return std::nullopt;
}

NvnCommandBufferHost* NvnRuntime::GetCmdBuf(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    if (cmd_buf == 0 || mem.Read<u32>(cmd_buf + nvn_off::kCmdBufTag) != nvn_off::kCmdBufTagVal) {
        return nullptr;
    }
    const u32 id = mem.Read<u32>(cmd_buf + nvn_off::kCmdBufIndex);
    auto it = cmd_bufs_.find(id);
    return it != cmd_bufs_.end() ? &it->second : nullptr;
}

NvnQueueHost* NvnRuntime::GetQueue(const GuestMemCallbacks& mem, VAddr queue) {
    if (queue == 0 || mem.Read<u32>(queue + nvn_off::kQueueTag) != nvn_off::kQueueTagVal) {
        return nullptr;
    }
    const u32 id = mem.Read<u32>(queue + nvn_off::kQueueIndex);
    auto it = queues_.find(id);
    return it != queues_.end() ? &it->second : nullptr;
}

NvnWindowHost* NvnRuntime::GetWindow(const GuestMemCallbacks& mem, VAddr window) {
    if (window == 0 || mem.Read<u32>(window + nvn_off::kWinTag) != nvn_off::kWinTagVal) {
        return nullptr;
    }
    const u32 id = mem.Read<u32>(window + nvn_off::kWinIndex);
    auto it = windows_.find(id);
    return it != windows_.end() ? &it->second : nullptr;
}

NvnProgramHost* NvnRuntime::GetProgram(const GuestMemCallbacks& mem, VAddr program) {
    if (program == 0 || mem.Read<u32>(program + nvn_off::kProgTag) != nvn_off::kProgTagVal) {
        return nullptr;
    }
    const u32 id = mem.Read<u32>(program + nvn_off::kProgIndex);
    auto it = programs_.find(id);
    return it != programs_.end() ? &it->second : nullptr;
}

// ============================================================================
// Device API
// ============================================================================

void NvnRuntime::DeviceBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder) {
    mem.WriteZeroes(builder, 16);
}

void NvnRuntime::DeviceBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags) {
    mem.Write<i32>(builder + nvn_off::kDevBuilderFlags, flags);
}

i32 NvnRuntime::DeviceBuilderGetFlags(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<i32>(builder + nvn_off::kDevBuilderFlags);
}

i32 NvnRuntime::DeviceInitialize(const GuestMemCallbacks& mem, VAddr device, VAddr builder) {
    const i32 flags = builder != 0 ? mem.Read<i32>(builder + nvn_off::kDevBuilderFlags) : 0;
    mem.WriteZeroes(device, 16);
    mem.Write<i32>(device + nvn_off::kDevFlags, flags);
    window_origin_mode_ = 0;
    depth_mode_ = 0;
    return 1;
}

void NvnRuntime::DeviceFinalize(const GuestMemCallbacks&, VAddr) {}

void NvnRuntime::DeviceGetInteger(const GuestMemCallbacks& mem, VAddr, i32 pname, VAddr out_val) {
    if (out_val == 0) return;
    const i32 v = (pname >= 0 && static_cast<size_t>(pname) < device_info_.size())
                      ? device_info_[static_cast<size_t>(pname)]
                      : 0;
    mem.Write<i32>(out_val, v);
}

void NvnRuntime::DeviceSetWindowOriginMode(const GuestMemCallbacks& mem, VAddr device, i32 mode) {
    mem.Write<i32>(device + nvn_off::kDevWindowOrigin, mode);
    window_origin_mode_ = mode;
}

i32 NvnRuntime::DeviceGetWindowOriginMode(const GuestMemCallbacks& mem, VAddr device) {
    return mem.Read<i32>(device + nvn_off::kDevWindowOrigin);
}

void NvnRuntime::DeviceSetDepthMode(const GuestMemCallbacks& mem, VAddr device, i32 mode) {
    mem.Write<i32>(device + nvn_off::kDevDepthMode, mode);
    depth_mode_ = mode;
}

i32 NvnRuntime::DeviceGetDepthMode(const GuestMemCallbacks& mem, VAddr device) {
    return mem.Read<i32>(device + nvn_off::kDevDepthMode);
}

u64 NvnRuntime::DeviceGetTextureHandle(i32 tex_id, i32 samp_id) {
    return static_cast<u64>(static_cast<u32>(tex_id)) | (static_cast<u64>(static_cast<u32>(samp_id)) << 20);
}

u64 NvnRuntime::DeviceGetTexelFetchHandle(i32 tex_id) {
    return static_cast<u64>(static_cast<u32>(tex_id));
}

u64 NvnRuntime::DeviceGetImageHandle(i32 image_id) {
    return static_cast<u64>(static_cast<u32>(image_id));
}

u64 NvnRuntime::DeviceGetSeparateTextureHandle(i32 tex_id) {
    return static_cast<u64>(static_cast<u32>(tex_id));
}

u64 NvnRuntime::DeviceGetSeparateSamplerHandle(i32 samp_id) {
    return static_cast<u64>(static_cast<u32>(samp_id)) << 20;
}

u64 NvnRuntime::DeviceGetCurrentTimestampInNanoseconds() {
    timestamp_ns_ += 1000ULL;
    return timestamp_ns_;
}

i32 NvnRuntime::DeviceRegisterFastClear() {
    if (fast_clear_count_ >= 15) return 0;
    ++fast_clear_count_;
    return 1;
}

// ============================================================================
// MemoryPool API
// ============================================================================

void NvnRuntime::MemoryPoolBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device) {
    mem.Write<u64>(builder + nvn_off::kPoolBuilderDevice, device);
}

void NvnRuntime::MemoryPoolBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder) {
    mem.Write<i32>(builder + nvn_off::kPoolBuilderFlags, kNvnPoolCpuNoAccess | kNvnPoolGpuCached);
    mem.Write<u64>(builder + nvn_off::kPoolBuilderStorage, 0);
    mem.Write<u64>(builder + nvn_off::kPoolBuilderSize, 0);
    mem.Write<u32>(builder + nvn_off::kPoolBuilderNativeHandle, 0);
}

void NvnRuntime::MemoryPoolBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr memory, u64 size) {
    mem.Write<u64>(builder + nvn_off::kPoolBuilderStorage, memory);
    mem.Write<u64>(builder + nvn_off::kPoolBuilderSize, size);
    mem.Write<u32>(builder + nvn_off::kPoolBuilderNativeHandle, 0);
}

void NvnRuntime::MemoryPoolBuilderSetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr builder, u32 handle) {
    mem.Write<u64>(builder + nvn_off::kPoolBuilderStorage, 0);
    mem.Write<u64>(builder + nvn_off::kPoolBuilderSize, 0);
    mem.Write<u32>(builder + nvn_off::kPoolBuilderNativeHandle, handle);
}

u32 NvnRuntime::MemoryPoolBuilderGetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u32>(builder + nvn_off::kPoolBuilderNativeHandle);
}

u32 NvnRuntime::MemoryPoolGetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr pool) {
    return mem.Read<u32>(pool + nvn_off::kPoolNativeHandle);
}

void NvnRuntime::MemoryPoolBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags) {
    mem.Write<i32>(builder + nvn_off::kPoolBuilderFlags, flags);
}

VAddr NvnRuntime::MemoryPoolBuilderGetDevice(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kPoolBuilderDevice);
}

VAddr NvnRuntime::MemoryPoolBuilderGetMemory(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kPoolBuilderStorage);
}

u64 NvnRuntime::MemoryPoolBuilderGetSize(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kPoolBuilderSize);
}

i32 NvnRuntime::MemoryPoolBuilderGetFlags(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<i32>(builder + nvn_off::kPoolBuilderFlags);
}

i32 NvnRuntime::MemoryPoolInitialize(const GuestMemCallbacks& mem, VAddr pool, VAddr builder) {
    const i32 flags = NormalizePoolFlags(mem.Read<i32>(builder + nvn_off::kPoolBuilderFlags));
    VAddr storage = mem.Read<u64>(builder + nvn_off::kPoolBuilderStorage);
    u64 size = mem.Read<u64>(builder + nvn_off::kPoolBuilderSize);
    const u32 native_handle = mem.Read<u32>(builder + nvn_off::kPoolBuilderNativeHandle);
    const VAddr device = mem.Read<u64>(builder + nvn_off::kPoolBuilderDevice);

    bool is_shared = false;
    if (native_handle != 0 && storage == 0 && resolve_nvmap_cb_) {
        VAddr resolved_va = 0;
        u64 resolved_sz = 0;
        if (resolve_nvmap_cb_(native_handle, resolved_va, resolved_sz) &&
            resolved_va != 0 && resolved_sz != 0) {
            storage = resolved_va;
            size = resolved_sz;
            is_shared = true;
        }
    }

    mem.WriteZeroes(pool, 0x100);

    NvnPoolInfo info{};
    info.pool_id = next_pool_id_++;
    info.guest_pool_obj = pool;
    info.size = size;
    info.flags = flags;
    info.is_shared_buffer = is_shared;

    if (flags & kNvnPoolVirtual) {
        if (storage != 0 || size == 0 || (size & 0xFFFFULL) != 0) return 0;
        info.is_virtual = true;
        info.gpu_va = next_virtual_va_;
        next_virtual_va_ += AlignUpU64(size, 0x10000ULL);
        mem.Write<i32>(pool + nvn_off::kPoolType, 1);
    } else {
        if (storage == 0 || (storage & 0xFFFULL) != 0 || size == 0 || (size & 0xFFFULL) != 0) {
            return 0;
        }
        info.cpu_va = storage;
        info.gpu_va = storage;
        info.guest_ram_offset = mem.Translate(storage);
        bool contiguous = (info.guest_ram_offset != 0);
        if (contiguous) {
            const u64 first_page = storage & ~0xFFFULL;
            const u64 last_page = (storage + size - 1) & ~0xFFFULL;
            const PAddr base_page_pa = info.guest_ram_offset & ~0xFFFULL;
            for (u64 page = first_page + 0x1000ULL; page <= last_page; page += 0x1000ULL) {
                if (mem.Translate(page) != base_page_pa + (page - first_page)) {
                    contiguous = false;
                    break;
                }
            }
        }
        info.phys_contiguous = contiguous;
        mem.Write<i32>(pool + nvn_off::kPoolType, 0);
        mem.Write<u64>(pool + nvn_off::kPoolStorage, storage);
    }

    mem.Write<u64>(pool + nvn_off::kPoolDevice, device);
    mem.Write<i32>(pool + nvn_off::kPoolFlags, flags);
    mem.Write<u64>(pool + nvn_off::kPoolGpuAddr, info.gpu_va);
    mem.Write<u64>(pool + nvn_off::kPoolSize, size);
    mem.Write<u32>(pool + nvn_off::kPoolHostId, info.pool_id);
    if (native_handle != 0) {
        mem.Write<u32>(pool + nvn_off::kPoolNativeHandle, native_handle);
    }

    pools_[info.pool_id] = info;
    pool_ranges_dirty_ = true;
    pool_mru_count_ = 0;
    const PAddr initial_ram_off =
        (!info.is_virtual && info.phys_contiguous) ? info.guest_ram_offset : ~0ULL;
    cmd_writer_.EmitCreateBufferPool(info.pool_id, static_cast<u32>(flags), initial_ram_off, size);
    return 1;
}

void NvnRuntime::MemoryPoolFinalize(const GuestMemCallbacks& mem, VAddr pool) {
    const u32 pool_id = mem.Read<u32>(pool + nvn_off::kPoolHostId);
    if (pool_id != 0) {
        ReclaimRecordedListsForPool(pool_id);
        if (auto it = textures_by_pool_.find(pool_id); it != textures_by_pool_.end()) {
            const std::vector<u32> pool_tex_ids = it->second;
            for (u32 tid : pool_tex_ids) {
                DestroyTextureById(tid);
            }
            textures_by_pool_.erase(pool_id);
        }
        pools_.erase(pool_id);
        pool_ranges_dirty_ = true;
        pool_mru_count_ = 0;
        cmd_writer_.EmitDestroyBufferPool(pool_id);
    }
    mem.WriteZeroes(pool, 0x100);
}

VAddr NvnRuntime::MemoryPoolMap(const GuestMemCallbacks& mem, VAddr pool) {
    if (mem.Read<i32>(pool + nvn_off::kPoolFlags) & kNvnPoolCpuNoAccess) {
        return 0;
    }
    const u32 pool_id = mem.Read<u32>(pool + nvn_off::kPoolHostId);
    if (auto it = pools_.find(pool_id); it != pools_.end()) {
        it->second.cpu_mapped = true;
    }
    return mem.Read<u64>(pool + nvn_off::kPoolStorage);
}

void NvnRuntime::MemoryPoolFlushMappedRange(const GuestMemCallbacks& mem, VAddr pool, u64 offset, u64 size) {
    const u32 pool_id = mem.Read<u32>(pool + nvn_off::kPoolHostId);
    auto it = pools_.find(pool_id);
    if (it != pools_.end() && size > 0 && offset < it->second.size) {
        const u64 clamped = std::min(size, it->second.size - offset);
        it->second.dirty_ranges.push_back({offset, clamped});
        it->second.cpu_flush_epoch += 1;
        it->second.uploaded_cpu_slices.Invalidate(offset, clamped);
        MarkPoolDirty(it->second);
        const u64 flush_end = offset + clamped;
        if (auto tpit = textures_by_pool_.find(pool_id); tpit != textures_by_pool_.end()) {
            for (u32 tid : tpit->second) {
                auto tit = textures_.find(tid);
                if (tit == textures_.end()) continue;
                auto& tex = tit->second;
                if (tex.storage_size > 0 && !tex.host_video_owned && !tex.gpu_rendered) {
                    const u64 tex_start = tex.pool_offset;
                    const u64 tex_end = tex.pool_offset + tex.storage_size;
                    if (tex_start < flush_end && offset < tex_end) {
                        MarkTextureDirty(tex);
                    }
                }
            }
        }
    }
}

void NvnRuntime::MemoryPoolInvalidateMappedRange(const GuestMemCallbacks&, VAddr, u64, u64) {}

u64 NvnRuntime::MemoryPoolGetBufferAddress(const GuestMemCallbacks& mem, VAddr pool) {
    return mem.Read<u64>(pool + nvn_off::kPoolGpuAddr);
}

u64 NvnRuntime::MemoryPoolGetSize(const GuestMemCallbacks& mem, VAddr pool) {
    return mem.Read<u64>(pool + nvn_off::kPoolSize);
}

i32 NvnRuntime::MemoryPoolGetFlags(const GuestMemCallbacks& mem, VAddr pool) {
    return mem.Read<i32>(pool + nvn_off::kPoolFlags) & 0x1FFFFF;
}

i32 NvnRuntime::MemoryPoolMapVirtual(const GuestMemCallbacks& mem, VAddr virtual_pool, i32, VAddr) {
    return mem.Read<i32>(virtual_pool + nvn_off::kPoolType) == 1 ? 1 : 0;
}

// ============================================================================
// Buffer API
// ============================================================================

void NvnRuntime::BufferBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device) {
    mem.Write<u64>(builder + nvn_off::kBufBuilderDevice, device);
}

void NvnRuntime::BufferBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder) {
    mem.Write<u64>(builder + nvn_off::kBufBuilderPool, 0);
    mem.Write<u64>(builder + nvn_off::kBufBuilderOffset, 0);
    mem.Write<u64>(builder + nvn_off::kBufBuilderSize, 0);
}

void NvnRuntime::BufferBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr pool, u64 offset, u64 size) {
    mem.Write<u64>(builder + nvn_off::kBufBuilderPool, pool);
    mem.Write<u64>(builder + nvn_off::kBufBuilderOffset, offset);
    mem.Write<u64>(builder + nvn_off::kBufBuilderSize, size);
}

VAddr NvnRuntime::BufferBuilderGetDevice(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kBufBuilderDevice);
}

VAddr NvnRuntime::BufferBuilderGetMemoryPool(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kBufBuilderPool);
}

u64 NvnRuntime::BufferBuilderGetMemoryOffset(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kBufBuilderOffset);
}

u64 NvnRuntime::BufferBuilderGetSize(const GuestMemCallbacks& mem, VAddr builder) {
    return mem.Read<u64>(builder + nvn_off::kBufBuilderSize);
}

i32 NvnRuntime::BufferInitialize(const GuestMemCallbacks& mem, VAddr buffer, VAddr builder) {
    const VAddr pool = mem.Read<u64>(builder + nvn_off::kBufBuilderPool);
    const u64 offset = mem.Read<u64>(builder + nvn_off::kBufBuilderOffset);
    const u64 size = mem.Read<u64>(builder + nvn_off::kBufBuilderSize);
    if (pool == 0) return 0;

    const u64 gpu_addr = mem.Read<u64>(pool + nvn_off::kPoolGpuAddr) + offset;
    mem.Write<u64>(buffer + nvn_off::kBufDevice, mem.Read<u64>(builder + nvn_off::kBufBuilderDevice));
    mem.Write<u64>(buffer + nvn_off::kBufPool, pool);
    mem.Write<u64>(buffer + nvn_off::kBufOffset, offset);
    mem.Write<u64>(buffer + nvn_off::kBufSize, size);
    mem.Write<u64>(buffer + nvn_off::kBufGpuAddr, gpu_addr);
    mem.Write<u64>(buffer + nvn_off::kBufDebugId, debug_id_counter_++);
    return 1;
}

void NvnRuntime::BufferFinalize(const GuestMemCallbacks&, VAddr) {}

VAddr NvnRuntime::BufferMap(const GuestMemCallbacks& mem, VAddr buffer) {
    const VAddr pool = mem.Read<u64>(buffer + nvn_off::kBufPool);
    if (pool == 0 || (mem.Read<i32>(pool + nvn_off::kPoolFlags) & kNvnPoolCpuNoAccess)) {
        return 0;
    }
    const VAddr storage = mem.Read<u64>(pool + nvn_off::kPoolStorage);
    return storage != 0 ? (storage + mem.Read<u64>(buffer + nvn_off::kBufOffset)) : 0;
}

u64 NvnRuntime::BufferGetAddress(const GuestMemCallbacks& mem, VAddr buffer) {
    return mem.Read<u64>(buffer + nvn_off::kBufGpuAddr);
}

u64 NvnRuntime::BufferGetSize(const GuestMemCallbacks& mem, VAddr buffer) {
    return mem.Read<u64>(buffer + nvn_off::kBufSize);
}

VAddr NvnRuntime::BufferGetMemoryPool(const GuestMemCallbacks& mem, VAddr buffer) {
    return mem.Read<u64>(buffer + nvn_off::kBufPool);
}

u64 NvnRuntime::BufferGetMemoryOffset(const GuestMemCallbacks& mem, VAddr buffer) {
    return mem.Read<u64>(buffer + nvn_off::kBufOffset);
}

void NvnRuntime::BufferFlushMappedRange(const GuestMemCallbacks& mem, VAddr buffer, u64 offset, u64 size) {
    const VAddr pool = mem.Read<u64>(buffer + nvn_off::kBufPool);
    const u64 base_off = mem.Read<u64>(buffer + nvn_off::kBufOffset);
    if (pool != 0) {
        MemoryPoolFlushMappedRange(mem, pool, base_off + offset, size);
    }
}

void NvnRuntime::BufferInvalidateMappedRange(const GuestMemCallbacks&, VAddr, u64, u64) {}

u64 NvnRuntime::BufferGetDebugID(const GuestMemCallbacks& mem, VAddr buffer) {
    return mem.Read<u64>(buffer + nvn_off::kBufDebugId);
}

// ============================================================================
// Texture & TextureView API
// ============================================================================

void NvnRuntime::ComputeTextureLayoutFromBuilder(
    const GuestMemCallbacks& mem, VAddr builder,
    u64& out_size, u64& out_align,
    u32& out_gob_y, u32& out_gob_z, u32& out_layer_size, bool& out_pitch) const {
    const i32 flags = mem.Read<i32>(builder + nvn_off::kTexBuilderFlags);
    const i32 target = mem.Read<i32>(builder + nvn_off::kTexBuilderTarget);
    const i32 w = mem.Read<i32>(builder + nvn_off::kTexBuilderWidth);
    const i32 h = mem.Read<i32>(builder + nvn_off::kTexBuilderHeight);
    const i32 d = mem.Read<i32>(builder + nvn_off::kTexBuilderDepth);
    const i32 levels = mem.Read<i32>(builder + nvn_off::kTexBuilderLevels);
    const i32 fmt_id = mem.Read<i32>(builder + nvn_off::kTexBuilderFormat);
    const i32 samples = mem.Read<i32>(builder + nvn_off::kTexBuilderSamples);
    const i32 stride = mem.Read<i32>(builder + nvn_off::kTexBuilderStride);
    const u16 packaged = mem.Read<u16>(builder + nvn_off::kTexBuilderLayout);

    const NvnFormatInfo& fmt = GetNvnFormatInfo(fmt_id);
    const u32 bpb = std::max(1u, fmt.bytes_per_block);

    if (target == kNvnTargetBuffer) {
        out_pitch = true;
        out_gob_y = 0; out_gob_z = 0;
        out_size = static_cast<u64>(std::max(1, w)) * bpb;
        out_align = bpb == 12 ? 4 : bpb;
        out_layer_size = static_cast<u32>(out_size);
        return;
    }

    if (flags & (kNvnTexFlagLinear | kNvnTexFlagLinearRenderTarget)) {
        out_pitch = true;
        out_gob_y = 0; out_gob_z = 0;
        const u32 eff_stride = stride > 0 ? static_cast<u32>(stride) : (static_cast<u32>(std::max(1, w)) * bpb);
        out_size = static_cast<u64>(eff_stride) * static_cast<u64>(std::max(1, h));
        out_align = (flags & kNvnTexFlagLinearRenderTarget) ? 128 : 32;
        out_layer_size = static_cast<u32>(out_size);
        return;
    }

    out_pitch = false;
    u32 uw = 1, uh = 1, ud = 1, ulayers = 1, ulevels = 1;
    GetTexStorageExtents(target, w, h, d, levels, uw, uh, ud, ulayers, ulevels);
    u32 sx = 1, sy = 1;
    GetSampleGrid(samples, sx, sy);
    uw *= sx;
    uh *= sy;

    u32 gob_y = 0;
    u32 gob_z = 0;
    u32 tile_x = 0;
    if (flags & kNvnTexFlagVideoDecode) {
        gob_y = 1;
    } else if (packaged & 1u) {
        gob_y = (packaged >> 4) & 0xFu;
        gob_z = (packaged >> 8) & 0xFu;
        tile_x = (packaged >> 12) & 0xFu;
    } else if (target == kNvnTarget3D) {
        gob_y = 0;
        gob_z = GetOptimalGobZLog2(ud);
    } else {
        gob_y = GetOptimalGobYLog2(DivRoundUp(uh, std::max(1u, fmt.block_height)));
    }

    BlockLinearSizeInfo sz = CalculateBlockLinearSize(
        uw, uh, ud, ulevels, ulayers,
        fmt.block_width, fmt.block_height, bpb,
        1u << gob_y, 1u << gob_z, 1u << tile_x);

    if ((flags & kNvnTexFlagMinimalLayout) && (gob_y | gob_z) != 0 && (packaged & 1u) == 0) {
        BlockLinearSizeInfo min_sz = CalculateBlockLinearSize(
            uw, uh, ud, ulevels, ulayers,
            fmt.block_width, fmt.block_height, bpb, 1, 1, 1);
        if (min_sz.layer_size != sz.layer_size) {
            sz = std::move(min_sz);
            gob_y = 0;
            gob_z = 0;
        }
    }

    const bool special = fmt.IsDepthStencil() ||
                         ((flags & kNvnTexFlagCompressible) != 0 && !fmt.IsCompressed() && bpb >= 4);

    out_gob_y = gob_y;
    out_gob_z = gob_z;
    out_layer_size = sz.layer_size;
    out_size = special ? AlignUpU64(sz.total_size, 0x10000ULL) : sz.total_size;
    out_align = special ? 0x10000ULL : 512ULL;
}

void NvnRuntime::TextureBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device) {
    mem.Write<u64>(builder + nvn_off::kTexBuilderDevice, device);
}

void NvnRuntime::TextureBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder) {
    mem.Write<u64>(builder + nvn_off::kTexBuilderPool, 0);
    mem.Write<u64>(builder + nvn_off::kTexBuilderOffset, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderFlags, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderTarget, kNvnTarget2D);
    mem.Write<i32>(builder + nvn_off::kTexBuilderWidth, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderHeight, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderDepth, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderLevels, 1);
    mem.Write<i32>(builder + nvn_off::kTexBuilderFormat, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderSamples, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderSwizzle + 0, 2);
    mem.Write<i32>(builder + nvn_off::kTexBuilderSwizzle + 4, 3);
    mem.Write<i32>(builder + nvn_off::kTexBuilderSwizzle + 8, 4);
    mem.Write<i32>(builder + nvn_off::kTexBuilderSwizzle + 12, 5);
    mem.Write<i32>(builder + nvn_off::kTexBuilderDsMode, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderLayout, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderStride, 0);
    mem.Write<i32>(builder + nvn_off::kTexBuilderGlName, 0);
    mem.Write<u64>(builder + nvn_off::kTexBuilderPkgData, 0);
}

void NvnRuntime::TextureBuilderSetFlags(const GuestMemCallbacks& mem, VAddr b, i32 flags) { mem.Write<i32>(b + nvn_off::kTexBuilderFlags, flags); }
void NvnRuntime::TextureBuilderSetTarget(const GuestMemCallbacks& mem, VAddr b, i32 target) { mem.Write<i32>(b + nvn_off::kTexBuilderTarget, target); }
void NvnRuntime::TextureBuilderSetWidth(const GuestMemCallbacks& mem, VAddr b, i32 w) { mem.Write<i32>(b + nvn_off::kTexBuilderWidth, w); }
void NvnRuntime::TextureBuilderSetHeight(const GuestMemCallbacks& mem, VAddr b, i32 h) { mem.Write<i32>(b + nvn_off::kTexBuilderHeight, h); }
void NvnRuntime::TextureBuilderSetDepth(const GuestMemCallbacks& mem, VAddr b, i32 d) { mem.Write<i32>(b + nvn_off::kTexBuilderDepth, d); }

void NvnRuntime::TextureBuilderSetSize1D(const GuestMemCallbacks& mem, VAddr b, i32 w) {
    mem.Write<i32>(b + nvn_off::kTexBuilderWidth, w);
    mem.Write<i32>(b + nvn_off::kTexBuilderHeight, 1);
    mem.Write<i32>(b + nvn_off::kTexBuilderDepth, 1);
}

void NvnRuntime::TextureBuilderSetSize2D(const GuestMemCallbacks& mem, VAddr b, i32 w, i32 h) {
    mem.Write<i32>(b + nvn_off::kTexBuilderWidth, w);
    mem.Write<i32>(b + nvn_off::kTexBuilderHeight, h);
    mem.Write<i32>(b + nvn_off::kTexBuilderDepth, 1);
}

void NvnRuntime::TextureBuilderSetSize3D(const GuestMemCallbacks& mem, VAddr b, i32 w, i32 h, i32 d) {
    mem.Write<i32>(b + nvn_off::kTexBuilderWidth, w);
    mem.Write<i32>(b + nvn_off::kTexBuilderHeight, h);
    mem.Write<i32>(b + nvn_off::kTexBuilderDepth, d);
}

void NvnRuntime::TextureBuilderSetLevels(const GuestMemCallbacks& mem, VAddr b, i32 levels) { mem.Write<i32>(b + nvn_off::kTexBuilderLevels, levels); }
void NvnRuntime::TextureBuilderSetFormat(const GuestMemCallbacks& mem, VAddr b, i32 format) { mem.Write<i32>(b + nvn_off::kTexBuilderFormat, format); }
void NvnRuntime::TextureBuilderSetSamples(const GuestMemCallbacks& mem, VAddr b, i32 samples) { mem.Write<i32>(b + nvn_off::kTexBuilderSamples, samples); }

void NvnRuntime::TextureBuilderSetSwizzle(const GuestMemCallbacks& mem, VAddr b, i32 r, i32 g, i32 bl, i32 a) {
    mem.Write<i32>(b + nvn_off::kTexBuilderSwizzle + 0, r);
    mem.Write<i32>(b + nvn_off::kTexBuilderSwizzle + 4, g);
    mem.Write<i32>(b + nvn_off::kTexBuilderSwizzle + 8, bl);
    mem.Write<i32>(b + nvn_off::kTexBuilderSwizzle + 12, a);
}

void NvnRuntime::TextureBuilderSetDepthStencilMode(const GuestMemCallbacks& mem, VAddr b, i32 mode) { mem.Write<i32>(b + nvn_off::kTexBuilderDsMode, mode); }

void NvnRuntime::TextureBuilderSetStorage(const GuestMemCallbacks& mem, VAddr b, VAddr pool, u64 offset) {
    mem.Write<u64>(b + nvn_off::kTexBuilderPool, pool);
    mem.Write<u64>(b + nvn_off::kTexBuilderOffset, offset);
}

void NvnRuntime::TextureBuilderSetStride(const GuestMemCallbacks& mem, VAddr b, u64 stride) { mem.Write<i32>(b + nvn_off::kTexBuilderStride, static_cast<i32>(stride)); }
void NvnRuntime::TextureBuilderSetPackagedTextureData(const GuestMemCallbacks& mem, VAddr b, VAddr data) { mem.Write<u64>(b + nvn_off::kTexBuilderPkgData, data); }

void NvnRuntime::TextureBuilderSetPackagedTextureLayout(const GuestMemCallbacks& mem, VAddr b, VAddr layout) {
    const u16 val = layout != 0 ? static_cast<u16>(1u | ((mem.Read<u16>(layout) & 0xFFFu) << 4)) : 0u;
    mem.Write<u16>(b + nvn_off::kTexBuilderLayout, val);
}

u64 NvnRuntime::TextureBuilderGetStorageSize(const GuestMemCallbacks& mem, VAddr builder) {
    u64 sz = 0, align = 512;
    u32 gy = 0, gz = 0, ls = 0;
    bool pitch = false;
    ComputeTextureLayoutFromBuilder(mem, builder, sz, align, gy, gz, ls, pitch);
    return sz;
}

u64 NvnRuntime::TextureBuilderGetStorageAlignment(const GuestMemCallbacks& mem, VAddr builder) {
    u64 sz = 0, align = 512;
    u32 gy = 0, gz = 0, ls = 0;
    bool pitch = false;
    ComputeTextureLayoutFromBuilder(mem, builder, sz, align, gy, gz, ls, pitch);
    return align;
}

static i32 StorageClassOf(i32 flags, i32 target) {
    if (target == kNvnTargetBuffer || (flags & (kNvnTexFlagLinear | kNvnTexFlagLinearRenderTarget))) {
        return 0x100;  // Pitch
    }
    return 0x1FE;  // Generic16Bx2 Block Linear
}

i32 NvnRuntime::TextureBuilderGetStorageClass(const GuestMemCallbacks& mem, VAddr builder) {
    return StorageClassOf(mem.Read<i32>(builder + nvn_off::kTexBuilderFlags),
                          mem.Read<i32>(builder + nvn_off::kTexBuilderTarget));
}

i32 NvnRuntime::TextureGetStorageClass(const GuestMemCallbacks& mem, VAddr t) {
    return StorageClassOf(mem.Read<i32>(t + nvn_off::kTexFlags), mem.Read<i32>(t + nvn_off::kTexTarget));
}

u64 NvnRuntime::TextureBuilderGetZCullStorageSize(const GuestMemCallbacks& mem, VAddr builder) {
    const i32 fmt_id = mem.Read<i32>(builder + nvn_off::kTexBuilderFormat);
    if (!GetNvnFormatInfo(fmt_id).IsDepthStencil()) return 0;
    const u32 w = static_cast<u32>(std::max(1, mem.Read<i32>(builder + nvn_off::kTexBuilderWidth)));
    const u32 h = static_cast<u32>(std::max(1, mem.Read<i32>(builder + nvn_off::kTexBuilderHeight)));
    const u64 sz = static_cast<u64>(DivRoundUp(w, 16u)) * DivRoundUp(h, 16u) * 4ULL;
    return AlignUpU64(sz + 0x100ULL, 0x100ULL);
}

i32 NvnRuntime::TextureInitialize(const GuestMemCallbacks& mem, VAddr texture, VAddr builder) {
    u64 storage_size = 0, align = 512;
    u32 gob_y = 0, gob_z = 0, layer_size = 0;
    bool is_pitch = false;
    ComputeTextureLayoutFromBuilder(mem, builder, storage_size, align, gob_y, gob_z, layer_size, is_pitch);

    const VAddr device = mem.Read<u64>(builder + nvn_off::kTexBuilderDevice);
    const VAddr pool = mem.Read<u64>(builder + nvn_off::kTexBuilderPool);
    const u64 offset = mem.Read<u64>(builder + nvn_off::kTexBuilderOffset);
    const i32 flags = mem.Read<i32>(builder + nvn_off::kTexBuilderFlags);
    const i32 target = mem.Read<i32>(builder + nvn_off::kTexBuilderTarget);
    const i32 w = mem.Read<i32>(builder + nvn_off::kTexBuilderWidth);
    const i32 h = mem.Read<i32>(builder + nvn_off::kTexBuilderHeight);
    const i32 d = mem.Read<i32>(builder + nvn_off::kTexBuilderDepth);
    const i32 levels = mem.Read<i32>(builder + nvn_off::kTexBuilderLevels);
    const i32 fmt_id = mem.Read<i32>(builder + nvn_off::kTexBuilderFormat);
    const i32 samples = mem.Read<i32>(builder + nvn_off::kTexBuilderSamples);
    const i32 stride = mem.Read<i32>(builder + nvn_off::kTexBuilderStride);

    u32 uw = 1, uh = 1, ud = 1, ulayers = 1, ulevels = 1;
    GetTexStorageExtents(target, w, h, d, levels, uw, uh, ud, ulayers, ulevels);

    const u32 pool_id = pool != 0 ? mem.Read<u32>(pool + nvn_off::kPoolHostId) : 0;
    const u64 gpu_addr = pool != 0 ? (mem.Read<u64>(pool + nvn_off::kPoolGpuAddr) + offset) : 0;
    const VAddr pool_storage = pool != 0 ? mem.Read<u64>(pool + nvn_off::kPoolStorage) : 0;
    const VAddr cpu_va = pool_storage != 0 ? (pool_storage + offset) : 0;
    const PAddr ram_off = cpu_va != 0 ? mem.Translate(cpu_va) : 0;
    u8 swizzle[4] = {2, 3, 4, 5};
    for (u32 i = 0; i < 4; ++i) {
        swizzle[i] = static_cast<u8>(mem.Read<i32>(builder + nvn_off::kTexBuilderSwizzle + i * 4));
    }

    // Deduplicate against an existing live texture backed by the exact same pool storage and
    // layout (e.g. engines such as agl creating transient stack NVNtexture wrappers every frame
    // around live render targets or BNTX textures). Never destroy any unrelated prior host ID
    // left in uninitialized/reused stack memory; NVNtextureInitialize takes uninitialized storage
    // and destruction only happens via nvnTextureFinalize / nvnMemoryPoolFinalize.
    const u32 matched_id = FindMatchingPoolTexture(
        pool_id, offset, uw, uh, ud, ulevels, ulayers, fmt_id, target, is_pitch, swizzle);

    const bool reused_existing = (matched_id != 0);
    const u32 tex_id = reused_existing ? matched_id : next_tex_id_++;

    mem.WriteZeroes(texture, 0x80);
    mem.Write<u64>(texture + nvn_off::kTexDevice, device);
    mem.Write<u64>(texture + nvn_off::kTexPool, pool);
    mem.Write<u64>(texture + nvn_off::kTexOffset, offset);
    mem.Write<u64>(texture + nvn_off::kTexAddress, gpu_addr);
    mem.Write<u64>(texture + nvn_off::kTexStorageSize, storage_size);
    mem.Write<i32>(texture + nvn_off::kTexFlags, flags);
    mem.Write<i32>(texture + nvn_off::kTexTarget, target);
    mem.Write<i32>(texture + nvn_off::kTexWidth, static_cast<i32>(uw));
    mem.Write<i32>(texture + nvn_off::kTexHeight, static_cast<i32>(uh));
    mem.Write<i32>(texture + nvn_off::kTexDepth, target == kNvnTarget3D ? static_cast<i32>(ud) : static_cast<i32>(ulayers));
    mem.Write<i32>(texture + nvn_off::kTexLevels, static_cast<i32>(ulevels));
    mem.Write<i32>(texture + nvn_off::kTexFormat, fmt_id);
    mem.Write<i32>(texture + nvn_off::kTexSamples, samples);
    for (u32 i = 0; i < 4; ++i) {
        mem.Write<u8>(texture + nvn_off::kTexSwizzle + i, swizzle[i]);
    }
    mem.Write<i32>(texture + nvn_off::kTexDsMode, mem.Read<i32>(builder + nvn_off::kTexBuilderDsMode));
    mem.Write<i32>(texture + nvn_off::kTexStride, stride);
    mem.Write<u8>(texture + nvn_off::kTexGobY, static_cast<u8>(gob_y));
    mem.Write<u8>(texture + nvn_off::kTexGobZ, static_cast<u8>(gob_z));
    mem.Write<u32>(texture + nvn_off::kTexLayerSize, layer_size);
    mem.Write<u64>(texture + nvn_off::kTexDebugId, debug_id_counter_++);
    mem.Write<u32>(texture + nvn_off::kTexHostId, tex_id);

    const VAddr pkg = mem.Read<u64>(builder + nvn_off::kTexBuilderPkgData);
    if (reused_existing) {
        if (auto tit = textures_.find(tex_id); tit != textures_.end()) {
            if (tit->second.finalized_by_guest) {
                tit->second.finalized_by_guest = false;
                tit->second.guest_tex_obj = texture;
            }
            if (pkg != 0 && cpu_va != 0 && storage_size > 0) {
                std::vector<u8> tmp(static_cast<size_t>(storage_size));
                if (mem.ReadBytes(pkg, tmp.data(), tmp.size())) {
                    mem.WriteBytes(cpu_va, tmp.data(), tmp.size());
                    tit->second.dirty_from_uncached_bind = false;
                    MarkTextureDirty(tit->second);
                }
            } else if (!tit->second.gpu_rendered && !tit->second.host_video_owned &&
                       cpu_va != 0 && storage_size > 0 && (flags & kNvnTexFlagDisplay) == 0) {
                if (!tit->second.dirty_upload) {
                    tit->second.dirty_from_uncached_bind = true;
                }
                MarkTextureDirty(tit->second);
            }
        }
        return 1;
    }

    NvnTextureInfo info{};
    info.tex_id = tex_id;
    info.pool_id = pool_id;
    info.guest_tex_obj = texture;
    info.pool_offset = offset;
    info.gpu_va = gpu_addr;
    info.cpu_va = cpu_va;
    info.guest_ram_offset = ram_off;
    info.storage_size = storage_size;
    info.width = uw;
    info.samples = samples;
    info.height = uh;
    info.depth = ud;
    info.levels = ulevels;
    info.layers = ulayers;
    info.nvn_format = fmt_id;
    info.gpu_format = NvnFormatToGpuFormat(fmt_id);
    info.nvn_target = target;
    info.gpu_target = NvnTargetToGpuTarget(target);
    info.flags = flags;
    info.stride = static_cast<u32>(std::max(0, stride));
    info.gob_y_log2 = gob_y;
    info.gob_z_log2 = gob_z;
    info.layer_size = layer_size;
    info.is_pitch = is_pitch;
    for (u32 i = 0; i < 4; ++i) {
        info.swizzle[i] = swizzle[i];
    }

    const bool from_shared_pool =
        (pool_id != 0 && pools_.count(pool_id) != 0 && pools_.at(pool_id).is_shared_buffer);

    // Copy packaged data if provided
    if (pkg != 0 && cpu_va != 0 && storage_size > 0) {
        std::vector<u8> tmp(static_cast<size_t>(storage_size));
        if (mem.ReadBytes(pkg, tmp.data(), tmp.size())) {
            mem.WriteBytes(cpu_va, tmp.data(), tmp.size());
            info.dirty_upload = true;
        }
    } else if (cpu_va != 0 && storage_size > 0 &&
               (from_shared_pool || (flags & kNvnTexFlagDisplay) == 0)) {
        // Pre-populated memory pools (e.g. BNTX archives and VI shared-buffer capture slots)
        // already hold swizzled texels in unified RAM. Presentation slots are cleared when
        // bound as render targets in SetRenderTargets.
        info.dirty_upload = true;
        info.initial_pool_upload = true;
    }

    const bool want_dirty = info.dirty_upload;
    info.host_created = false;
    info.dirty_upload = want_dirty;
    info.in_dirty_list = false;
    textures_[tex_id] = info;
    RegisterTextureInPoolIndex(info.pool_id, tex_id);

    return 1;
}

u32 NvnRuntime::FindMatchingPoolTexture(
    u32 pool_id, u64 pool_offset, u32 width, u32 height, u32 depth,
    u32 levels, u32 layers, i32 nvn_format, i32 nvn_target,
    bool is_pitch, const u8 swizzle[4]) const {
    if (pool_id == 0) {
        return 0;
    }
    auto pit = textures_by_pool_.find(pool_id);
    if (pit == textures_by_pool_.end()) {
        return 0;
    }
    for (u32 tid : pit->second) {
        auto tit = textures_.find(tid);
        if (tit == textures_.end()) continue;
        const NvnTextureInfo& t = tit->second;
        if (t.base_tex_id != 0) continue;
        if (t.pool_offset == pool_offset &&
            t.width == width &&
            t.height == height &&
            t.depth == depth &&
            t.levels == levels &&
            t.layers == layers &&
            t.nvn_format == nvn_format &&
            t.nvn_target == nvn_target &&
            t.is_pitch == is_pitch &&
            t.swizzle[0] == swizzle[0] &&
            t.swizzle[1] == swizzle[1] &&
            t.swizzle[2] == swizzle[2] &&
            t.swizzle[3] == swizzle[3]) {
            return tid;
        }
    }
    return 0;
}

void NvnRuntime::DestroyTextureById(u32 tex_id) {
    auto tit = textures_.find(tex_id);
    if (tit == textures_.end()) {
        return;
    }
    std::vector<u32> alias_ids;
    for (const auto& [tid, tinfo] : textures_) {
        if (tinfo.base_tex_id == tex_id) {
            alias_ids.push_back(tid);
        }
    }
    for (u32 aid : alias_ids) {
        bool alias_host_created = false;
        if (auto ait = textures_.find(aid); ait != textures_.end()) {
            alias_host_created = ait->second.host_created;
            UnregisterTextureFromPoolIndex(ait->second.pool_id, aid);
            textures_.erase(ait);
        }
        if (alias_host_created) {
            cmd_writer_.EmitDestroyTexture(aid);
        }
        tex_gpu_redirects_.erase(aid);
    }
    for (auto it = tex_gpu_redirects_.begin(); it != tex_gpu_redirects_.end(); ) {
        if (it->first == tex_id || it->second == tex_id) {
            it = tex_gpu_redirects_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = tex_view_aliases_.begin(); it != tex_view_aliases_.end(); ) {
        const u32 target_id = it->second;
        if (target_id == tex_id || textures_.find(target_id) == textures_.end()) {
            it = tex_view_aliases_.erase(it);
        } else {
            ++it;
        }
    }
    const u32 owner_pool = tit->second.pool_id;
    const bool was_host_created = tit->second.host_created;
    UnregisterTextureFromPoolIndex(owner_pool, tex_id);
    textures_.erase(tit);
    if (was_host_created) {
        cmd_writer_.EmitDestroyTexture(tex_id);
    }
}

void NvnRuntime::EmitCreateTextureForInfo(const NvnTextureInfo& info) {
    GpuCmdCreateTexture pkt{};
    pkt.tex_id = info.tex_id;
    pkt.pool_id = info.pool_id;
    pkt.pool_offset = info.pool_offset;
    pkt.width = info.width;
    pkt.height = info.height;
    pkt.depth = info.depth;
    pkt.levels = info.levels;
    pkt.layers = info.layers;
    pkt.format = static_cast<u32>(info.gpu_format);
    pkt.target = info.gpu_target;
    u32 packed_flags = static_cast<u32>(info.flags) & 0xFFFFu;
    const bool non_identity_swizzle =
        info.swizzle[0] != 2 || info.swizzle[1] != 3 || info.swizzle[2] != 4 || info.swizzle[3] != 5;
    if (non_identity_swizzle) {
        packed_flags |= (1u << 31) |
                        ((static_cast<u32>(info.swizzle[0]) & 7u) << 16) |
                        ((static_cast<u32>(info.swizzle[1]) & 7u) << 19) |
                        ((static_cast<u32>(info.swizzle[2]) & 7u) << 22) |
                        ((static_cast<u32>(info.swizzle[3]) & 7u) << 25);
    }
    pkt.flags = packed_flags;
    cmd_writer_.EmitCreateTexture(pkt);
}

u32 NvnRuntime::EnsureTextureAlive(const GuestMemCallbacks& mem, VAddr texture) {
    if (texture == 0) {
        return 0;
    }
    const u32 existing_id = mem.Read<u32>(texture + nvn_off::kTexHostId);
    if (existing_id != 0 && textures_.find(existing_id) != textures_.end()) {
        return existing_id;
    }
    // Recover bitwise-moved NVNtexture descriptors whose original source struct was finalized.
    const i32 fmt_id = mem.Read<i32>(texture + nvn_off::kTexFormat);
    const i32 w = mem.Read<i32>(texture + nvn_off::kTexWidth);
    const i32 h = mem.Read<i32>(texture + nvn_off::kTexHeight);
    if (fmt_id <= 0 || w <= 0 || h <= 0) {
        return 0;
    }
    const VAddr pool = mem.Read<u64>(texture + nvn_off::kTexPool);
    const u64 offset = mem.Read<u64>(texture + nvn_off::kTexOffset);
    const u64 gpu_addr = mem.Read<u64>(texture + nvn_off::kTexAddress);
    const u64 storage_size = mem.Read<u64>(texture + nvn_off::kTexStorageSize);
    const i32 flags = mem.Read<i32>(texture + nvn_off::kTexFlags);
    const i32 target = mem.Read<i32>(texture + nvn_off::kTexTarget);
    const i32 d = mem.Read<i32>(texture + nvn_off::kTexDepth);
    const i32 levels = mem.Read<i32>(texture + nvn_off::kTexLevels);
    const i32 samples = mem.Read<i32>(texture + nvn_off::kTexSamples);
    const i32 stride = mem.Read<i32>(texture + nvn_off::kTexStride);
    const u32 gob_y = mem.Read<u8>(texture + nvn_off::kTexGobY);
    const u32 gob_z = mem.Read<u8>(texture + nvn_off::kTexGobZ);
    const u32 layer_size = mem.Read<u32>(texture + nvn_off::kTexLayerSize);

    u32 uw = 1, uh = 1, ud = 1, ulayers = 1, ulevels = 1;
    GetTexStorageExtents(target, w, h, d, levels, uw, uh, ud, ulayers, ulevels);

    const u32 pool_id = pool != 0 ? mem.Read<u32>(pool + nvn_off::kPoolHostId) : 0;
    const VAddr pool_storage = pool != 0 ? mem.Read<u64>(pool + nvn_off::kPoolStorage) : 0;
    const VAddr cpu_va = pool_storage != 0 ? (pool_storage + offset) : 0;
    const PAddr ram_off = cpu_va != 0 ? mem.Translate(cpu_va) : 0;
    const bool is_pitch =
        (target == kNvnTargetBuffer) ||
        ((flags & (kNvnTexFlagLinear | kNvnTexFlagLinearRenderTarget)) != 0);
    u8 swizzle[4] = {2, 3, 4, 5};
    for (u32 i = 0; i < 4; ++i) {
        swizzle[i] = mem.Read<u8>(texture + nvn_off::kTexSwizzle + i);
    }

    if (const u32 matched_id = FindMatchingPoolTexture(
            pool_id, offset, uw, uh, ud, ulevels, ulayers, fmt_id, target, is_pitch, swizzle);
        matched_id != 0) {
        mem.Write<u32>(texture + nvn_off::kTexHostId, matched_id);
        return matched_id;
    }

    const u32 tex_id = (existing_id != 0 && existing_id < next_tex_id_) ? existing_id : next_tex_id_++;
    mem.Write<u32>(texture + nvn_off::kTexHostId, tex_id);

    NvnTextureInfo info{};
    info.tex_id = tex_id;
    info.pool_id = pool_id;
    info.guest_tex_obj = texture;
    info.pool_offset = offset;
    info.gpu_va = gpu_addr;
    info.cpu_va = cpu_va;
    info.guest_ram_offset = ram_off;
    info.storage_size = storage_size;
    info.width = uw;
    info.samples = samples;
    info.height = uh;
    info.depth = ud;
    info.levels = ulevels;
    info.layers = ulayers;
    info.nvn_format = fmt_id;
    info.gpu_format = NvnFormatToGpuFormat(fmt_id);
    info.nvn_target = target;
    info.gpu_target = NvnTargetToGpuTarget(target);
    info.flags = flags;
    info.stride = static_cast<u32>(std::max(0, stride));
    info.gob_y_log2 = gob_y;
    info.gob_z_log2 = gob_z;
    info.layer_size = layer_size;
    info.is_pitch = is_pitch;
    for (u32 i = 0; i < 4; ++i) {
        info.swizzle[i] = swizzle[i];
    }

    info.host_created = false;
    textures_[tex_id] = info;
    RegisterTextureInPoolIndex(info.pool_id, tex_id);
    return tex_id;
}

bool NvnRuntime::HasLivePoolSlotRefs(u32 tex_id) const {
    auto tit = textures_.find(tex_id);
    if (tit == textures_.end()) {
        return false;
    }
    if (tit->second.pool_slot_refcount > 0) {
        return true;
    }
    if (tit->second.base_tex_id == 0) {
        for (const auto& [aid, ainfo] : textures_) {
            if (ainfo.base_tex_id == tex_id && ainfo.pool_slot_refcount > 0) {
                return true;
            }
        }
    }
    return false;
}

void NvnRuntime::ReleaseTexturePoolSlotRef(u32 tex_id) {
    if (tex_id == 0) return;
    auto tit = textures_.find(tex_id);
    if (tit == textures_.end()) return;
    if (tit->second.pool_slot_refcount > 0) {
        tit->second.pool_slot_refcount -= 1;
    }
    if (tit->second.pool_slot_refcount > 0) {
        return;
    }
    const u32 base_id = tit->second.base_tex_id;
    if (base_id != 0) {
        if (auto bit = textures_.find(base_id);
            bit != textures_.end() && bit->second.finalized_by_guest && !HasLivePoolSlotRefs(base_id)) {
            DestroyTextureWhenIdle(base_id);
        }
    } else if (tit->second.finalized_by_guest && !HasLivePoolSlotRefs(tex_id)) {
        DestroyTextureWhenIdle(tex_id);
    }
}

void NvnRuntime::DestroyTextureWhenIdle(u32 tex_id) {
    if (HasPendingSubmits()) {
        retired_tex_ids_.push_back(tex_id);
    } else {
        DestroyTextureById(tex_id);
    }
}

void NvnRuntime::DestroyRetiredResources() {
    for (const u32 tex_id : retired_tex_ids_) {
        // The game may have started to use the texture again in the meantime.
        const auto it = textures_.find(tex_id);
        if (it != textures_.end() && it->second.finalized_by_guest && !HasLivePoolSlotRefs(tex_id)) {
            DestroyTextureById(tex_id);
        }
    }
    retired_tex_ids_.clear();
    for (const u32 sampler_id : retired_sampler_ids_) {
        cmd_writer_.EmitDestroySampler(sampler_id);
    }
    retired_sampler_ids_.clear();
}

void NvnRuntime::TextureFinalize(const GuestMemCallbacks& mem, VAddr texture) {
    const u32 tex_id = mem.Read<u32>(texture + nvn_off::kTexHostId);
    if (tex_id == 0) {
        return;
    }
    mem.Write<u32>(texture + nvn_off::kTexHostId, 0);
    auto tit = textures_.find(tex_id);
    if (tit == textures_.end() || tit->second.guest_tex_obj != texture) {
        // NVNtexture is a POD descriptor on Switch hardware; engines such as agl
        // bitwise-copy a live NVNtexture into a temporary wrapper and call
        // nvnTextureFinalize on the copy. Never destroy the original host texture.
        return;
    }
    tit->second.finalized_by_guest = true;
    // On Switch NVN hardware, nvnTexturePoolRegisterTexture copies the hardware TIC into the
    // NVNtexturePool, so finalizing the CPU NVNtexture header must not destroy any texture still
    // referenced by live TexturePool slots (used heavily by qlaunch, overlay, and agl).
    if (!HasLivePoolSlotRefs(tex_id)) {
        DestroyTextureWhenIdle(tex_id);
    }
}

i32   NvnRuntime::TextureGetFlags(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexFlags); }
i32   NvnRuntime::TextureGetTarget(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexTarget); }
i32   NvnRuntime::TextureGetWidth(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexWidth); }
i32   NvnRuntime::TextureGetHeight(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexHeight); }
i32   NvnRuntime::TextureGetDepth(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexDepth); }
i32   NvnRuntime::TextureGetLevels(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexLevels); }
i32   NvnRuntime::TextureGetFormat(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexFormat); }
i32   NvnRuntime::TextureGetSamples(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<i32>(t + nvn_off::kTexSamples); }
u64   NvnRuntime::TextureGetStride(const GuestMemCallbacks& mem, VAddr t) { return static_cast<u64>(mem.Read<i32>(t + nvn_off::kTexStride)); }
u64   NvnRuntime::TextureGetTextureAddress(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<u64>(t + nvn_off::kTexAddress); }
u64   NvnRuntime::TextureGetStorageSize(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<u64>(t + nvn_off::kTexStorageSize); }
VAddr NvnRuntime::TextureGetMemoryPool(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<u64>(t + nvn_off::kTexPool); }
u64   NvnRuntime::TextureGetMemoryOffset(const GuestMemCallbacks& mem, VAddr t) { return mem.Read<u64>(t + nvn_off::kTexOffset); }

void NvnRuntime::TextureWriteTexels(
    const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region, VAddr data,
    i64 row_stride, i64 img_stride) {
    const u32 tex_id = EnsureTextureAlive(mem, texture);
    auto it = textures_.find(tex_id);
    if (it == textures_.end() || it->second.cpu_va == 0 || region == 0 || data == 0) return;
    NvnTextureInfo& info = it->second;

    const u32 x = static_cast<u32>(std::max(0, mem.Read<i32>(region + 0)));
    const u32 y = static_cast<u32>(std::max(0, mem.Read<i32>(region + 4)));
    u32 z = static_cast<u32>(std::max(0, mem.Read<i32>(region + 8)));
    const u32 w = static_cast<u32>(std::max(0, mem.Read<i32>(region + 12)));
    const u32 h = static_cast<u32>(std::max(0, mem.Read<i32>(region + 16)));
    const u32 d = static_cast<u32>(std::max(1, mem.Read<i32>(region + 20)));
    if (w == 0 || h == 0) return;

    u32 level = 0;
    if (view != 0) {
        const u64 word = mem.Read<u64>(view);
        if (word & (1ULL << 56)) level = static_cast<u32>((word >> 32) & 0xFFu);
        if ((word & (1ULL << 57)) && info.nvn_target != kNvnTarget3D) z += static_cast<u32>(word & 0xFFFFu);
    }

    const NvnFormatInfo& fmt = GetNvnFormatInfo(info.nvn_format);
    const u32 bpb = std::max(1u, fmt.bytes_per_block);
    const u32 bw = std::max(1u, fmt.block_width);
    const u32 bh = std::max(1u, fmt.block_height);
    const u32 copy_wb = DivRoundUp(w, bw);
    const u32 copy_hb = DivRoundUp(h, bh);
    const u32 r_stride = row_stride > 0 ? static_cast<u32>(row_stride) : (copy_wb * bpb);
    const u32 i_stride = img_stride > 0 ? static_cast<u32>(img_stride) : (r_stride * copy_hb);
    const size_t lin_total = static_cast<size_t>(i_stride) * d;

    std::vector<u8> linear(lin_total, 0);
    mem.ReadBytes(data, linear.data(), lin_total);

    if (info.is_pitch) {
        const u32 pitch = info.stride > 0 ? info.stride : (info.width * bpb);
        for (u32 row = 0; row < copy_hb; ++row) {
            const u64 dst_va = info.cpu_va + static_cast<u64>(y / bh + row) * pitch + static_cast<u64>(x / bw) * bpb;
            mem.WriteBytes(dst_va, linear.data() + static_cast<size_t>(row) * r_stride, copy_wb * bpb);
        }
    } else if (info.storage_size > 0) {
        std::vector<u8> bl(static_cast<size_t>(info.storage_size), 0);
        mem.ReadBytes(info.cpu_va, bl.data(), bl.size());

        BlockLinearSurfaceDesc desc{};
        desc.width = info.width;
        desc.height = info.height;
        desc.depth = info.depth;
        desc.levels = info.levels;
        desc.layers = info.layers;
        desc.block_width = bw;
        desc.block_height = bh;
        desc.bytes_per_block = bpb;
        desc.gob_blocks_in_y = 1u << info.gob_y_log2;
        desc.gob_blocks_in_z = 1u << info.gob_z_log2;

        CopySubregionBlockLinear(bl, linear, desc, level, x, y, z, w, h, d, r_stride, i_stride, true);
        mem.WriteBytes(info.cpu_va, bl.data(), bl.size());
    }

    info.host_video_owned = false;
    MarkTextureDirty(info);
    for (auto& [aid, ainfo] : textures_) {
        if (ainfo.base_tex_id == tex_id) {
            ainfo.host_video_owned = false;
            MarkTextureDirty(ainfo);
        }
    }
}

void NvnRuntime::TextureReadTexels(
    const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region, VAddr data,
    i64 row_stride, i64 img_stride) {
    const u32 tex_id = EnsureTextureAlive(mem, texture);
    auto it = textures_.find(tex_id);
    if (it == textures_.end() || it->second.cpu_va == 0 || region == 0 || data == 0) return;
    const NvnTextureInfo& info = it->second;

    const u32 x = static_cast<u32>(std::max(0, mem.Read<i32>(region + 0)));
    const u32 y = static_cast<u32>(std::max(0, mem.Read<i32>(region + 4)));
    u32 z = static_cast<u32>(std::max(0, mem.Read<i32>(region + 8)));
    const u32 w = static_cast<u32>(std::max(0, mem.Read<i32>(region + 12)));
    const u32 h = static_cast<u32>(std::max(0, mem.Read<i32>(region + 16)));
    const u32 d = static_cast<u32>(std::max(1, mem.Read<i32>(region + 20)));
    if (w == 0 || h == 0) return;

    u32 level = 0;
    if (view != 0) {
        const u64 word = mem.Read<u64>(view);
        if (word & (1ULL << 56)) level = static_cast<u32>((word >> 32) & 0xFFu);
        if ((word & (1ULL << 57)) && info.nvn_target != kNvnTarget3D) z += static_cast<u32>(word & 0xFFFFu);
    }

    const NvnFormatInfo& fmt = GetNvnFormatInfo(info.nvn_format);
    const u32 bpb = std::max(1u, fmt.bytes_per_block);
    const u32 bw = std::max(1u, fmt.block_width);
    const u32 bh = std::max(1u, fmt.block_height);
    const u32 copy_wb = DivRoundUp(w, bw);
    const u32 copy_hb = DivRoundUp(h, bh);
    const u32 r_stride = row_stride > 0 ? static_cast<u32>(row_stride) : (copy_wb * bpb);
    const u32 i_stride = img_stride > 0 ? static_cast<u32>(img_stride) : (r_stride * copy_hb);
    const size_t lin_total = static_cast<size_t>(i_stride) * d;

    std::vector<u8> linear(lin_total, 0);
    if (info.is_pitch) {
        const u32 pitch = info.stride > 0 ? info.stride : (info.width * bpb);
        for (u32 row = 0; row < copy_hb; ++row) {
            const u64 src_va = info.cpu_va + static_cast<u64>(y / bh + row) * pitch + static_cast<u64>(x / bw) * bpb;
            mem.ReadBytes(src_va, linear.data() + static_cast<size_t>(row) * r_stride, copy_wb * bpb);
        }
    } else if (info.storage_size > 0) {
        std::vector<u8> bl(static_cast<size_t>(info.storage_size), 0);
        mem.ReadBytes(info.cpu_va, bl.data(), bl.size());

        BlockLinearSurfaceDesc desc{};
        desc.width = info.width;
        desc.height = info.height;
        desc.depth = info.depth;
        desc.levels = info.levels;
        desc.layers = info.layers;
        desc.block_width = bw;
        desc.block_height = bh;
        desc.bytes_per_block = bpb;
        desc.gob_blocks_in_y = 1u << info.gob_y_log2;
        desc.gob_blocks_in_z = 1u << info.gob_z_log2;

        CopySubregionBlockLinear(bl, linear, desc, level, x, y, z, w, h, d, r_stride, i_stride, false);
    }

    mem.WriteBytes(data, linear.data(), lin_total);
}

void NvnRuntime::TextureFlushTexels(const GuestMemCallbacks& mem, VAddr texture, VAddr, VAddr) {
    const u32 tex_id = EnsureTextureAlive(mem, texture);
    auto it = textures_.find(tex_id);
    if (it != textures_.end()) MarkTextureDirty(it->second);
}

void NvnRuntime::TextureInvalidateTexels(const GuestMemCallbacks&, VAddr, VAddr, VAddr) {}

i32 NvnRuntime::TextureCompare(const GuestMemCallbacks& mem, VAddr tex_a, VAddr tex_b) {
    u8 a[0x5C]{}, b[0x5C]{};
    mem.ReadBytes(tex_a, a, sizeof(a));
    mem.ReadBytes(tex_b, b, sizeof(b));
    return std::memcmp(a, b, sizeof(a)) == 0 ? 1 : 0;
}

void NvnRuntime::TextureViewSetDefaults(const GuestMemCallbacks& mem, VAddr view) {
    mem.Write<u64>(view, 0);
    mem.Write<u64>(view + 8, 0);
}

void NvnRuntime::TextureViewSetLevels(const GuestMemCallbacks& mem, VAddr view, i32 base_level, i32 num_levels) {
    u64 w = mem.Read<u64>(view);
    w = (w & ~((0xFFFFULL << 32) | (1ULL << 56))) |
        (static_cast<u64>(static_cast<u8>(base_level)) << 32) |
        (static_cast<u64>(static_cast<u8>(num_levels)) << 40) | (1ULL << 56);
    mem.Write<u64>(view, w);
}

void NvnRuntime::TextureViewSetLayers(const GuestMemCallbacks& mem, VAddr view, i32 min_layer, i32 num_layers) {
    u64 w = mem.Read<u64>(view);
    w = (w & ~(0xFFFFFFFFULL | (1ULL << 57))) |
        static_cast<u64>(static_cast<u16>(min_layer)) |
        (static_cast<u64>(static_cast<u16>(num_layers)) << 16) | (1ULL << 57);
    mem.Write<u64>(view, w);
}

void NvnRuntime::TextureViewSetFormat(const GuestMemCallbacks& mem, VAddr view, i32 format) {
    mem.Write<u64>(view, mem.Read<u64>(view) | (1ULL << 58));
    mem.Write<i32>(view + 8, format);
}

void NvnRuntime::TextureViewSetSwizzle(const GuestMemCallbacks& mem, VAddr view, i32 r, i32 g, i32 b, i32 a) {
    mem.Write<u64>(view, mem.Read<u64>(view) | (1ULL << 59));
    const u32 sw = static_cast<u32>(static_cast<u8>(r)) |
                   (static_cast<u32>(static_cast<u8>(g)) << 8) |
                   (static_cast<u32>(static_cast<u8>(b)) << 16) |
                   (static_cast<u32>(static_cast<u8>(a)) << 24);
    mem.Write<u32>(view + 12, sw);
}

void NvnRuntime::TextureViewSetDepthStencilMode(const GuestMemCallbacks& mem, VAddr view, i32 mode) {
    u64 w = mem.Read<u64>(view);
    w = (w & ~((3ULL << 62) | (1ULL << 60))) | (static_cast<u64>(mode & 3) << 62) | (1ULL << 60);
    mem.Write<u64>(view, w);
}

void NvnRuntime::TextureViewSetTarget(const GuestMemCallbacks& mem, VAddr view, i32 target) {
    u64 w = mem.Read<u64>(view);
    w = (w & ~((0xFFULL << 48) | (1ULL << 61))) | (static_cast<u64>(static_cast<u8>(target)) << 48) | (1ULL << 61);
    mem.Write<u64>(view, w);
}

// ============================================================================
// TexturePool API
// ============================================================================

i32 NvnRuntime::TexturePoolInitialize(const GuestMemCallbacks& mem, VAddr tex_pool, VAddr mem_pool, u64 offset, i32 num_descriptors) {
    const u32 id = next_desc_pool_id_++;
    mem.Write<u64>(tex_pool + nvn_off::kDescPoolMemPool, mem_pool);
    mem.Write<u64>(tex_pool + nvn_off::kDescPoolOffset, offset);
    mem.Write<i32>(tex_pool + nvn_off::kDescPoolSize, num_descriptors);
    mem.Write<u32>(tex_pool + nvn_off::kDescPoolHostId, id);

    NvnDescriptorPool dp{};
    dp.pool_host_id = id;
    dp.memory_pool = mem_pool;
    dp.offset = offset;
    dp.capacity = static_cast<u32>(std::max(0, num_descriptors));
    tex_pools_[id] = std::move(dp);
    return 1;
}

void NvnRuntime::TexturePoolFinalize(const GuestMemCallbacks& mem, VAddr tex_pool) {
    const u32 id = mem.Read<u32>(tex_pool + nvn_off::kDescPoolHostId);
    auto it = tex_pools_.find(id);
    if (it == tex_pools_.end()) return;
    std::vector<u32> released;
    released.reserve(it->second.slot_to_resource_id.size());
    for (const auto& [slot, tid] : it->second.slot_to_resource_id) {
        (void)slot;
        if (tid != 0) released.push_back(tid);
    }
    tex_pools_.erase(it);
    for (u32 tid : released) {
        ReleaseTexturePoolSlotRef(tid);
    }
}

void NvnRuntime::TexturePoolRegisterTexture(const GuestMemCallbacks& mem, VAddr tex_pool, i32 slot, VAddr texture, VAddr view) {
    const u32 pool_id = mem.Read<u32>(tex_pool + nvn_off::kDescPoolHostId);
    const u32 base_tex_id = EnsureTextureAlive(mem, texture);
    auto it = tex_pools_.find(pool_id);
    if (it == tex_pools_.end() || slot < 0) {
        return;
    }

    u32 resolved_tex_id = base_tex_id;
    if (base_tex_id != 0) {
        auto tit = textures_.find(base_tex_id);
        if (tit != textures_.end()) {
            NvnTextureInfo& base = tit->second;
            u8 eff_swizzle[4] = {base.swizzle[0], base.swizzle[1], base.swizzle[2], base.swizzle[3]};
            i32 eff_fmt = base.nvn_format;
            i32 eff_target = base.nvn_target;
            u32 eff_min_layer = 0;
            u32 eff_num_layers = base.layers;

            if (view != 0) {
                const u64 word = mem.Read<u64>(view);
                if (word & (1ULL << 59)) {  // ViewHasSwizzle
                    const u32 sw = mem.Read<u32>(view + 12);
                    eff_swizzle[0] = static_cast<u8>(sw & 0xFFu);
                    eff_swizzle[1] = static_cast<u8>((sw >> 8) & 0xFFu);
                    eff_swizzle[2] = static_cast<u8>((sw >> 16) & 0xFFu);
                    eff_swizzle[3] = static_cast<u8>((sw >> 24) & 0xFFu);
                }
                if (word & (1ULL << 58)) {  // ViewHasFormat
                    const i32 vf = mem.Read<i32>(view + 8);
                    if (vf != 0) eff_fmt = vf;
                }
                if (word & (1ULL << 61)) {  // ViewHasTarget
                    eff_target = static_cast<i32>((word >> 48) & 0xFFu);
                }
                if (word & (1ULL << 57)) {  // ViewHasLayers
                    const u32 min_l = static_cast<u32>(word & 0xFFFFu);
                    const u32 num_l = static_cast<u32>((word >> 16) & 0xFFFFu);
                    if (min_l < base.layers) {
                        eff_min_layer = min_l;
                        eff_num_layers = (num_l == 0)
                            ? std::max(1u, base.layers - min_l)
                            : std::min(num_l, base.layers - min_l);
                    }
                }
            }

            const bool differs =
                eff_swizzle[0] != base.swizzle[0] ||
                eff_swizzle[1] != base.swizzle[1] ||
                eff_swizzle[2] != base.swizzle[2] ||
                eff_swizzle[3] != base.swizzle[3] ||
                eff_fmt != base.nvn_format ||
                eff_target != base.nvn_target ||
                eff_min_layer != 0 ||
                eff_num_layers != base.layers;

            if (differs) {
                const u32 sw_packed =
                    (static_cast<u32>(eff_swizzle[0]) & 7u) |
                    ((static_cast<u32>(eff_swizzle[1]) & 7u) << 3) |
                    ((static_cast<u32>(eff_swizzle[2]) & 7u) << 6) |
                    ((static_cast<u32>(eff_swizzle[3]) & 7u) << 9);
                u64 key = 0xcbf29ce484222325ULL;
                auto mix = [&](u64 v) {
                    key ^= v;
                    key *= 0x100000001b3ULL;
                };
                mix(base_tex_id);
                mix(sw_packed);
                mix(static_cast<u32>(eff_fmt));
                mix(static_cast<u32>(eff_target));
                mix((static_cast<u64>(eff_min_layer) << 16) | eff_num_layers);

                bool pool_cpu_no_access = false;
                if (auto pit = pools_.find(base.pool_id); pit != pools_.end()) {
                    pool_cpu_no_access = (pit->second.flags & kNvnPoolCpuNoAccess) != 0;
                }
                const bool is_depth_base = GetNvnFormatInfo(base.nvn_format).IsDepthStencil();
                const bool is_gpu_owned_rt =
                    base.gpu_rendered ||
                    (base.flags & (kNvnTexFlagDisplay | kNvnTexFlagCompressible)) != 0 ||
                    is_depth_base ||
                    (base.uploaded_once && (base.cpu_va == 0 || pool_cpu_no_access));

                if (auto vit = tex_view_aliases_.find(key); vit != tex_view_aliases_.end()) {
                    resolved_tex_id = vit->second;
                } else if (base.registered_count == 0 && !base.uploaded_once &&
                           !base.gpu_rendered && !is_depth_base &&
                           (base.flags & kNvnTexFlagDisplay) == 0 &&
                           eff_min_layer == 0 && eff_num_layers == base.layers) {
                    // First pool registration of an un-uploaded texture: apply view overrides in place
                    // to avoid doubling GPU VRAM and upload bandwidth while preserving view swizzles.
                    for (u32 i = 0; i < 4; ++i) base.swizzle[i] = eff_swizzle[i];
                    base.nvn_format = eff_fmt;
                    base.gpu_format = NvnFormatToGpuFormat(eff_fmt);
                    base.nvn_target = eff_target;
                    base.gpu_target = NvnTargetToGpuTarget(eff_target);
                    if (base.host_created) {
                        EmitCreateTextureForInfo(base);
                    }
                    tex_view_aliases_[key] = base_tex_id;
                    resolved_tex_id = base_tex_id;
                } else if (is_gpu_owned_rt &&
                           eff_min_layer == 0 && eff_num_layers == base.layers) {
                    // A separate GPUTexture alias cannot observe GPU-rendered or GPU-copied contents;
                    // reuse the live base texture rather than sampling an empty duplicate.
                    tex_view_aliases_[key] = base_tex_id;
                    resolved_tex_id = base_tex_id;
                } else {
                    const u32 alias_id = next_tex_id_++;
                    NvnTextureInfo alias = base;
                    alias.tex_id = alias_id;
                    alias.base_tex_id = base_tex_id;
                    alias.registered_count = 1;
                    for (u32 i = 0; i < 4; ++i) alias.swizzle[i] = eff_swizzle[i];
                    alias.nvn_format = eff_fmt;
                    alias.gpu_format = NvnFormatToGpuFormat(eff_fmt);
                    alias.nvn_target = eff_target;
                    alias.gpu_target = NvnTargetToGpuTarget(eff_target);
                    alias.view_min_layer = eff_min_layer;
                    alias.layers = eff_num_layers;
                    alias.host_created = false;
                    alias.uploaded_once = false;
                    alias.last_upload_hash = 0;
                    const bool alias_dirty = (alias.cpu_va != 0 && alias.storage_size > 0);
                    alias.dirty_upload = alias_dirty;
                    alias.in_dirty_list = false;
                    alias.initial_pool_upload = alias_dirty;
                    textures_[alias_id] = alias;
                    RegisterTextureInPoolIndex(alias.pool_id, alias_id);
                    tex_view_aliases_[key] = alias_id;
                    resolved_tex_id = alias_id;
                }
            }
            base.registered_count += 1;
        }
    }

    const u32 slot_u = static_cast<u32>(slot);
    auto& slot_map = it->second.slot_to_resource_id;
    u32 old_tex_id = 0;
    if (auto oit = slot_map.find(slot_u); oit != slot_map.end()) {
        old_tex_id = oit->second;
    }
    slot_map[slot_u] = resolved_tex_id;
    if (resolved_tex_id != old_tex_id) {
        if (resolved_tex_id != 0) {
            if (auto rtit = textures_.find(resolved_tex_id); rtit != textures_.end()) {
                rtit->second.pool_slot_refcount += 1;
            }
        }
        if (old_tex_id != 0) {
            ReleaseTexturePoolSlotRef(old_tex_id);
        }
    }
}

void NvnRuntime::TexturePoolRegisterImage(const GuestMemCallbacks& mem, VAddr tex_pool, i32 slot, VAddr texture, VAddr view) {
    TexturePoolRegisterTexture(mem, tex_pool, slot, texture, view);
}

i32   NvnRuntime::TexturePoolGetSize(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<i32>(p + nvn_off::kDescPoolSize); }
VAddr NvnRuntime::TexturePoolGetMemoryPool(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<u64>(p + nvn_off::kDescPoolMemPool); }
u64   NvnRuntime::TexturePoolGetMemoryOffset(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<u64>(p + nvn_off::kDescPoolOffset); }

// ============================================================================
// Sampler & SamplerPool API
// ============================================================================

void NvnRuntime::SamplerBuilderSetDevice(const GuestMemCallbacks& mem, VAddr b, VAddr dev) { mem.Write<u64>(b + nvn_off::kSampDevice, dev); }

void NvnRuntime::SamplerBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr b) {
    mem.Write<f32>(b + nvn_off::kSampMinLod, 0.0f);
    mem.Write<f32>(b + nvn_off::kSampMaxLod, 1000.0f);
    mem.Write<f32>(b + nvn_off::kSampLodBias, 0.0f);
    mem.Write<f32>(b + nvn_off::kSampMaxAniso, 1.0f);
    mem.Write<f32>(b + nvn_off::kSampLodSnap, 0.0f);
    mem.WriteZeroes(b + nvn_off::kSampBorder, 16);
    mem.Write<u32>(b + nvn_off::kSampPacked, 0x08110111u);
}

void NvnRuntime::SamplerBuilderSetMinMagFilter(const GuestMemCallbacks& mem, VAddr b, i32 min_f, i32 mag_f) {
    u32 p = mem.Read<u32>(b + nvn_off::kSampPacked);
    p = (p & ~0xFF0000u) | (static_cast<u32>(min_f & 0xF) << 16) | (static_cast<u32>(mag_f & 0xF) << 20);
    mem.Write<u32>(b + nvn_off::kSampPacked, p);
}

void NvnRuntime::SamplerBuilderSetWrapMode(const GuestMemCallbacks& mem, VAddr b, i32 s, i32 t, i32 r) {
    u32 p = mem.Read<u32>(b + nvn_off::kSampPacked);
    p = (p & ~0xFFFu) | static_cast<u32>(s & 0xF) | (static_cast<u32>(t & 0xF) << 4) | (static_cast<u32>(r & 0xF) << 8);
    mem.Write<u32>(b + nvn_off::kSampPacked, p);
}

void NvnRuntime::SamplerBuilderSetLodClamp(const GuestMemCallbacks& mem, VAddr b, f32 min_l, f32 max_l) {
    mem.Write<f32>(b + nvn_off::kSampMinLod, min_l);
    mem.Write<f32>(b + nvn_off::kSampMaxLod, max_l);
}

void NvnRuntime::SamplerBuilderSetLodBias(const GuestMemCallbacks& mem, VAddr b, f32 bias) { mem.Write<f32>(b + nvn_off::kSampLodBias, bias); }

void NvnRuntime::SamplerBuilderSetCompare(const GuestMemCallbacks& mem, VAddr b, i32 mode, i32 func) {
    u32 p = mem.Read<u32>(b + nvn_off::kSampPacked);
    p = (p & ~0xFF000000u) | (static_cast<u32>(mode & 3) << 24) | (static_cast<u32>(func & 0x3F) << 26);
    mem.Write<u32>(b + nvn_off::kSampPacked, p);
}

void NvnRuntime::SamplerBuilderSetBorderColor(const GuestMemCallbacks& mem, VAddr b, VAddr color) {
    if (color != 0) {
        u8 buf[16]{};
        mem.ReadBytes(color, buf, 16);
        mem.WriteBytes(b + nvn_off::kSampBorder, buf, 16);
    }
}

void NvnRuntime::SamplerBuilderSetMaxAnisotropy(const GuestMemCallbacks& mem, VAddr b, f32 aniso) { mem.Write<f32>(b + nvn_off::kSampMaxAniso, aniso); }

void NvnRuntime::SamplerBuilderSetReductionFilter(const GuestMemCallbacks& mem, VAddr b, i32 filter) {
    u32 p = mem.Read<u32>(b + nvn_off::kSampPacked);
    p = (p & ~0xF000u) | (static_cast<u32>(filter & 0xF) << 12);
    mem.Write<u32>(b + nvn_off::kSampPacked, p);
}

void NvnRuntime::SamplerBuilderSetLodSnap(const GuestMemCallbacks& mem, VAddr b, f32 snap) { mem.Write<f32>(b + nvn_off::kSampLodSnap, snap); }

// Games may pass null for a value they don't need.
template <typename T>
static void StoreResult(const GuestMemCallbacks& mem, VAddr out, T value) {
    if (out != 0) mem.Write<T>(out, value);
}

void NvnRuntime::SamplerGetMinMagFilter(const GuestMemCallbacks& mem, VAddr s, VAddr min_filter, VAddr mag_filter) {
    const u32 p = mem.Read<u32>(s + nvn_off::kSampPacked);
    StoreResult<u32>(mem, min_filter, (p >> 16) & 0xF);
    StoreResult<u32>(mem, mag_filter, (p >> 20) & 0xF);
}

void NvnRuntime::SamplerGetWrapMode(const GuestMemCallbacks& mem, VAddr sampler, VAddr s, VAddr t, VAddr r) {
    const u32 p = mem.Read<u32>(sampler + nvn_off::kSampPacked);
    StoreResult<u32>(mem, s, p & 0xF);
    StoreResult<u32>(mem, t, (p >> 4) & 0xF);
    StoreResult<u32>(mem, r, (p >> 8) & 0xF);
}

void NvnRuntime::SamplerGetLodClamp(const GuestMemCallbacks& mem, VAddr s, VAddr min_lod, VAddr max_lod) {
    StoreResult<f32>(mem, min_lod, mem.Read<f32>(s + nvn_off::kSampMinLod));
    StoreResult<f32>(mem, max_lod, mem.Read<f32>(s + nvn_off::kSampMaxLod));
}

void NvnRuntime::SamplerGetCompare(const GuestMemCallbacks& mem, VAddr s, VAddr mode, VAddr func) {
    const u32 p = mem.Read<u32>(s + nvn_off::kSampPacked);
    StoreResult<u32>(mem, mode, (p >> 24) & 3);
    StoreResult<u32>(mem, func, (p >> 26) & 0x3F);
}

void NvnRuntime::SamplerGetBorderColor(const GuestMemCallbacks& mem, VAddr s, VAddr color) {
    if (color == 0) return;
    u8 buf[16]{};
    mem.ReadBytes(s + nvn_off::kSampBorder, buf, sizeof(buf));
    mem.WriteBytes(color, buf, sizeof(buf));
}

i32 NvnRuntime::SamplerGetReductionFilter(const GuestMemCallbacks& mem, VAddr s) {
    return static_cast<i32>((mem.Read<u32>(s + nvn_off::kSampPacked) >> 12) & 0xF);
}

void NvnRuntime::TextureGetSwizzle(const GuestMemCallbacks& mem, VAddr t, VAddr r, VAddr g, VAddr b, VAddr a) {
    const std::array<VAddr, 4> outs{r, g, b, a};
    for (u32 i = 0; i < 4; ++i) StoreResult<u32>(mem, outs[i], mem.Read<u8>(t + nvn_off::kTexSwizzle + i));
}

i32 NvnRuntime::SamplerInitialize(const GuestMemCallbacks& mem, VAddr sampler, VAddr builder) {
    u8 state[48]{};
    mem.ReadBytes(builder, state, sizeof(state));
    mem.WriteBytes(sampler, state, sizeof(state));

    const u32 samp_id = next_samp_id_++;
    mem.Write<u64>(sampler + nvn_off::kSampDebugId, debug_id_counter_++);
    mem.Write<u32>(sampler + nvn_off::kSampHostId, samp_id);

    const u32 packed = mem.Read<u32>(sampler + nvn_off::kSampPacked);
    NvnSamplerInfo info{};
    info.sampler_id = samp_id;
    info.wrap_s = packed & 0xFu;
    info.wrap_t = (packed >> 4) & 0xFu;
    info.wrap_r = (packed >> 8) & 0xFu;
    info.min_filter = (packed >> 16) & 0xFu;
    info.mag_filter = (packed >> 20) & 0xFu;
    info.compare_mode = (packed >> 24) & 3u;
    info.compare_func = packed >> 26;
    info.lod_min = mem.Read<f32>(sampler + nvn_off::kSampMinLod);
    info.lod_max = mem.Read<f32>(sampler + nvn_off::kSampMaxLod);
    info.max_aniso = mem.Read<f32>(sampler + nvn_off::kSampMaxAniso);
    samplers_[samp_id] = info;

    GpuCmdCreateSampler pkt{};
    pkt.sampler_id = info.sampler_id;
    pkt.min_filter = NvnMinFilterToGpu(info.min_filter);
    pkt.mag_filter = NvnMagFilterToGpu(info.mag_filter);
    pkt.wrap_s = NvnWrapModeToGpu(info.wrap_s);
    pkt.wrap_t = NvnWrapModeToGpu(info.wrap_t);
    pkt.wrap_r = NvnWrapModeToGpu(info.wrap_r);
    pkt.lod_min = info.lod_min;
    pkt.lod_max = info.lod_max;
    pkt.max_aniso = info.max_aniso;
    pkt.compare_mode = info.compare_mode;
    pkt.compare_func = NvnCompareFuncToGpu(info.compare_func);
    pkt.reserved = NvnMipFilterFromMin(info.min_filter);
    cmd_writer_.EmitCreateSampler(pkt);
    return 1;
}

void NvnRuntime::SamplerFinalize(const GuestMemCallbacks& mem, VAddr sampler) {
    const u32 id = mem.Read<u32>(sampler + nvn_off::kSampHostId);
    if (id != 0) {
        samplers_.erase(id);
        if (HasPendingSubmits()) {
            retired_sampler_ids_.push_back(id);
        } else {
            cmd_writer_.EmitDestroySampler(id);
        }
        mem.Write<u32>(sampler + nvn_off::kSampHostId, 0);
    }
}

i32 NvnRuntime::SamplerPoolInitialize(const GuestMemCallbacks& mem, VAddr samp_pool, VAddr mem_pool, u64 offset, i32 num_descriptors) {
    const u32 id = next_desc_pool_id_++;
    mem.Write<u64>(samp_pool + nvn_off::kDescPoolMemPool, mem_pool);
    mem.Write<u64>(samp_pool + nvn_off::kDescPoolOffset, offset);
    mem.Write<i32>(samp_pool + nvn_off::kDescPoolSize, num_descriptors);
    mem.Write<u32>(samp_pool + nvn_off::kDescPoolHostId, id);

    NvnDescriptorPool dp{};
    dp.pool_host_id = id;
    dp.memory_pool = mem_pool;
    dp.offset = offset;
    dp.capacity = static_cast<u32>(std::max(0, num_descriptors));
    samp_pools_[id] = std::move(dp);
    return 1;
}

void NvnRuntime::SamplerPoolFinalize(const GuestMemCallbacks& mem, VAddr samp_pool) {
    samp_pools_.erase(mem.Read<u32>(samp_pool + nvn_off::kDescPoolHostId));
}

void NvnRuntime::SamplerPoolRegisterSampler(const GuestMemCallbacks& mem, VAddr samp_pool, i32 slot, VAddr sampler) {
    const u32 pool_id = mem.Read<u32>(samp_pool + nvn_off::kDescPoolHostId);
    const u32 samp_id = sampler != 0 ? mem.Read<u32>(sampler + nvn_off::kSampHostId) : 0;
    auto it = samp_pools_.find(pool_id);
    if (it != samp_pools_.end() && slot >= 0) {
        it->second.slot_to_resource_id[static_cast<u32>(slot)] = samp_id;
    }
}

void NvnRuntime::SamplerPoolRegisterSamplerBuilder(const GuestMemCallbacks& mem, VAddr samp_pool, i32 slot, VAddr builder) {
    // Materialize a host sampler from builder state
    const u32 samp_id = next_samp_id_++;
    const u32 packed = mem.Read<u32>(builder + nvn_off::kSampPacked);
    const u32 raw_min = (packed >> 16) & 0xFu;
    const u32 raw_mag = (packed >> 20) & 0xFu;
    GpuCmdCreateSampler pkt{};
    pkt.sampler_id = samp_id;
    pkt.wrap_s = NvnWrapModeToGpu(packed & 0xFu);
    pkt.wrap_t = NvnWrapModeToGpu((packed >> 4) & 0xFu);
    pkt.wrap_r = NvnWrapModeToGpu((packed >> 8) & 0xFu);
    pkt.min_filter = NvnMinFilterToGpu(raw_min);
    pkt.mag_filter = NvnMagFilterToGpu(raw_mag);
    pkt.compare_mode = (packed >> 24) & 3u;
    pkt.compare_func = NvnCompareFuncToGpu(packed >> 26);
    pkt.reserved = NvnMipFilterFromMin(raw_min);
    pkt.lod_min = mem.Read<f32>(builder + nvn_off::kSampMinLod);
    pkt.lod_max = mem.Read<f32>(builder + nvn_off::kSampMaxLod);
    pkt.max_aniso = mem.Read<f32>(builder + nvn_off::kSampMaxAniso);
    cmd_writer_.EmitCreateSampler(pkt);

    const u32 pool_id = mem.Read<u32>(samp_pool + nvn_off::kDescPoolHostId);
    auto it = samp_pools_.find(pool_id);
    if (it != samp_pools_.end() && slot >= 0) {
        it->second.slot_to_resource_id[static_cast<u32>(slot)] = samp_id;
    }
}

i32   NvnRuntime::SamplerPoolGetSize(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<i32>(p + nvn_off::kDescPoolSize); }
VAddr NvnRuntime::SamplerPoolGetMemoryPool(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<u64>(p + nvn_off::kDescPoolMemPool); }
u64   NvnRuntime::SamplerPoolGetMemoryOffset(const GuestMemCallbacks& mem, VAddr p) { return mem.Read<u64>(p + nvn_off::kDescPoolOffset); }

// ============================================================================
// Program & Shader Compilation API
// ============================================================================

static std::string HexString(std::span<const u8> bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const u8 b : bytes) {
        out += kDigits[b >> 4];
        out += kDigits[b & 15];
    }
    return out;
}

u32 NvnRuntime::CompileOrCacheShader(GpuShaderStage stage, std::span<const u8> shader_bytes,
                                     const ComputeShaderInfo& compute_info,
                                     std::span<const u8> cb1_bytes,
                                     std::optional<bool> flip_y_override, bool allow_large) {
    const bool flip_y = flip_y_override.value_or(window_origin_mode_ == 0);
    const bool depth_m1_1 = (depth_mode_ == 0);
    ShaderKeyHasher hasher;
    hasher.Add(static_cast<u64>(stage));
    hasher.Add((flip_y ? 1u : 0u) | (depth_m1_1 ? 2u : 0u));
    for (u32 v : {compute_info.workgroup_x, compute_info.workgroup_y, compute_info.workgroup_z,
                  compute_info.shared_memory_size, compute_info.local_memory_size}) {
        hasher.Add(v);
    }
    hasher.Add(shader_bytes);
    hasher.Add(cb1_bytes);
    if (allow_large) hasher.Add(1u);
    const ShaderKey key = hasher.Finish();
    auto it = shader_hash_to_id_.find(key);
    if (it != shader_hash_to_id_.end()) {
        return it->second;
    }

#ifdef WASMNX_HAS_YUZU_SHADER_WGSL
    if (!allow_large && stage == GpuShaderStage::Fragment && shader_bytes.size() > kLargeShaderSize) {
        const u32 large_id = next_shader_id_++;
        shader_hash_to_id_[key] = large_id;
        NvnLargeShader& large = large_shaders_[large_id];
        large.bytes.assign(shader_bytes.begin(), shader_bytes.end());
        large.cb1_bytes.assign(cb1_bytes.begin(), cb1_bytes.end());
        return large_id;
    }
#endif

    ShaderCompileOptions opts{};
    opts.stage = stage;
    opts.has_sph = (stage != GpuShaderStage::Compute);
    opts.flip_y = flip_y;
    opts.depth_minus_one_to_one = depth_m1_1;
    opts.compute = compute_info;

    CompiledWgslShader compiled{};
    std::string yuzu_err;
#ifdef WASMNX_HAS_YUZU_SHADER_WGSL
    if (auto cached = translation_cache_.Take(key, stage)) {
        compiled = std::move(*cached);
    } else if (stage == GpuShaderStage::Vertex || stage == GpuShaderStage::Fragment || stage == GpuShaderStage::Compute) {
        try {
            MaxwellShaderOptions yuzu_opts{};
            yuzu_opts.workgroup_size = {compute_info.workgroup_x, compute_info.workgroup_y, compute_info.workgroup_z};
            yuzu_opts.compute_shared_memory_size = compute_info.shared_memory_size;
            yuzu_opts.compute_local_memory_size = compute_info.local_memory_size;
            yuzu_opts.flip_y = flip_y;
            yuzu_opts.depth_minus_one_to_one = depth_m1_1;
            yuzu_opts.cb1_data = cb1_bytes;
            CompiledWgsl yuzu_res = CompileMaxwellShaderToWgsl(shader_bytes, static_cast<u32>(stage), yuzu_opts);
            if (!yuzu_res.wgsl.empty()) {
                compiled.success = true;
                compiled.wgsl = std::move(yuzu_res.wgsl);
                compiled.stage = stage;
                compiled.used_cbuf_mask = yuzu_res.cbuf_mask;
                compiled.used_ssbo_mask = yuzu_res.ssbo_mask;
                for (u32 ti = 0; ti < yuzu_res.texture_cbuf_offsets.size(); ++ti) {
                    TextureBindingInfo tb{};
                    tb.binding_index = ti;
                    tb.cbuf_offset = yuzu_res.texture_cbuf_offsets[ti];
                    tb.is_bindless = true;
                    compiled.textures.push_back(tb);
                }
                translation_cache_.Add(key, compiled);
            }
        } catch (const std::exception& e) {
            compiled.success = false;
            yuzu_err = e.what();
        } catch (...) {
            compiled.success = false;
            yuzu_err = "unknown";
        }
    }
#endif
    if (!compiled.success) {
        compiled = CompileMaxwellToWgsl(shader_bytes, opts);
        if (!yuzu_err.empty()) {
            // Keep diagnostic() directives on line 1 if present; append comment at end.
            compiled.wgsl += "\n// yuzu_fallback: " + yuzu_err + "\n";
            // The original program, so that a dev capture can include it
            compiled.wgsl += "// maxwell: " + HexString(shader_bytes) + " " + HexString(cb1_bytes) + "\n";
        }
    }
    const u32 shader_id = next_shader_id_++;
    shader_hash_to_id_[key] = shader_id;
    if (!allow_large || !yuzu_err.empty()) shader_dump_.Add(shader_id, opts, shader_bytes, cb1_bytes, yuzu_err);
    cmd_writer_.EmitCreateShaderModule(shader_id, static_cast<u32>(stage), compiled.wgsl);
    compiled.wgsl = {};  // The host has it now, and all of them together take a lot of memory
    compiled_shaders_[shader_id] = std::move(compiled);
    return shader_id;
}

u32 NvnRuntime::ResolveLargeShader(const GuestMemCallbacks& mem, const NvnQueueState& st) {
    const auto it = large_shaders_.find(st.large_fs_id);
    if (it == large_shaders_.end()) return 0;
    NvnLargeShader& large = it->second;
#ifdef WASMNX_HAS_YUZU_SHADER_WGSL
    const UniformReader read = [&](u32 bank, u32 offset) -> std::optional<u32> {
        if (bank >= st.fs_uniforms.size() || st.fs_uniforms[bank].cpu_va == 0) return std::nullopt;
        const NvnUniformBinding& uniform = st.fs_uniforms[bank];
        return static_cast<u64>(offset) + 4 <= uniform.size ? mem.Read<u32>(uniform.cpu_va + offset) : 0u;
    };
    const auto match = std::find_if(large.variants.begin(), large.variants.end(), [&](const auto& variant) {
        return std::all_of(variant.uniforms.begin(), variant.uniforms.end(),
                           [&](const UniformWord& word) { return read(word.bank, word.offset) == word.value; });
    });
    if (match != large.variants.end()) {
        std::rotate(large.variants.begin(), match, std::next(match));
        return large.variants.front().shader_id;
    }
    if (large.variants.size() < kMaxLargeShaderVariants) {
        auto picked = SpecializeBranches(large.bytes, static_cast<u32>(GpuShaderStage::Fragment), large.cb1_bytes, read);
        if (picked) {
            const u32 id = CompileOrCacheShader(GpuShaderStage::Fragment, picked->code, {}, large.cb1_bytes,
                                                std::nullopt, /*allow_large*/ true);
            large.variants.insert(large.variants.begin(), {std::move(picked->uniforms), id});
            return id;
        }
    }
#endif
    if (large.fallback_id == 0) {
        large.fallback_id = CompileOrCacheShader(GpuShaderStage::Fragment, large.bytes, {}, large.cb1_bytes,
                                                 std::nullopt, /*allow_large*/ true);
    }
    return large.fallback_id;
}

i32 NvnRuntime::ProgramInitialize(const GuestMemCallbacks& mem, VAddr program, VAddr device) {
    const u32 id = next_prog_id_++;
    programs_[id] = NvnProgramHost{};
    mem.Write<u32>(program + nvn_off::kProgIndex, id);
    mem.Write<u32>(program + nvn_off::kProgTag, nvn_off::kProgTagVal);
    mem.Write<u64>(program + nvn_off::kProgDevice, device);
    return 1;
}

void NvnRuntime::ProgramFinalize(const GuestMemCallbacks& mem, VAddr program) {
    if (program != 0 && mem.Read<u32>(program + nvn_off::kProgTag) == nvn_off::kProgTagVal) {
        programs_.erase(mem.Read<u32>(program + nvn_off::kProgIndex));
        mem.Write<u32>(program + nvn_off::kProgTag, 0);
    }
}

i32 NvnRuntime::ProgramSetShaders(const GuestMemCallbacks& mem, VAddr program, i32 count, VAddr stage_data, u64 stride) {
    NvnProgramHost* old_prog = GetProgram(mem, program);
    if (!old_prog || count <= 0 || stage_data == 0) return 0;

    NvnProgramHost next_prog{};
    next_prog.sample_shading = old_prog->sample_shading;

    for (i32 i = 0; i < count; ++i) {
        const u64 data_gpu_va = mem.Read<u64>(stage_data + static_cast<u64>(i) * stride);
        const VAddr control = mem.Read<u64>(stage_data + static_cast<u64>(i) * stride + 8);
        if (data_gpu_va == 0 || control == 0) return 0;
        if (mem.Read<u32>(control) != nvn_off::kControlMagic) return 0;

        const i32 nvn_stage = mem.Read<i32>(control + nvn_off::kControlStage);
        if (nvn_stage < 0 || nvn_stage >= kNvnStageCount) return 0;

        u32 prog_offset = mem.Read<u32>(control + nvn_off::kControlProgOffset);
        if (nvn_stage == kNvnStageVertex) {
            const u32 va_sz = mem.Read<u32>(control + nvn_off::kControlVertexASize);
            const u32 vb_sz = mem.Read<u32>(control + nvn_off::kControlVertexBSize);
            if (va_sz != 0 && vb_sz != 0) {
                prog_offset = mem.Read<u32>(control + nvn_off::kControlVertexBOff);
            }
        }

        const u64 code_gpu_va = data_gpu_va + prog_offset;
        const u32 const_size = mem.Read<u32>(control + nvn_off::kControlConstSize);
        const u32 const_off = mem.Read<u32>(control + nvn_off::kControlConstOffset);

        ComputeShaderInfo comp_info{};
        if (nvn_stage == kNvnStageCompute) {
            comp_info.workgroup_x = static_cast<u32>(std::max(1, mem.Read<i32>(control + nvn_off::kControlWorkgroup + 0)));
            comp_info.workgroup_y = static_cast<u32>(std::max(1, mem.Read<i32>(control + nvn_off::kControlWorkgroup + 4)));
            comp_info.workgroup_z = static_cast<u32>(std::max(1, mem.Read<i32>(control + nvn_off::kControlWorkgroup + 8)));
            comp_info.shared_memory_size = static_cast<u32>(std::max(0, mem.Read<i32>(control + nvn_off::kControlSharedMem)));
            next_prog.workgroup_x = comp_info.workgroup_x;
            next_prog.workgroup_y = comp_info.workgroup_y;
            next_prog.workgroup_z = comp_info.workgroup_z;
        }

        u64 available = 4096;
        VAddr read_va = code_gpu_va;
        if (auto resolved = ResolveGpuAddress(code_gpu_va)) {
            available = resolved->max_size;
            if (resolved->cpu_va != 0) read_va = resolved->cpu_va;
        }

        // Few programs need the larger read
        std::vector<u8> shader_bytes;
        for (const u64 limit : {256ULL * 1024ULL, 1024ULL * 1024ULL}) {
            shader_bytes.assign(static_cast<size_t>(std::min(available, limit)), 0);
            mem.ReadBytes(read_va, shader_bytes.data(), shader_bytes.size());
            // Whatever follows the program in its pool differs between runs
            const size_t size = FindMaxwellProgramSize(shader_bytes, NvnStageToGpuStage(nvn_stage));
            if (size != 0) {
                shader_bytes.resize(size);
                shader_bytes.shrink_to_fit();
                break;
            }
            if (available <= limit) break;
        }

        std::vector<u8> cb1_bytes;
        if (const_size != 0) {
            const u64 const_gpu_va = data_gpu_va + const_off;
            size_t cb1_len = std::min<size_t>(const_size, 64ULL * 1024ULL);
            VAddr cb1_va = const_gpu_va;
            auto resolved_cb1 = ResolveGpuAddress(const_gpu_va);
            if (resolved_cb1) {
                cb1_len = static_cast<size_t>(std::min<u64>(cb1_len, resolved_cb1->max_size));
                if (resolved_cb1->cpu_va != 0) cb1_va = resolved_cb1->cpu_va;
            }
            if (cb1_len > 0) {
                cb1_bytes.resize(cb1_len, 0);
                mem.ReadBytes(cb1_va, cb1_bytes.data(), cb1_len);
                if (resolved_cb1) {
                    const u64 upload_sz = std::min<u64>(resolved_cb1->max_size, (cb1_len + 3ULL) & ~3ULL);
                    EnsureBufferSliceUploaded(mem, *resolved_cb1, upload_sz, /*is_cb1*/ true);
                }
            }
        }

        const GpuShaderStage gpu_stage = NvnStageToGpuStage(nvn_stage);
        const u32 shader_id = CompileOrCacheShader(gpu_stage, shader_bytes, comp_info, cb1_bytes);
        if (gpu_stage == GpuShaderStage::Vertex) {
            vs_sources_.try_emplace(shader_id, VertexShaderSource{std::move(shader_bytes), std::move(cb1_bytes)});
        }

        next_prog.stage_mask |= (1u << nvn_stage);
        next_prog.shader_ids[static_cast<size_t>(nvn_stage)] = shader_id;
        next_prog.const_sizes[static_cast<size_t>(nvn_stage)] = const_size;
        next_prog.const_addrs[static_cast<size_t>(nvn_stage)] = const_size != 0 ? (data_gpu_va + const_off) : 0;
    }

    *old_prog = next_prog;
    return 1;
}

void NvnRuntime::ProgramSetSampleShading(const GuestMemCallbacks& mem, VAddr program, i32 mode) {
    if (auto* p = GetProgram(mem, program)) p->sample_shading = mode;
}

// ============================================================================
// State Object Builders
// ============================================================================

void NvnRuntime::BlendStateSetDefaults(const GuestMemCallbacks& mem, VAddr blend) {
    mem.Write<u64>(blend, 0x00C0090102010200ULL);
}
void NvnRuntime::BlendStateSetBlendTarget(const GuestMemCallbacks& mem, VAddr blend, i32 target) {
    mem.Write<u8>(blend + nvn_off::kBlendTarget, static_cast<u8>(target));
}
void NvnRuntime::BlendStateSetBlendFunc(const GuestMemCallbacks& mem, VAddr blend, i32 sc, i32 dc, i32 sa, i32 da) {
    mem.Write<u8>(blend + nvn_off::kBlendSrcColor, static_cast<u8>(sc));
    mem.Write<u8>(blend + nvn_off::kBlendDstColor, static_cast<u8>(dc));
    mem.Write<u8>(blend + nvn_off::kBlendSrcAlpha, static_cast<u8>(sa));
    mem.Write<u8>(blend + nvn_off::kBlendDstAlpha, static_cast<u8>(da));
}
void NvnRuntime::BlendStateSetBlendEquation(const GuestMemCallbacks& mem, VAddr blend, i32 rgb, i32 alpha) {
    const u8 cur = mem.Read<u8>(blend + nvn_off::kBlendEquations);
    mem.Write<u8>(blend + nvn_off::kBlendEquations,
                  static_cast<u8>((cur & 0xC0u) | (rgb & 7u) | ((alpha & 7u) << 3)));
}

void NvnRuntime::ColorStateSetDefaults(const GuestMemCallbacks& mem, VAddr color) {
    mem.Write<u32>(color, 0x00080300u);
}
void NvnRuntime::ColorStateSetBlendEnable(const GuestMemCallbacks& mem, VAddr color, i32 idx, i32 enable) {
    if (idx < 0 || idx >= 8) return;
    u8 v = mem.Read<u8>(color + nvn_off::kColorBlendEnable);
    v = enable ? static_cast<u8>(v | (1u << idx)) : static_cast<u8>(v & ~(1u << idx));
    mem.Write<u8>(color + nvn_off::kColorBlendEnable, v);
}
void NvnRuntime::ColorStateSetLogicOp(const GuestMemCallbacks& mem, VAddr color, i32 op) {
    mem.Write<u8>(color + nvn_off::kColorLogicOp, static_cast<u8>(op));
}
void NvnRuntime::ColorStateSetAlphaTest(const GuestMemCallbacks& mem, VAddr color, i32 func) {
    mem.Write<u8>(color + nvn_off::kColorAlphaTest, static_cast<u8>(func));
}

void NvnRuntime::ChannelMaskStateSetDefaults(const GuestMemCallbacks& mem, VAddr mask) {
    mem.Write<u32>(mask, 0xFFFFFFFFu);
}
void NvnRuntime::ChannelMaskStateSetChannelMask(const GuestMemCallbacks& mem, VAddr mask, i32 idx, i32 r, i32 g, i32 b, i32 a) {
    if (idx < 0 || idx >= 8) return;
    u32 m = mem.Read<u32>(mask);
    const u32 bits = (r ? 1u : 0u) | (g ? 2u : 0u) | (b ? 4u : 0u) | (a ? 8u : 0u);
    m = (m & ~(0xFu << (idx * 4))) | (bits << (idx * 4));
    mem.Write<u32>(mask, m);
}

void NvnRuntime::DepthStencilStateSetDefaults(const GuestMemCallbacks& mem, VAddr ds) {
    mem.Write<u64>(ds, 0x0011111108080202ULL);
}
void NvnRuntime::DepthStencilStateSetDepthTestEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable) {
    u8 v = mem.Read<u8>(ds + nvn_off::kDsEnables);
    mem.Write<u8>(ds + nvn_off::kDsEnables, enable ? static_cast<u8>(v | 1u) : static_cast<u8>(v & ~1u));
}
void NvnRuntime::DepthStencilStateSetDepthWriteEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable) {
    u8 v = mem.Read<u8>(ds + nvn_off::kDsEnables);
    mem.Write<u8>(ds + nvn_off::kDsEnables, enable ? static_cast<u8>(v | 2u) : static_cast<u8>(v & ~2u));
}
void NvnRuntime::DepthStencilStateSetDepthFunc(const GuestMemCallbacks& mem, VAddr ds, i32 func) {
    mem.Write<u8>(ds + nvn_off::kDsDepthFunc, static_cast<u8>(func));
}
void NvnRuntime::DepthStencilStateSetStencilTestEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable) {
    u8 v = mem.Read<u8>(ds + nvn_off::kDsEnables);
    mem.Write<u8>(ds + nvn_off::kDsEnables, enable ? static_cast<u8>(v | 4u) : static_cast<u8>(v & ~4u));
}
void NvnRuntime::DepthStencilStateSetStencilFunc(const GuestMemCallbacks& mem, VAddr ds, i32 faces, i32 func) {
    if (faces & 1) mem.Write<u8>(ds + nvn_off::kDsFrontFunc, static_cast<u8>(func));
    if (faces & 2) mem.Write<u8>(ds + nvn_off::kDsBackFunc, static_cast<u8>(func));
}
void NvnRuntime::DepthStencilStateSetStencilOp(const GuestMemCallbacks& mem, VAddr ds, i32 faces, i32 fail, i32 dfail, i32 dpass) {
    u32 ops = mem.Read<u32>(ds + nvn_off::kDsOps);
    const u32 val = static_cast<u32>(fail & 0xF) | (static_cast<u32>(dfail & 0xF) << 4) | (static_cast<u32>(dpass & 0xF) << 8);
    if (faces & 1) ops = (ops & ~0xFFFu) | val;
    if (faces & 2) ops = (ops & ~(0xFFFu << 12)) | (val << 12);
    mem.Write<u32>(ds + nvn_off::kDsOps, ops);
}

void NvnRuntime::PolygonStateSetDefaults(const GuestMemCallbacks& mem, VAddr poly) {
    mem.Write<u32>(poly, 0x00020100u);
}
void NvnRuntime::PolygonStateSetCullFace(const GuestMemCallbacks& mem, VAddr poly, i32 face) { mem.Write<u8>(poly + nvn_off::kPolyCullFace, static_cast<u8>(face)); }
void NvnRuntime::PolygonStateSetFrontFace(const GuestMemCallbacks& mem, VAddr poly, i32 face) { mem.Write<u8>(poly + nvn_off::kPolyFrontFace, static_cast<u8>(face)); }
void NvnRuntime::PolygonStateSetPolygonMode(const GuestMemCallbacks& mem, VAddr poly, i32 mode) { mem.Write<u8>(poly + nvn_off::kPolyMode, static_cast<u8>(mode)); }
void NvnRuntime::PolygonStateSetPolygonOffsetEnables(const GuestMemCallbacks& mem, VAddr poly, i32 enables) { mem.Write<u8>(poly + nvn_off::kPolyOffsetEn, static_cast<u8>(enables)); }

void NvnRuntime::MultisampleStateSetDefaults(const GuestMemCallbacks& mem, VAddr ms) {
    mem.Write<u64>(ms, 5ULL);
    mem.Write<u64>(ms + nvn_off::kMsSampleLocs, 0x8888888888888888ULL);
    mem.Write<u64>(ms + nvn_off::kMsSampleLocs + 8, 0x8888888888888888ULL);
}
void NvnRuntime::MultisampleStateSetMultisampleEnable(const GuestMemCallbacks& mem, VAddr ms, i32 en) {
    u8 v = mem.Read<u8>(ms + nvn_off::kMsFlags);
    mem.Write<u8>(ms + nvn_off::kMsFlags, en ? static_cast<u8>(v | 1u) : static_cast<u8>(v & ~1u));
}
void NvnRuntime::MultisampleStateSetSamples(const GuestMemCallbacks& mem, VAddr ms, i32 s) { mem.Write<u8>(ms + nvn_off::kMsSamples, static_cast<u8>(s)); }
void NvnRuntime::MultisampleStateSetAlphaToCoverageEnable(const GuestMemCallbacks& mem, VAddr ms, i32 en) {
    u8 v = mem.Read<u8>(ms + nvn_off::kMsFlags);
    mem.Write<u8>(ms + nvn_off::kMsFlags, en ? static_cast<u8>(v | 2u) : static_cast<u8>(v & ~2u));
}

void NvnRuntime::VertexAttribStateSetDefaults(const GuestMemCallbacks& mem, VAddr attrib) { mem.Write<u32>(attrib, 0); }
void NvnRuntime::VertexAttribStateSetFormat(const GuestMemCallbacks& mem, VAddr attrib, i32 format, u64 rel_offset) {
    u32 val = mem.Read<u32>(attrib) & 0x1Fu;
    if (format != 0) {
        val |= nvn_off::kVertexAttribEnable |
               ((static_cast<u32>(rel_offset) & 0x3FFFu) << 7) |
               ((static_cast<u32>(format) & 0x3FFu) << 21);
    }
    mem.Write<u32>(attrib, val);
}
void NvnRuntime::VertexAttribStateSetStreamIndex(const GuestMemCallbacks& mem, VAddr attrib, i32 stream_idx) {
    const u32 val = (mem.Read<u32>(attrib) & ~0x1Fu) | (static_cast<u32>(stream_idx) & 0x1Fu);
    mem.Write<u32>(attrib, val);
}

void NvnRuntime::VertexStreamStateSetDefaults(const GuestMemCallbacks& mem, VAddr stream) { mem.Write<u64>(stream, 0); }
void NvnRuntime::VertexStreamStateSetStride(const GuestMemCallbacks& mem, VAddr stream, u64 stride) { mem.Write<u32>(stream, static_cast<u32>(stride)); }
void NvnRuntime::VertexStreamStateSetDivisor(const GuestMemCallbacks& mem, VAddr stream, i32 divisor) { mem.Write<i32>(stream + 4, divisor); }

// ============================================================================
// CommandBuffer API
// ============================================================================

i32 NvnRuntime::CommandBufferInitialize(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr device) {
    const u32 id = next_cmdbuf_id_++;
    NvnCommandBufferHost host{};
    host.device = device;
    cmd_bufs_[id] = std::move(host);

    mem.Write<u32>(cmd_buf + nvn_off::kCmdBufIndex, id);
    mem.Write<u32>(cmd_buf + nvn_off::kCmdBufTag, nvn_off::kCmdBufTagVal);
    mem.Write<u64>(cmd_buf + nvn_off::kCmdBufDevice, device);
    return 1;
}

void NvnRuntime::CommandBufferFinalize(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    if (cmd_buf != 0 && mem.Read<u32>(cmd_buf + nvn_off::kCmdBufTag) == nvn_off::kCmdBufTagVal) {
        cmd_bufs_.erase(mem.Read<u32>(cmd_buf + nvn_off::kCmdBufIndex));
        mem.Write<u32>(cmd_buf + nvn_off::kCmdBufTag, 0);
    }
}

u64 NvnRuntime::EstimateCommandListBytes(const NvnCommandList& list) {
    u64 total = sizeof(NvnCommandList) + list.commands.capacity() * sizeof(RecordedCommand);
    for (const auto& c : list.commands) {
        total += c.words.capacity() * sizeof(u32);
        total += c.bytes.capacity();
        total += c.handles.capacity() * sizeof(u64);
        total += c.label.capacity();
    }
    return total;
}

void NvnRuntime::EraseRecordedList(u64 handle) {
    auto it = recorded_lists_.find(handle);
    if (it == recorded_lists_.end()) return;
    if (const auto& l = it->second) {
        if (l->has_cmd_idx) {
            if (auto pit = cmd_lists_by_pool_.find(l->cmd_pool_id); pit != cmd_lists_by_pool_.end()) {
                pit->second.by_start.erase(l->cmd_idx_it);
            }
            l->has_cmd_idx = false;
        }
        if (l->has_ctrl_idx) {
            ctrl_lists_by_start_.erase(l->ctrl_idx_it);
            l->has_ctrl_idx = false;
        }
        recorded_lists_bytes_ = (recorded_lists_bytes_ > l->approx_bytes)
            ? (recorded_lists_bytes_ - l->approx_bytes) : 0ULL;
    }
    recorded_lists_.erase(it);
}

void NvnRuntime::DeviceFinalizeCommandHandle(u64 handle) {
    if (handle == 0) return;
    EraseRecordedList(handle);
}

bool NvnRuntime::IsRecordedListReclaimable(const NvnCommandList& list) const {
    if (submit_seq_ <= 1ULL) {
        return recorded_list_record_seq_ >= list.record_seq + 2ULL;
    }
    if (list.last_exec_submit_seq != 0ULL) {
        return submit_seq_ >= list.last_exec_submit_seq + 4ULL;
    }
    return submit_seq_ >= list.created_submit_seq + 4ULL;
}

void NvnRuntime::ReclaimRecordedListsForCommandRange(u32 pool_id, u64 start, u64 end) {
    if (pool_id == 0 || end <= start || recorded_lists_.empty()) return;
    auto pit = cmd_lists_by_pool_.find(pool_id);
    if (pit == cmd_lists_by_pool_.end() || pit->second.by_start.empty()) return;
    auto& by_start = pit->second.by_start;
    const u64 min_start = (start > pit->second.max_span) ? (start - pit->second.max_span) : 0ULL;
    auto it = by_start.lower_bound(min_start);
    while (it != by_start.end() && it->first < end) {
        auto next = std::next(it);
        const u64 handle = it->second;
        auto lit = recorded_lists_.find(handle);
        if (lit != recorded_lists_.end() && lit->second &&
            lit->second->cmd_end > start && lit->second->cmd_start < end &&
            IsRecordedListReclaimable(*lit->second)) {
            EraseRecordedList(handle);
        }
        it = next;
    }
}

void NvnRuntime::ReclaimRecordedListsForControlRange(u64 start, u64 end) {
    if (start == 0 || end <= start || ctrl_lists_by_start_.empty()) return;
    const u64 min_start = (start > max_ctrl_span_) ? (start - max_ctrl_span_) : 0ULL;
    auto it = ctrl_lists_by_start_.lower_bound(min_start);
    while (it != ctrl_lists_by_start_.end() && it->first < end) {
        auto next = std::next(it);
        const u64 handle = it->second;
        auto lit = recorded_lists_.find(handle);
        if (lit != recorded_lists_.end() && lit->second &&
            lit->second->ctrl_end > start && lit->second->ctrl_start < end &&
            IsRecordedListReclaimable(*lit->second)) {
            EraseRecordedList(handle);
        }
        it = next;
    }
}

void NvnRuntime::ReclaimRecordedListsForPool(u32 pool_id) {
    if (pool_id == 0) return;
    auto pit = cmd_lists_by_pool_.find(pool_id);
    if (pit == cmd_lists_by_pool_.end()) return;
    while (!pit->second.by_start.empty()) {
        const u64 handle = pit->second.by_start.begin()->second;
        EraseRecordedList(handle);
    }
    cmd_lists_by_pool_.erase(pit);
}

void NvnRuntime::EnforceRecordedListsBudget() {
    if (recorded_lists_.size() <= kMaxRecordedLists &&
        recorded_lists_bytes_ <= kMaxRecordedListBytes) {
        return;
    }
    const std::size_t target_count = (kMaxRecordedLists * 3u) / 4u;
    const u64 target_bytes = (kMaxRecordedListBytes * 3ULL) / 4ULL;
    std::vector<std::pair<u64, u64>> order;
    order.reserve(recorded_lists_.size());
    for (const auto& [handle, list] : recorded_lists_) {
        order.emplace_back(list ? list->last_used_seq : 0ULL, handle);
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [seq, handle] : order) {
        (void)seq;
        if (recorded_lists_.size() <= target_count && recorded_lists_bytes_ <= target_bytes) {
            break;
        }
        EraseRecordedList(handle);
    }
}

void NvnRuntime::CommandBufferAddCommandMemory(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr pool, u64 offset, u64 size) {
    if (auto* cb = GetCmdBuf(mem, cmd_buf)) {
        const u32 pool_id = pool != 0 ? mem.Read<u32>(pool + nvn_off::kPoolHostId) : 0u;
        cb->cmd_pool_id = pool_id;
        cb->cmd_start = offset;
        cb->cmd_cur = offset;
        cb->cmd_end = offset + size;
        cb->record_cmd_start = offset;
    }
}

void NvnRuntime::CommandBufferAddControlMemory(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr memory, u64 size) {
    if (auto* cb = GetCmdBuf(mem, cmd_buf)) {
        cb->ctrl_start = memory;
        cb->ctrl_cur = memory;
        cb->ctrl_end = memory + size;
        cb->record_ctrl_start = memory;
    }
}

u64 NvnRuntime::CommandBufferGetCommandMemorySize(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->cmd_end - cb->cmd_start : 0; }
u64 NvnRuntime::CommandBufferGetCommandMemoryUsed(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->cmd_cur - cb->cmd_start : 0; }
u64 NvnRuntime::CommandBufferGetCommandMemoryFree(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->cmd_end - cb->cmd_cur : 0; }
u64 NvnRuntime::CommandBufferGetControlMemorySize(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->ctrl_end - cb->ctrl_start : 0; }
u64 NvnRuntime::CommandBufferGetControlMemoryUsed(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->ctrl_cur - cb->ctrl_start : 0; }
u64 NvnRuntime::CommandBufferGetControlMemoryFree(const GuestMemCallbacks& mem, VAddr cb_va) { auto* cb = GetCmdBuf(mem, cb_va); return cb ? cb->ctrl_end - cb->ctrl_cur : 0; }

void NvnRuntime::CommandBufferBeginRecording(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    if (auto* cb = GetCmdBuf(mem, cmd_buf)) {
        cb->recording = true;
        cb->copy_row_stride = 0;
        cb->copy_image_stride = 0;
        cb->record_cmd_start = cb->cmd_cur;
        cb->record_ctrl_start = cb->ctrl_cur;
        cb->active_list = std::make_shared<NvnCommandList>();
    }
}

u64 NvnRuntime::CommandBufferEndRecording(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || !cb->active_list) return 0;
    const u64 handle = next_cmd_handle_++;
    auto list = std::move(cb->active_list);

    // Advance command & control cursors by uniform minimal aligned slots (4B cmd / 8B ctrl) so
    // engines sub-allocating packed display lists via GetCommandMemoryUsed / GetControlMemoryUsed
    // get disjoint ranges, and re-recording slot 0 never overflows into adjacent persistent lists.
    const u64 cmd_free = (cb->cmd_end > cb->cmd_cur) ? (cb->cmd_end - cb->cmd_cur) : 0ULL;
    const u64 cmd_advance = (cmd_free >= 4ULL) ? 4ULL : cmd_free;
    cb->cmd_cur += cmd_advance;

    const u64 ctrl_free = (cb->ctrl_end > cb->ctrl_cur) ? (cb->ctrl_end - cb->ctrl_cur) : 0ULL;
    const u64 ctrl_advance = (ctrl_free >= 8ULL) ? 8ULL : ctrl_free;
    cb->ctrl_cur += ctrl_advance;

    list->cmd_pool_id = cb->cmd_pool_id;
    list->cmd_start = cb->record_cmd_start;
    list->cmd_end = cb->cmd_cur;
    list->ctrl_start = cb->record_ctrl_start;
    list->ctrl_end = cb->ctrl_cur;
    list->record_seq = ++recorded_list_record_seq_;
    list->created_submit_seq = submit_seq_;
    list->last_exec_submit_seq = 0ULL;
    list->last_used_seq = ++recorded_list_lru_seq_;
    list->approx_bytes = EstimateCommandListBytes(*list);

    // Only reclaim older lists whose exact written command/control slot is overwritten here
    // (never eagerly on AddCommandMemory/AddControlMemory over an entire unused arena).
    if (list->cmd_pool_id != 0 && list->cmd_end > list->cmd_start) {
        ReclaimRecordedListsForCommandRange(list->cmd_pool_id, list->cmd_start, list->cmd_end);
        auto& idx = cmd_lists_by_pool_[list->cmd_pool_id];
        list->cmd_idx_it = idx.by_start.emplace(list->cmd_start, handle);
        list->has_cmd_idx = true;
        idx.max_span = std::max(idx.max_span, list->cmd_end - list->cmd_start);
    }
    if (list->ctrl_start != 0 && list->ctrl_end > list->ctrl_start) {
        ReclaimRecordedListsForControlRange(list->ctrl_start, list->ctrl_end);
        list->ctrl_idx_it = ctrl_lists_by_start_.emplace(list->ctrl_start, handle);
        list->has_ctrl_idx = true;
        max_ctrl_span_ = std::max(max_ctrl_span_, list->ctrl_end - list->ctrl_start);
    }
    recorded_lists_bytes_ += list->approx_bytes;
    recorded_lists_[handle] = std::move(list);
    cb->recording = false;
    EnforceRecordedListsBudget();
    return handle;
}

i32 NvnRuntime::CommandBufferIsRecording(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    return (cb && cb->recording) ? 1 : 0;
}

void NvnRuntime::CommandBufferBindProgram(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr program, i32 stages) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindProgram;
    c.u0 = static_cast<u32>(stages);
    if (program != 0 && mem.Read<u32>(program + nvn_off::kProgTag) == nvn_off::kProgTagVal) {
        const u32 prog_id = mem.Read<u32>(program + nvn_off::kProgIndex);
        if (auto it = programs_.find(prog_id); it != programs_.end()) {
            const auto& p = it->second;
            c.u1 = p.stage_mask;
            c.u2 = p.shader_ids[kNvnStageVertex];
            c.u3 = p.shader_ids[kNvnStageFragment];
            c.u4 = p.shader_ids[kNvnStageCompute];
            c.u5 = prog_id;
            c.handles.assign(p.const_addrs.begin(), p.const_addrs.end());
            c.words.assign(p.const_sizes.begin(), p.const_sizes.end());
        }
    }
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindBlendState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr blend) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || blend == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindBlendState;
    c.a0 = mem.Read<u64>(blend);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindColorState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr color) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || color == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindColorState;
    c.u0 = mem.Read<u32>(color);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindChannelMaskState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr mask) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || mask == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindChannelMaskState;
    c.u0 = mem.Read<u32>(mask);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindDepthStencilState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr ds) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || ds == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindDepthStencilState;
    c.a0 = mem.Read<u64>(ds);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindPolygonState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr poly) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || poly == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindPolygonState;
    c.u0 = mem.Read<u32>(poly);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindMultisampleState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr ms) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || ms == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindMultisampleState;
    c.u0 = mem.Read<u32>(ms);
    c.u1 = mem.Read<u32>(ms + 4);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindVertexAttribState(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 count, VAddr attribs) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    const u32 n = static_cast<u32>(std::clamp(count, 0, 32));
    RecordedCommand c{};
    c.op = RecordedOp::BindVertexAttribState;
    c.words.resize(n);
    for (u32 i = 0; i < n; ++i) {
        c.words[i] = mem.Read<u32>(attribs + i * 4ULL);
    }
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindVertexStreamState(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 count, VAddr streams) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    const u32 n = static_cast<u32>(std::clamp(count, 0, 16));
    RecordedCommand c{};
    c.op = RecordedOp::BindVertexStreamState;
    c.words.resize(n * 2);
    for (u32 i = 0; i < n; ++i) {
        c.words[i * 2 + 0] = mem.Read<u32>(streams + i * 8ULL);
        c.words[i * 2 + 1] = mem.Read<u32>(streams + i * 8ULL + 4ULL);
    }
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindVertexBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 index, u64 buffer, u64 size) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindVertexBuffer;
    c.u0 = static_cast<u32>(index);
    c.a0 = buffer;
    c.a1 = size;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindVertexBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr buffers) {
    for (i32 i = 0; i < count; ++i) {
        const u64 addr = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL);
        const u64 sz = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL + 8ULL);
        CommandBufferBindVertexBuffer(mem, cmd_buf, first + i, addr, sz);
    }
}

void NvnRuntime::CommandBufferBindUniformBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 buffer, u64 size) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindUniformBuffer;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(index);
    c.a0 = buffer;
    c.a1 = size;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindUniformBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers) {
    if (count <= 0 || buffers == 0) return;
    for (i32 i = 0; i < count; ++i) {
        const u64 addr = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL);
        const u64 sz = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL + 8ULL);
        CommandBufferBindUniformBuffer(mem, cmd_buf, stage, first + i, addr, sz);
    }
}

void NvnRuntime::CommandBufferBindUniformBuffersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || count <= 0 || buffers == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindUniformBuffersDeferred;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.a0 = buffers;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindStorageBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 buffer, u64 size) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindStorageBuffer;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(index);
    c.a0 = buffer;
    c.a1 = size;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindStorageBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers) {
    if (count <= 0 || buffers == 0) return;
    for (i32 i = 0; i < count; ++i) {
        const u64 addr = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL);
        const u64 sz = mem.Read<u64>(buffers + static_cast<u64>(i) * 16ULL + 8ULL);
        CommandBufferBindStorageBuffer(mem, cmd_buf, stage, first + i, addr, sz);
    }
}

void NvnRuntime::CommandBufferBindStorageBuffersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || count <= 0 || buffers == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindStorageBuffersDeferred;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.a0 = buffers;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindTexture;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(index);
    c.a0 = handle;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindTextures(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    if (count <= 0 || handles == 0) return;
    for (i32 i = 0; i < count; ++i) {
        CommandBufferBindTexture(mem, cmd_buf, stage, first + i, mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL));
    }
}

void NvnRuntime::CommandBufferBindTexturesDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || count <= 0 || handles == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindTexturesDeferred;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.a0 = handles;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindSeparateTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindSeparateTexture;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(index);
    c.a0 = handle;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindSeparateTextures(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    if (count <= 0 || handles == 0) return;
    for (i32 i = 0; i < count; ++i) {
        CommandBufferBindSeparateTexture(mem, cmd_buf, stage, first + i, mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL));
    }
}

void NvnRuntime::CommandBufferBindSeparateTexturesDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || count <= 0 || handles == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindSeparateTexturesDeferred;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.a0 = handles;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindSeparateSampler(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindSeparateSampler;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(index);
    c.a0 = handle;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBindSeparateSamplers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    if (count <= 0 || handles == 0) return;
    for (i32 i = 0; i < count; ++i) {
        CommandBufferBindSeparateSampler(mem, cmd_buf, stage, first + i, mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL));
    }
}

void NvnRuntime::CommandBufferBindSeparateSamplersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || count <= 0 || handles == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::BindSeparateSamplersDeferred;
    c.u0 = static_cast<u32>(NvnStageToGpuStage(stage));
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.a0 = handles;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetTexturePool(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex_pool) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || tex_pool == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetTexturePool;
    c.u0 = mem.Read<u32>(tex_pool + nvn_off::kDescPoolHostId);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetSamplerPool(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr samp_pool) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || samp_pool == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetSamplerPool;
    c.u0 = mem.Read<u32>(samp_pool + nvn_off::kDescPoolHostId);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetRenderTargets(
    const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_colors,
    VAddr colors, VAddr color_views, VAddr depth, VAddr depth_view) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    const u32 n = static_cast<u32>(std::clamp(num_colors, 0, 8));
    RecordedCommand c{};
    c.op = RecordedOp::SetRenderTargets;
    c.u0 = n;
    c.words.resize(34, 0);
    u32 rt_w = 0, rt_h = 0;

    for (u32 i = 0; i < n; ++i) {
        const VAddr tex_obj = colors != 0 ? mem.Read<u64>(colors + i * 8ULL) : 0;
        const u32 tid = EnsureTextureAlive(mem, tex_obj);
        c.words[i] = tid;
        u32 mip = 0;
        u32 layer = 0;
        if (color_views != 0) {
            const VAddr view_obj = mem.Read<u64>(color_views + i * 8ULL);
            if (view_obj != 0) {
                const u64 word = mem.Read<u64>(view_obj);
                if (word & (1ULL << 58)) {  // ViewHasFormat
                    const i32 vf = mem.Read<i32>(view_obj + 8);
                    if (vf != 0) {
                        c.words[8 + i] = static_cast<u32>(NvnFormatToGpuFormat(vf));
                    }
                }
                if (word & (1ULL << 56)) {  // ViewHasLevels
                    mip = static_cast<u32>((word >> 32) & 0xFFu);
                }
                if (word & (1ULL << 57)) {  // ViewHasLayers
                    layer = static_cast<u32>(word & 0xFFFFu);
                }
            }
        }
        c.words[16 + i] = mip;
        c.words[24 + i] = layer;
        auto it = textures_.find(tid);
        if (it != textures_.end() && rt_w == 0) {
            rt_w = std::max(1u, it->second.width >> std::min(mip, 15u));
            rt_h = std::max(1u, it->second.height >> std::min(mip, 15u));
        }
    }
    const u32 depth_id = EnsureTextureAlive(mem, depth);
    u32 depth_mip = 0;
    u32 depth_layer = 0;
    if (depth_view != 0) {
        const u64 word = mem.Read<u64>(depth_view);
        if (word & (1ULL << 56)) {  // ViewHasLevels
            depth_mip = static_cast<u32>((word >> 32) & 0xFFu);
        }
        if (word & (1ULL << 57)) {  // ViewHasLayers
            depth_layer = static_cast<u32>(word & 0xFFFFu);
        }
    }
    c.words[32] = depth_mip;
    c.words[33] = depth_layer;
    c.u1 = depth_id;
    if (rt_w == 0 && depth_id != 0) {
        auto it = textures_.find(depth_id);
        if (it != textures_.end()) {
            rt_w = std::max(1u, it->second.width >> std::min(depth_mip, 15u));
            rt_h = std::max(1u, it->second.height >> std::min(depth_mip, 15u));
        }
    }
    c.u2 = rt_w;
    c.u3 = rt_h;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetViewport(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 x, i32 y, i32 w, i32 h) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetViewport;
    c.f0 = static_cast<f32>(x);
    c.f1 = static_cast<f32>(y);
    c.f2 = static_cast<f32>(w);
    c.f3 = static_cast<f32>(h);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetViewports(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr ranges) {
    if (first == 0 && count > 0 && ranges != 0) {
        auto* cb = GetCmdBuf(mem, cmd_buf);
        if (!cb || !cb->recording) return;
        RecordedCommand c{};
        c.op = RecordedOp::SetViewport;
        c.f0 = mem.Read<f32>(ranges + 0);
        c.f1 = mem.Read<f32>(ranges + 4);
        c.f2 = mem.Read<f32>(ranges + 8);
        c.f3 = mem.Read<f32>(ranges + 12);
        cb->active_list->commands.push_back(std::move(c));
    }
}

void NvnRuntime::CommandBufferSetScissor(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 x, i32 y, i32 w, i32 h) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetScissor;
    c.u0 = static_cast<u32>(x);
    c.u1 = static_cast<u32>(y);
    c.u2 = static_cast<u32>(w);
    c.u3 = static_cast<u32>(h);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetScissors(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr rects) {
    if (first == 0 && count > 0 && rects != 0) {
        CommandBufferSetScissor(mem, cmd_buf, mem.Read<i32>(rects + 0), mem.Read<i32>(rects + 4),
                                mem.Read<i32>(rects + 8), mem.Read<i32>(rects + 12));
    }
}

void NvnRuntime::CommandBufferSetViewportSwizzles(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr swizzles) {
    if (first == 0 && count > 0 && swizzles != 0) {
        auto* cb = GetCmdBuf(mem, cmd_buf);
        if (!cb || !cb->recording) return;
        RecordedCommand c{};
        c.op = RecordedOp::SetViewportSwizzles;
        c.u0 = mem.Read<u32>(swizzles + 0);
        c.u1 = mem.Read<u32>(swizzles + 4);
        c.u2 = mem.Read<u32>(swizzles + 8);
        c.u3 = mem.Read<u32>(swizzles + 12);
        cb->active_list->commands.push_back(std::move(c));
    }
}

void NvnRuntime::CommandBufferSetDepthRange(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 near_v, f32 far_v) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetDepthRange;
    c.f0 = near_v;
    c.f1 = far_v;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetDepthRanges(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr ranges) {
    if (first == 0 && count > 0 && ranges != 0) {
        CommandBufferSetDepthRange(mem, cmd_buf, mem.Read<f32>(ranges + 0), mem.Read<f32>(ranges + 4));
    }
}

void NvnRuntime::CommandBufferSetRasterizerDiscard(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 discard) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetRasterizerDiscard;
    c.u0 = discard != 0 ? 1u : 0u;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetRenderEnableConditional(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, u64 addr) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetRenderEnableConditional;
    c.u0 = static_cast<u32>(mode);
    c.a0 = addr;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferReportValue(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 value, u64 addr) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::ReportValue;
    c.u0 = static_cast<u32>(value);
    c.a0 = addr;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferReportCounter(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 counter, u64 addr) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::ReportCounter;
    c.u0 = static_cast<u32>(counter);
    c.a0 = addr;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferResetCounter(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 counter) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::ResetCounter;
    c.u0 = static_cast<u32>(counter);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetRenderEnable(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 enable) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetRenderEnable;
    c.u0 = enable != 0 ? 1u : 0u;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferClearColor(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 index, VAddr color, i32 mask) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || (mask & 0xF) == 0 || color == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::ClearColor;
    c.u0 = static_cast<u32>(index & 7);
    c.u1 = static_cast<u32>(mask & 0xF);
    c.f0 = mem.Read<f32>(color + 0);
    c.f1 = mem.Read<f32>(color + 4);
    c.f2 = mem.Read<f32>(color + 8);
    c.f3 = mem.Read<f32>(color + 12);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::RecordClearTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view,
                                    VAddr region, const std::array<f32, 4>& color, i32 mask) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || tex == 0 || (mask & 0xF) == 0) return;
    const u32 tid = EnsureTextureAlive(mem, tex);
    if (tid == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::ClearTexture;
    c.u0 = tid;
    c.u1 = static_cast<u32>(mask & 0xF);
    if (view != 0) {
        const u64 word = mem.Read<u64>(view);
        if (word & (1ULL << 58)) {  // ViewHasFormat
            const i32 vf = mem.Read<i32>(view + 8);
            if (vf != 0) c.u5 = static_cast<u32>(NvnFormatToGpuFormat(vf));
        }
        if (word & (1ULL << 56)) c.u2 = static_cast<u32>((word >> 32) & 0xFFu);  // ViewHasLevels
        if (word & (1ULL << 57)) c.u3 = static_cast<u32>(word & 0xFFFFu);         // ViewHasLayers
    }
    // NVNcopyRegion: xoffset, yoffset, zoffset, width, height, depth (i32 each).
    i32 rx = 0, ry = 0, rz = 0, rw = 0, rh = 0, rd = 1;
    if (region != 0) {
        rx = mem.Read<i32>(region + 0);
        ry = mem.Read<i32>(region + 4);
        rz = mem.Read<i32>(region + 8);
        rw = mem.Read<i32>(region + 12);
        rh = mem.Read<i32>(region + 16);
        rd = mem.Read<i32>(region + 20);
    }
    c.u3 += static_cast<u32>(std::max(rz, 0));
    c.u4 = static_cast<u32>(std::clamp(rd, 1, 2048));
    c.words = {static_cast<u32>(rx), static_cast<u32>(ry), static_cast<u32>(rw), static_cast<u32>(rh)};
    c.f0 = color[0];
    c.f1 = color[1];
    c.f2 = color[2];
    c.f3 = color[3];
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferClearTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view,
                                           VAddr region, VAddr color, i32 mask) {
    if (color == 0) return;
    const std::array<f32, 4> c{mem.Read<f32>(color), mem.Read<f32>(color + 4), mem.Read<f32>(color + 8),
                               mem.Read<f32>(color + 12)};
    RecordClearTexture(mem, cmd_buf, tex, view, region, c, mask);
}

void NvnRuntime::CommandBufferClearTexturei(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view,
                                            VAddr region, VAddr color, i32 mask) {
    if (color == 0) return;
    const std::array<f32, 4> c{static_cast<f32>(mem.Read<i32>(color)), static_cast<f32>(mem.Read<i32>(color + 4)),
                               static_cast<f32>(mem.Read<i32>(color + 8)),
                               static_cast<f32>(mem.Read<i32>(color + 12))};
    RecordClearTexture(mem, cmd_buf, tex, view, region, c, mask);
}

void NvnRuntime::CommandBufferClearTextureui(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view,
                                             VAddr region, VAddr color, i32 mask) {
    if (color == 0) return;
    const std::array<f32, 4> c{static_cast<f32>(mem.Read<u32>(color)), static_cast<f32>(mem.Read<u32>(color + 4)),
                               static_cast<f32>(mem.Read<u32>(color + 8)),
                               static_cast<f32>(mem.Read<u32>(color + 12))};
    RecordClearTexture(mem, cmd_buf, tex, view, region, c, mask);
}

void NvnRuntime::CommandBufferSetBlendColor(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr color) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || color == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetBlendColor;
    c.f0 = mem.Read<f32>(color + 0);
    c.f1 = mem.Read<f32>(color + 4);
    c.f2 = mem.Read<f32>(color + 8);
    c.f3 = mem.Read<f32>(color + 12);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::RecordStencilValue(const GuestMemCallbacks& mem, VAddr cmd_buf, RecordedOp op, i32 faces, i32 value) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = op;
    c.u0 = static_cast<u32>(faces);
    c.u1 = static_cast<u32>(value) & 0xFFu;
    cb->active_list->commands.push_back(std::move(c));
}
void NvnRuntime::CommandBufferSetStencilRef(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 ref) {
    RecordStencilValue(mem, cmd_buf, RecordedOp::SetStencilRef, faces, ref);
}
void NvnRuntime::CommandBufferSetStencilValueMask(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 mask) {
    RecordStencilValue(mem, cmd_buf, RecordedOp::SetStencilValueMask, faces, mask);
}
void NvnRuntime::CommandBufferSetStencilMask(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 mask) {
    RecordStencilValue(mem, cmd_buf, RecordedOp::SetStencilMask, faces, mask);
}

void NvnRuntime::CommandBufferSetDepthClamp(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 enable) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetDepthClamp;
    c.u0 = (enable & 0xFF) != 0 ? 1u : 0u;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetPolygonOffsetClamp(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 factor, f32 units,
                                                    f32 clamp) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::SetPolygonOffset;
    c.f0 = factor;
    c.f1 = units;
    c.f2 = clamp;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferClearDepthStencil(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 depth, i32 depth_mask, i32 stencil, i32 stencil_mask) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || (depth_mask == 0 && stencil_mask == 0)) return;
    RecordedCommand c{};
    c.op = RecordedOp::ClearDepthStencil;
    c.f0 = depth;
    c.u0 = static_cast<u32>(stencil & 0xFF);
    c.u1 = (depth_mask ? 1u : 0u) | (stencil_mask ? 2u : 0u);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferDrawArrays(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, i32 first, i32 count, i32 base_inst, i32 inst_count) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::DrawArrays;
    c.u0 = static_cast<u32>(mode);
    c.u1 = static_cast<u32>(first);
    c.u2 = static_cast<u32>(count);
    c.u3 = static_cast<u32>(base_inst);
    c.u4 = static_cast<u32>(inst_count);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferDrawElements(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, i32 type, i32 count, u64 index_buf, i32 base_vtx, i32 base_inst, i32 inst_count) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::DrawElements;
    c.u0 = static_cast<u32>(mode);
    c.u1 = static_cast<u32>(type);
    c.u2 = static_cast<u32>(count);
    c.u3 = static_cast<u32>(base_vtx);
    c.u4 = static_cast<u32>(base_inst);
    c.u5 = static_cast<u32>(inst_count);
    c.a0 = index_buf;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferDispatchCompute(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 gx, i32 gy, i32 gz) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::DispatchCompute;
    c.u0 = static_cast<u32>(gx);
    c.u1 = static_cast<u32>(gy);
    c.u2 = static_cast<u32>(gz);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferCopyBufferToBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 src, u64 dst, u64 size, i32) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || size == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::CopyBufferToBuffer;
    c.a0 = src;
    c.a1 = dst;
    c.a2 = size;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferCopyBufferToTexture(
    const GuestMemCallbacks& mem, VAddr cmd_buf, u64 src, VAddr dst_tex, VAddr dst_view, VAddr dst_region, i32) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || dst_tex == 0 || dst_region == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::CopyBufferToTexture;
    c.a0 = src;
    c.u0 = EnsureTextureAlive(mem, dst_tex);
    c.u1 = static_cast<u32>(mem.Read<i32>(dst_region + 0));
    c.u2 = static_cast<u32>(mem.Read<i32>(dst_region + 4));
    c.u3 = static_cast<u32>(mem.Read<i32>(dst_region + 8));
    c.u4 = static_cast<u32>(mem.Read<i32>(dst_region + 12));
    c.u5 = static_cast<u32>(mem.Read<i32>(dst_region + 16));
    c.u6 = static_cast<u32>(std::max(1, mem.Read<i32>(dst_region + 20)));
    u32 mip = 0, layer = 0;
    if (dst_view != 0) {
        const u64 w = mem.Read<u64>(dst_view);
        if (w & (1ULL << 56)) mip = static_cast<u32>((w >> 32) & 0xFFu);
        if (w & (1ULL << 57)) layer = static_cast<u32>(w & 0xFFFFu);
    }
    c.u7 = (mip & 0xFFFFu) | (layer << 16);
    c.a1 = cb->copy_row_stride;
    c.a2 = cb->copy_image_stride;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferCopyTextureToTexture(
    const GuestMemCallbacks& mem, VAddr cmd_buf,
    VAddr src_tex, VAddr src_view, VAddr src_region,
    VAddr dst_tex, VAddr dst_view, VAddr dst_region, i32 flags) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || src_tex == 0 || dst_tex == 0 || src_region == 0 || dst_region == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::CopyTextureToTexture;
    c.u0 = EnsureTextureAlive(mem, src_tex);
    c.u1 = EnsureTextureAlive(mem, dst_tex);
    c.words = {
        static_cast<u32>(mem.Read<i32>(src_region + 0)),
        static_cast<u32>(mem.Read<i32>(src_region + 4)),
        static_cast<u32>(mem.Read<i32>(src_region + 8)),
        static_cast<u32>(mem.Read<i32>(dst_region + 0)),
        static_cast<u32>(mem.Read<i32>(dst_region + 4)),
        static_cast<u32>(mem.Read<i32>(dst_region + 8)),
        static_cast<u32>(mem.Read<i32>(src_region + 12)),
        static_cast<u32>(mem.Read<i32>(src_region + 16)),
        static_cast<u32>(std::max(1, mem.Read<i32>(src_region + 20))),
        src_view != 0 ? static_cast<u32>((mem.Read<u64>(src_view) >> 32) & 0xFFu) : 0u,
        src_view != 0 ? static_cast<u32>(mem.Read<u64>(src_view) & 0xFFFFu) : 0u,
        dst_view != 0 ? static_cast<u32>((mem.Read<u64>(dst_view) >> 32) & 0xFFu) : 0u,
        dst_view != 0 ? static_cast<u32>(mem.Read<u64>(dst_view) & 0xFFFFu) : 0u,
        static_cast<u32>(mem.Read<i32>(dst_region + 12)),
        static_cast<u32>(mem.Read<i32>(dst_region + 16)),
        static_cast<u32>(flags),
    };
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferDownsample(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr dst_tex) {
    CommandBufferDownsampleTextureView(mem, cmd_buf, src_tex, 0, dst_tex, 0);
}

void NvnRuntime::CommandBufferDownsampleTextureView(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex,
                                                    VAddr src_view, VAddr dst_tex, VAddr dst_view) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || src_tex == 0 || dst_tex == 0) return;
    const auto view_mip = [&](VAddr view) {
        return view != 0 ? static_cast<u32>((mem.Read<u64>(view) >> 32) & 0xFFu) : 0u;
    };
    const auto view_layer = [&](VAddr view) {
        return view != 0 ? static_cast<u32>(mem.Read<u64>(view) & 0xFFFFu) : 0u;
    };
    const auto extent = [&](VAddr tex, u64 field, u32 mip) {
        return std::max(1u, static_cast<u32>(mem.Read<i32>(tex + field)) >> std::min(mip, 15u));
    };
    const u32 src_mip = view_mip(src_view), dst_mip = view_mip(dst_view);
    RecordedCommand c{};
    c.op = RecordedOp::CopyTextureToTexture;
    c.u0 = EnsureTextureAlive(mem, src_tex);
    c.u1 = EnsureTextureAlive(mem, dst_tex);
    c.words = {
        0, 0, 0, 0, 0, 0,
        extent(src_tex, nvn_off::kTexWidth, src_mip), extent(src_tex, nvn_off::kTexHeight, src_mip), 1,
        src_mip, view_layer(src_view), dst_mip, view_layer(dst_view),
        extent(dst_tex, nvn_off::kTexWidth, dst_mip), extent(dst_tex, nvn_off::kTexHeight, dst_mip),
        static_cast<u32>(kNvnCopyFlagLinearFilter),
    };
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferCopyTextureToBuffer(
    const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr src_view, VAddr src_region, u64 dst, i32 flags) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || src_tex == 0 || src_region == 0 || dst == 0) return;
    // The game reads the copy after a fence, so the submit has to wait for the page to deliver it.
    readback_window_end_ = submit_seq_ + kReadbackSubmitWindow;
    RecordedCommand c{};
    c.op = RecordedOp::CopyTextureToBuffer;
    c.u0 = EnsureTextureAlive(mem, src_tex);
    c.u1 = static_cast<u32>(std::max(0, mem.Read<i32>(src_region + 0)));
    c.u2 = static_cast<u32>(std::max(0, mem.Read<i32>(src_region + 4)));
    c.u3 = static_cast<u32>(std::max(0, mem.Read<i32>(src_region + 8)));
    c.u4 = static_cast<u32>(std::max(0, mem.Read<i32>(src_region + 12)));
    c.u5 = static_cast<u32>(std::max(0, mem.Read<i32>(src_region + 16)));
    c.u6 = static_cast<u32>(std::max(1, mem.Read<i32>(src_region + 20)));
    u32 mip = 0, layer = 0;
    if (src_view != 0) {
        const u64 w = mem.Read<u64>(src_view);
        if (w & (1ULL << 56)) mip = static_cast<u32>((w >> 32) & 0xFFu);
        if (w & (1ULL << 57)) layer = static_cast<u32>(w & 0xFFFFu);
    }
    c.u7 = (mip & 0xFFFFu) | (layer << 16);
    c.a0 = dst;
    c.a1 = cb->copy_row_stride;
    c.a2 = cb->copy_image_stride;
    c.words = {static_cast<u32>(flags)};
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferSetCopyRowStride(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 stride) {
    if (auto* cb = GetCmdBuf(mem, cmd_buf)) {
        cb->copy_row_stride = stride;
    }
}

void NvnRuntime::CommandBufferSetCopyImageStride(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 stride) {
    if (auto* cb = GetCmdBuf(mem, cmd_buf)) {
        cb->copy_image_stride = stride;
    }
}

u64 NvnRuntime::CommandBufferGetCopyRowStride(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    return cb ? cb->copy_row_stride : 0;
}

u64 NvnRuntime::CommandBufferGetCopyImageStride(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    return cb ? cb->copy_image_stride : 0;
}

void NvnRuntime::CommandBufferClearBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 dst, u64 size, i32 value) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || size == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::ClearBuffer;
    c.a0 = dst;
    c.a1 = size;
    c.u0 = static_cast<u32>(value);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferUpdateUniformBuffer(
    const GuestMemCallbacks& mem, VAddr cmd_buf, u64 buffer, u64, u64 update_off, u64 update_size, VAddr data) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    const size_t n = static_cast<size_t>(std::min<u64>(update_size, 0x10000ULL)) & ~size_t{3};
    if (!cb || !cb->recording || n == 0 || data == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::UpdateUniformBuffer;
    c.a0 = buffer + update_off;
    c.bytes.resize(n);
    mem.ReadBytes(data, c.bytes.data(), n);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferBarrier(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 barrier) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::Barrier;
    c.u0 = static_cast<u32>(barrier);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferCallCommands(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_commands, VAddr handles) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || num_commands <= 0 || handles == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::CallCommands;
    c.handles.resize(static_cast<size_t>(num_commands));
    for (i32 i = 0; i < num_commands; ++i) {
        c.handles[static_cast<size_t>(i)] = mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL);
    }
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CopyCommandListCommands(std::vector<RecordedCommand>& dst, const NvnCommandList& src, u32 depth) {
    if (depth > 16) return;
    dst.reserve(dst.size() + src.commands.size());
    for (const auto& cmd : src.commands) {
        if (cmd.op == RecordedOp::CallCommands) {
            for (u64 h : cmd.handles) {
                auto it = recorded_lists_.find(h);
                if (it != recorded_lists_.end() && it->second) {
                    it->second->last_used_seq = ++recorded_list_lru_seq_;
                    it->second->last_exec_submit_seq = submit_seq_;
                    CopyCommandListCommands(dst, *it->second, depth + 1);
                }
            }
        } else {
            dst.push_back(cmd);
        }
    }
}

void NvnRuntime::CommandBufferCopyCommands(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_commands, VAddr handles) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || !cb->active_list || num_commands <= 0 || handles == 0) return;
    for (i32 i = 0; i < num_commands; ++i) {
        const u64 h = mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL);
        auto it = recorded_lists_.find(h);
        if (it != recorded_lists_.end() && it->second) {
            it->second->last_used_seq = ++recorded_list_lru_seq_;
            it->second->last_exec_submit_seq = submit_seq_;
            CopyCommandListCommands(cb->active_list->commands, *it->second, 0);
        }
    }
}

void NvnRuntime::CommandBufferFenceSync(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr sync, i32, i32) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || sync == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::FenceSync;
    c.a0 = sync;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferWaitSync(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr sync) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording || sync == 0) return;
    RecordedCommand c{};
    c.op = RecordedOp::WaitSync;
    c.a0 = sync;
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferPushDebugGroup(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr label) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::PushDebugGroup;
    c.label = mem.ReadCString(label);
    cb->active_list->commands.push_back(std::move(c));
}

void NvnRuntime::CommandBufferPopDebugGroup(const GuestMemCallbacks& mem, VAddr cmd_buf) {
    auto* cb = GetCmdBuf(mem, cmd_buf);
    if (!cb || !cb->recording) return;
    RecordedCommand c{};
    c.op = RecordedOp::PopDebugGroup;
    cb->active_list->commands.push_back(std::move(c));
}

// ============================================================================
// Queue API & Command List Replay -> GpuCmdStream
// ============================================================================

void NvnRuntime::QueueBuilderSetDevice(const GuestMemCallbacks& mem, VAddr b, VAddr dev) { mem.Write<u64>(b + nvn_off::kQBuilderDevice, dev); }
void NvnRuntime::QueueBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr b) {
    mem.WriteZeroes(b + nvn_off::kQBuilderMemory, nvn_off::kQBuilderPriority - nvn_off::kQBuilderMemory);
    mem.Write<i32>(b + nvn_off::kQBuilderPriority, 100);
}
void NvnRuntime::QueueBuilderSetFlags(const GuestMemCallbacks& mem, VAddr b, i32 f) { mem.Write<i32>(b + nvn_off::kQBuilderFlags, f); }
void NvnRuntime::QueueBuilderSetCommandMemorySize(const GuestMemCallbacks& mem, VAddr b, u64 s) {
    mem.Write<u8>(b + nvn_off::kQBuilderCmdSet, 1);
    mem.Write<u32>(b + nvn_off::kQBuilderCmdSize, static_cast<u32>(s));
}
void NvnRuntime::QueueBuilderSetComputeMemorySize(const GuestMemCallbacks& mem, VAddr b, u64 s) {
    mem.Write<u8>(b + nvn_off::kQBuilderCompSet, 1);
    mem.Write<u32>(b + nvn_off::kQBuilderCompSize, static_cast<u32>(s));
}
void NvnRuntime::QueueBuilderSetControlMemorySize(const GuestMemCallbacks& mem, VAddr b, u64 s) {
    mem.Write<u8>(b + nvn_off::kQBuilderCtrlSet, 1);
    mem.Write<u32>(b + nvn_off::kQBuilderCtrlSize, static_cast<u32>(s));
}
void NvnRuntime::QueueBuilderSetCommandFlushThreshold(const GuestMemCallbacks& mem, VAddr b, u64 s) {
    mem.Write<u8>(b + nvn_off::kQBuilderThreshSet, 1);
    mem.Write<u32>(b + nvn_off::kQBuilderThresh, static_cast<u32>(s));
}
void NvnRuntime::QueueBuilderSetQueueMemory(const GuestMemCallbacks& mem, VAddr b, VAddr m, u64 s) {
    mem.Write<u64>(b + nvn_off::kQBuilderMemory, m);
    mem.Write<u32>(b + nvn_off::kQBuilderMemSize, static_cast<u32>(s));
}
void NvnRuntime::QueueBuilderSetQueuePriority(const GuestMemCallbacks& mem, VAddr b, i32 p) { mem.Write<i32>(b + nvn_off::kQBuilderPriority, p); }
u64 NvnRuntime::QueueBuilderGetQueueMemorySize(const GuestMemCallbacks& mem, VAddr b) {
    const u64 cmd = mem.Read<u8>(b + nvn_off::kQBuilderCmdSet) ? mem.Read<u32>(b + nvn_off::kQBuilderCmdSize) : 0x10000ULL;
    const u64 ctrl = mem.Read<u8>(b + nvn_off::kQBuilderCtrlSet) ? mem.Read<u32>(b + nvn_off::kQBuilderCtrlSize) : 0x4000ULL;
    const u64 comp = mem.Read<u8>(b + nvn_off::kQBuilderCompSet) ? mem.Read<u32>(b + nvn_off::kQBuilderCompSize) : 0x40000ULL;
    return cmd + ctrl + AlignUpU64(comp, 0x1000ULL) + 0x10000ULL;
}

i32 NvnRuntime::QueueInitialize(const GuestMemCallbacks& mem, VAddr queue, VAddr builder) {
    const u32 id = next_queue_id_++;
    NvnQueueHost host{};
    host.queue_id = id;
    host.device = builder != 0 ? mem.Read<u64>(builder + nvn_off::kQBuilderDevice) : 0;
    queues_[id] = std::move(host);

    mem.Write<u32>(queue + nvn_off::kQueueIndex, id);
    mem.Write<u32>(queue + nvn_off::kQueueTag, nvn_off::kQueueTagVal);
    mem.Write<u64>(queue + nvn_off::kQueueDevice, host.device);
    return 1;
}

void NvnRuntime::QueueFinalize(const GuestMemCallbacks& mem, VAddr queue) {
    if (queue != 0 && mem.Read<u32>(queue + nvn_off::kQueueTag) == nvn_off::kQueueTagVal) {
        queues_.erase(mem.Read<u32>(queue + nvn_off::kQueueIndex));
        mem.Write<u32>(queue + nvn_off::kQueueTag, 0);
    }
}

u8* NvnRuntime::AllocUploadStaging(size_t size) {
    if (!upload_staging_enabled_ || size == 0) {
        return nullptr;
    }
    const u32 bank = active_staging_bank_;
    auto& primary = upload_staging_[bank];
    auto& cursor = upload_staging_cursor_[bank];
    auto& overflow = overflow_staging_[bank];
    auto& overflow_cursor = overflow_slab_cursor_[bank];

    const size_t aligned = (size + 15u) & ~size_t{15u};
    if (primary.empty()) primary.resize(staging_bank_bytes_);
    // Fast path: fits in primary pre-allocated staging bank without wrapping/clobbering earlier packets.
    if (cursor + aligned <= primary.size()) {
        u8* dst = primary.data() + cursor;
        cursor += aligned;
        return dst;
    }
    // Overflow path: allocate non-wrapping slabs that stay alive until CompleteDrain(bank).
    if (!overflow.empty() &&
        overflow_cursor + aligned <= overflow.back().size()) {
        u8* dst = overflow.back().data() + overflow_cursor;
        overflow_cursor += aligned;
        return dst;
    }
    const size_t slab_bytes = std::max(aligned, staging_bank_bytes_);
    overflow.emplace_back(slab_bytes);
    overflow_cursor = aligned;
    return overflow.back().data();
}

u32 NvnRuntime::BindExpandedIndices(const GuestMemCallbacks& mem, GpuTopology topo, u32 count, VAddr index_va,
                                    u32 index_bytes) {
    const bool quads = topo == GpuTopology::Quads;
    const u32 out_count = quads ? (count / 4u) * 6u : (count >= 3u ? (count - 2u) * 3u : 0u);
    if (out_count == 0) return 0;

    std::vector<u8> guest;
    if (index_va != 0) {
        guest.resize(static_cast<size_t>(count) * index_bytes);
        mem.ReadBytes(index_va, guest.data(), guest.size());
    }
    auto vertex = [&](u32 i) {
        u32 v = i;
        if (index_va != 0) {
            v = 0;
            std::memcpy(&v, guest.data() + static_cast<size_t>(i) * index_bytes, index_bytes);
        }
        return v;
    };
    std::vector<u32> indices;
    indices.reserve(out_count);
    if (quads) {
        for (u32 q = 0; q + 4u <= count; q += 4u) {
            for (const u32 corner : {0u, 1u, 2u, 0u, 2u, 3u}) indices.push_back(vertex(q + corner));
        }
    } else {
        for (u32 i = 1; i + 1u < count; ++i) {
            for (const u32 corner : {0u, i, i + 1u}) indices.push_back(vertex(corner));
        }
    }

    const u64 bytes = static_cast<u64>(out_count) * sizeof(u32);
    if (bytes > expanded_index_size_) {
        if (expanded_index_pool_ != 0) cmd_writer_.EmitDestroyBufferPool(expanded_index_pool_);
        expanded_index_pool_ = next_pool_id_++;
        expanded_index_size_ = std::max<u64>(std::bit_ceil(bytes), 4ULL << 20);
        expanded_index_cursor_ = 0;
        cmd_writer_.EmitCreateBufferPool(expanded_index_pool_, 0, ~0ULL, expanded_index_size_);
    }
    if (expanded_index_cursor_ + bytes > expanded_index_size_) expanded_index_cursor_ = 0;
    const u64 offset = expanded_index_cursor_;
    expanded_index_cursor_ += AlignUpU64(bytes, 16);
    if (u8* dst = AllocUploadStaging(static_cast<size_t>(bytes))) {
        std::memcpy(dst, indices.data(), static_cast<size_t>(bytes));
        cmd_writer_.EmitUploadBufferData(expanded_index_pool_, offset, bytes, reinterpret_cast<uintptr_t>(dst));
    }
    cmd_writer_.EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0, expanded_index_pool_, offset, bytes, 2);
    return out_count;
}

PAddr NvnRuntime::StageOrResolveGuestRange(const GuestMemCallbacks& mem, VAddr cpu_va, u64 size,
                                           PAddr fallback_ram_offset, bool force_snapshot) {
    if (cpu_va == 0 || size == 0) {
        return fallback_ram_offset;
    }
    if (force_snapshot && upload_staging_enabled_ && size <= (4ULL << 20)) {
        if (u8* dst = AllocUploadStaging(static_cast<size_t>(size))) {
            mem.ReadBytes(cpu_va, dst, static_cast<size_t>(size));
            return static_cast<PAddr>(reinterpret_cast<uintptr_t>(dst));
        }
    }
    // Check if [cpu_va, cpu_va + size) is physically contiguous in ram_ at its CURRENT PTEs
    const PAddr first_pa = mem.Translate(cpu_va);
    if (first_pa != 0) {
        bool contiguous = true;
        const u64 first_page = cpu_va & ~0xFFFULL;
        const u64 last_page = (cpu_va + size - 1) & ~0xFFFULL;
        const PAddr base_page_pa = first_pa & ~0xFFFULL;
        for (u64 page = first_page + 0x1000ULL; page <= last_page; page += 0x1000ULL) {
            const PAddr p = mem.Translate(page);
            if (p != base_page_pa + (page - first_page)) {
                contiguous = false;
                break;
            }
        }
        if (contiguous) {
            return first_pa;
        }
    }
    // Scattered/demand-paged guest pages: gather into non-wrapping contiguous staging inside WASM memory
    // (supports arbitrarily large >32 MiB textures without ever clobbering earlier undrained uploads).
    if (upload_staging_enabled_) {
        if (u8* dst = AllocUploadStaging(static_cast<size_t>(size))) {
            mem.ReadBytes(cpu_va, dst, static_cast<size_t>(size));
            return static_cast<PAddr>(reinterpret_cast<uintptr_t>(dst));
        }
    }
    return first_pa != 0 ? first_pa : fallback_ram_offset;
}

// Hashes a copy of [va, va + size) the way GuestMemCallbacks::HashBytes hashes the original.
static u64 HashGuestCopy(VAddr va, const u8* data, u64 size) {
    ContentHash hash;
    for (u64 pos = 0; pos < size;) {
        const u64 chunk = std::min<u64>(size - pos, 0x1000ULL - ((va + pos) & 0xFFFULL));
        hash.Add(data + pos, static_cast<size_t>(chunk));
        pos += chunk;
    }
    return hash.Value();
}

void NvnRuntime::EnsureBufferSliceUploaded(const GuestMemCallbacks& mem, const ResolvedBuffer& res,
                                           u64 upload_sz, bool is_cb1) {
    if (upload_sz == 0 || res.pool_id == 0) return;
    if (res.cpu_accessible) {
        auto pit = pools_.find(res.pool_id);
        if (pit != pools_.end() && res.cpu_va != 0) {
            auto& pool = pit->second;
            SliceCache::Entry* known = pool.uploaded_cpu_slices.Find(res.offset, upload_sz);
            // Fast path 1: already verified/uploaded during this QueueSubmitCommands.
            if (known && known->submit_seq == submit_seq_) {
                return;
            }
            // Fast path 2: large static CPU_CACHED slice with no FlushMappedRange since last upload.
            if (known &&
                (pool.flags & kNvnPoolCpuCached) != 0 &&
                upload_sz > 65536ULL &&
                known->flush_epoch == pool.cpu_flush_epoch) {
                known->submit_seq = submit_seq_;
                return;
            }
            // Content-hash dedup (reads guest RAM once; skips upload & copies straight to staging on miss).
            constexpr u64 kMaxHashSlice = 4ULL << 20;
            if (upload_sz <= kMaxHashSlice) {
                u64 current = 0;
                if (known && mem.HashBytes(res.cpu_va, upload_sz, current) && current == known->content_hash) {
                    known->submit_seq = submit_seq_;
                    known->flush_epoch = pool.cpu_flush_epoch;
                    return;
                }
                // The guest may still be writing, so the remembered hash has to come from the copy.
                u8* staged = upload_staging_enabled_ ? AllocUploadStaging(static_cast<size_t>(upload_sz)) : nullptr;
                u8* copy = staged;
                if (!copy) {
                    if (slice_scratch_.size() < upload_sz) slice_scratch_.resize(static_cast<size_t>(upload_sz));
                    copy = slice_scratch_.data();
                }
                if (mem.ReadBytes(res.cpu_va, copy, static_cast<size_t>(upload_sz))) {
                    const u64 h = HashGuestCopy(res.cpu_va, copy, upload_sz);
                    if (known && known->content_hash == h) {
                        known->submit_seq = submit_seq_;
                        known->flush_epoch = pool.cpu_flush_epoch;
                        return;
                    }
                    const PAddr ram_off = staged
                        ? static_cast<PAddr>(reinterpret_cast<uintptr_t>(staged))
                        : StageOrResolveGuestRange(mem, res.cpu_va, upload_sz, res.ram_offset, /*force_snapshot*/ true);
                    cmd_writer_.EmitUploadBufferData(res.pool_id, res.offset, upload_sz, ram_off);
                    pool.uploaded_cpu_slices.Store(res.offset, upload_sz,
                                                   {submit_seq_, h, pool.cpu_flush_epoch});
                    return;
                }
            }
            pool.uploaded_cpu_slices.Invalidate(res.offset, upload_sz);
        }
        const PAddr ram_off = StageOrResolveGuestRange(
            mem, res.cpu_va, upload_sz, res.ram_offset, /*force_snapshot*/ true);
        cmd_writer_.EmitUploadBufferData(res.pool_id, res.offset, upload_sz, ram_off);
        return;
    }
    if (res.cpu_va == 0) return;
    auto pit = pools_.find(res.pool_id);
    if (pit == pools_.end()) return;
    auto& pool = pit->second;
    if (!is_cb1 && pool.phys_contiguous) return;
    if (pool.OverlapsGpuWritten(res.offset, upload_sz)) return;
    const u64 key = (res.offset << 20) ^ upload_sz;
    if (!pool.uploaded_initial_slices.insert(key).second) return;
    const PAddr ram_off = StageOrResolveGuestRange(
        mem, res.cpu_va, upload_sz, res.ram_offset, /*force_snapshot*/ true);
    cmd_writer_.EmitUploadBufferData(res.pool_id, res.offset, upload_sz, ram_off);
}

void NvnRuntime::FlushDirtyPoolsAndTextures(const GuestMemCallbacks& mem) {
    if (dirty_pool_ids_.empty() && dirty_tex_ids_.empty()) {
        return;
    }
    if (!dirty_pool_ids_.empty()) {
        std::vector<u32> pending_pools;
        pending_pools.swap(dirty_pool_ids_);
        for (u32 pid : pending_pools) {
            auto pit = pools_.find(pid);
            if (pit == pools_.end()) continue;
            auto& pool = pit->second;
            pool.in_dirty_list = false;
            for (const auto& dr : pool.dirty_ranges) {
                const PAddr ram_off = StageOrResolveGuestRange(
                    mem, pool.cpu_va != 0 ? pool.cpu_va + dr.offset : 0, dr.size,
                    pool.guest_ram_offset + dr.offset, /*force_snapshot*/ dr.size <= (1ULL << 20));
                cmd_writer_.EmitUploadBufferData(pid, dr.offset, dr.size, ram_off);
                pool.uploaded_cpu_slices.Invalidate(dr.offset, dr.size);
            }
            pool.dirty_ranges.clear();
        }
    }
    if (!dirty_tex_ids_.empty()) {
        std::vector<u32> pending_texs;
        pending_texs.swap(dirty_tex_ids_);
        for (u32 tid : pending_texs) {
            auto tit = textures_.find(tid);
            if (tit == textures_.end()) continue;
            auto& tex = tit->second;
            tex.in_dirty_list = false;
            if (!tex.host_created || !tex.dirty_upload || tex.host_video_owned || tex.storage_size == 0) {
                continue;
            }
            VAddr tex_cpu_va = 0;
            bool pool_is_virtual = false;
            if (auto pit = pools_.find(tex.pool_id); pit != pools_.end()) {
                pool_is_virtual = pit->second.is_virtual;
                if (!pool_is_virtual && pit->second.cpu_va != 0) {
                    tex_cpu_va = pit->second.cpu_va + tex.pool_offset;
                }
            }
            if (pool_is_virtual || (tex_cpu_va == 0 && tex.guest_ram_offset == 0)) {
                tex.dirty_upload = false;
                tex.initial_pool_upload = false;
                tex.dirty_from_uncached_bind = false;
                continue;
            }
            // Deduplicate unchanged CPU-uncached texture re-uploads BEFORE staging/uploading
            // (e.g. qlaunch 6 MiB font atlas bound every draw in a CPU_UNCACHED pool).
            u64 content_hash = 0xcbf29ce484222325ULL;
            bool hashed = false;
            bool any_nonzero = false;
            if (tex_cpu_va != 0 && tex.storage_size <= (32ULL << 20)) {
                u8 hash_buf[16384];
                u64 off = 0;
                bool ok_read = true;
                while (off < tex.storage_size) {
                    const size_t chunk = static_cast<size_t>(
                        std::min<u64>(sizeof(hash_buf), tex.storage_size - off));
                    if (!mem.ReadBytes(tex_cpu_va + off, hash_buf, chunk)) {
                        ok_read = false;
                        break;
                    }
                    const size_t n64 = chunk / 8;
                    for (size_t i = 0; i < n64; ++i) {
                        u64 w = 0;
                        std::memcpy(&w, hash_buf + i * 8, 8);
                        if (w != 0) any_nonzero = true;
                        content_hash ^= w;
                        content_hash *= 0x100000001b3ULL;
                    }
                    for (size_t i = n64 * 8; i < chunk; ++i) {
                        if (hash_buf[i] != 0) any_nonzero = true;
                        content_hash ^= hash_buf[i];
                        content_hash *= 0x100000001b3ULL;
                    }
                    off += chunk;
                }
                hashed = ok_read;
            }
            if (hashed && tex.initial_pool_upload && !any_nonzero) {
                tex.dirty_upload = false;
                tex.initial_pool_upload = false;
                tex.dirty_from_uncached_bind = false;
                tex.last_upload_hash = content_hash;
                tex.uploaded_once = true;
                continue;
            }
            if (hashed && tex.uploaded_once && tex.dirty_from_uncached_bind &&
                content_hash == tex.last_upload_hash) {
                tex.dirty_upload = false;
                tex.initial_pool_upload = false;
                tex.dirty_from_uncached_bind = false;
                continue;
            }
            const u32 upload_layers = (tex.nvn_target == kNvnTarget3D) ? 1u : std::max(1u, tex.layers);
            const u64 layer_stride = (tex.layer_size > 0)
                ? static_cast<u64>(tex.layer_size)
                : (tex.storage_size / upload_layers);
            const NvnFormatInfo& tex_fmt = GetNvnFormatInfo(tex.nvn_format);
            // Mip chains are only laid out for block-linear 1D/2D/cube storage. 3D volumes would need
            // per-slice addressing as well.
            const u32 upload_levels =
                (tex.is_pitch || tex.nvn_target == kNvnTarget3D) ? 1u : std::max(1u, tex.levels);
            BlockLinearSizeInfo mips;
            if (upload_levels > 1) {
                mips = CalculateBlockLinearSize(
                    tex.width, tex.height, 1, upload_levels, 1, tex_fmt.block_width, tex_fmt.block_height,
                    std::max(1u, tex_fmt.bytes_per_block), 1u << tex.gob_y_log2, 1, 1u << tex.tile_x);
            }
            for (u32 layer = 0; layer < upload_layers; ++layer) {
                const u64 src_layer_off = static_cast<u64>(tex.view_min_layer + layer) * layer_stride;
                if (src_layer_off >= tex.storage_size) {
                    break;
                }
                const u64 layer_bytes = std::min<u64>(layer_stride, tex.storage_size - src_layer_off);
                const PAddr resolved_off = StageOrResolveGuestRange(
                    mem,
                    tex_cpu_va != 0 ? tex_cpu_va + src_layer_off : 0,
                    layer_bytes,
                    tex.guest_ram_offset + src_layer_off,
                    /*force_snapshot*/ !tex.initial_pool_upload && layer_bytes <= (1ULL << 20));
                GpuCmdUploadTexture pkt{};
                pkt.tex_id = tid;
                pkt.array_layer = layer;
                pkt.is_block_linear = tex.is_pitch ? 0u : 1u;
                pkt.gob_height_log2 = tex.gob_y_log2;
                pkt.row_stride = tex.stride;
                // Smallest level first: the host then widens its sampling view once per texture.
                for (u32 level = upload_levels; level-- > 0;) {
                    const u64 level_off = mips.GetMipOffset(level);
                    if (level_off >= layer_bytes) continue;
                    pkt.mip_level = level;
                    pkt.guest_ram_offset = resolved_off + level_off;
                    pkt.byte_size = upload_levels > 1
                                        ? std::min<u64>(mips.GetLevelSize(level), layer_bytes - level_off)
                                        : layer_bytes;
                    cmd_writer_.EmitUploadTexture(pkt);
                }
            }
            if (hashed) {
                tex.last_upload_hash = content_hash;
                tex.uploaded_once = true;
            }
            tex.dirty_upload = false;
            tex.initial_pool_upload = false;
            tex.dirty_from_uncached_bind = false;
        }
    }
}

void NvnRuntime::FlushGraphicsStateBeforeDraw(const GuestMemCallbacks& mem, NvnQueueState& st, GpuTopology topo) {
    if (st.large_fs_id != 0) {
        const u32 variant = ResolveLargeShader(mem, st);
        st.pipeline_dirty |= variant != st.fs_id;
        st.fs_id = variant;
    }
    if (st.viewport_dirty) {
        cmd_writer_.EmitSetViewport(st.vp_x, st.vp_y, st.vp_w, st.vp_h, st.depth_near, st.depth_far);
        st.viewport_dirty = false;
    }
    if (st.scissor_dirty) {
        cmd_writer_.EmitSetScissor(st.sc_x, st.sc_y, st.sc_w, st.sc_h);
        st.scissor_dirty = false;
    }
    if (st.pipeline_dirty || st.last_topology != static_cast<u32>(topo)) {
        GpuCmdSetPipelineState p{};
        u32 effective_vs_id = st.vs_id;
        // NVNviewportSwizzle::NEGATIVE_Y == 3 flips clip-space Y in viewport 0, cancelling or
        // adding to window_origin_mode_'s LowerLeft Y-flip in the compiled vertex shader.
        const bool vp_neg_y = (st.vp_swizzle[1] == 3u);
        if (vp_neg_y && st.vs_id != 0) {
            if (auto vit = vs_neg_y_variants_.find(st.vs_id); vit != vs_neg_y_variants_.end()) {
                effective_vs_id = vit->second;
            } else if (auto sit = vs_sources_.find(st.vs_id); sit != vs_sources_.end()) {
                const bool effective_flip_y = (window_origin_mode_ == 0) ^ true;
                effective_vs_id = CompileOrCacheShader(
                    GpuShaderStage::Vertex, sit->second.shader_bytes, {}, sit->second.cb1_bytes,
                    effective_flip_y);
                vs_neg_y_variants_[st.vs_id] = effective_vs_id;
            }
        }
        p.vs_id = effective_vs_id;
        p.fs_id = st.fs_id;
        p.topology = static_cast<u32>(topo);
        p.cull_mode = st.cull_mode;
        // Facing follows the window origin only. NEGATIVE_Y swizzle already mirrors the geometry in
        // framebuffer space (as it does on hardware), so it must not flip the front face again.
        const bool lower_left = (window_origin_mode_ == 0);
        const bool gpu_cw = lower_left ? st.front_face_ccw : !st.front_face_ccw;
        p.front_face = gpu_cw ? 1u : 0u;
        p.depth_test = st.depth_test;
        p.depth_write = st.depth_write;
        p.depth_func = st.depth_func;
        p.blend_enable = st.blend_enable;
        p.blend_src_rgb = st.blend_src_rgb;
        p.blend_dst_rgb = st.blend_dst_rgb;
        p.blend_op_rgb = st.blend_op_rgb;
        p.blend_src_a = st.blend_src_a;
        p.blend_dst_a = st.blend_dst_a;
        p.blend_op_a = st.blend_op_a;
        p.color_write_mask = st.color_write_mask;
        if (st.polygon_offset_fill) {
            p.depth_bias_slope = st.polygon_offset_factor;
            p.depth_bias = st.polygon_offset_units;
            p.depth_bias_clamp = st.polygon_offset_clamp;
        }
        if (st.stencil != 0) {
            // WebGPU shares these between faces, so use those of the face that can be seen
            const size_t face = st.cull_mode == 1 ? 1 : 0;
            p.stencil = st.stencil;
            p.stencil_masks = st.stencil_read_mask[face] | (static_cast<u32>(st.stencil_write_mask[face]) << 8);
            p.stencil_ref = st.stencil_ref[face];
        }
        u16 flags = kGpuPipelineFlagPerRtWriteMask;
        if (st.depth_clamp) flags |= kGpuPipelineFlagDepthClamp;
        cmd_writer_.EmitSetPipelineState(p, flags);
        st.pipeline_dirty = false;
        st.last_topology = static_cast<u32>(topo);
    }
    if (st.vertex_format_dirty) {
        cmd_writer_.EmitSetVertexFormat(st.vertex_attribs, st.vertex_streams);
        st.vertex_format_dirty = false;
    }
}

void NvnRuntime::WriteBufferFromGpu(const GuestMemCallbacks& mem, const ResolvedBuffer& dst,
                                    const void* data, u64 size) {
    if (dst.cpu_va == 0 || size == 0) return;
    mem.WriteBytes(dst.cpu_va, data, static_cast<size_t>(size));
    const PAddr ram_off = StageOrResolveGuestRange(mem, dst.cpu_va, size, dst.ram_offset, /*force_snapshot*/ true);
    cmd_writer_.EmitUploadBufferData(dst.pool_id, dst.offset, size, ram_off);
    if (auto pit = pools_.find(dst.pool_id); pit != pools_.end()) {
        pit->second.uploaded_cpu_slices.Invalidate(dst.offset, size);
    }
}

void NvnRuntime::FillBufferFromGpu(const GuestMemCallbacks& mem, const ResolvedBuffer& dst, u64 size, u32 value) {
    constexpr u64 kChunk = 1ULL << 20;
    const u64 total = std::min(size, dst.max_size) & ~3ULL;
    if (dst.cpu_va == 0 || total == 0) return;

    const std::vector<u32> pattern(static_cast<size_t>(std::min(total, kChunk) / 4), value);
    for (u64 done = 0; done < total; done += kChunk) {
        mem.WriteBytes(dst.cpu_va + done, pattern.data(), static_cast<size_t>(std::min(kChunk, total - done)));
    }
    // Every chunk holds the same words, so one snapshot serves them all
    const PAddr ram_off = StageOrResolveGuestRange(mem, dst.cpu_va, std::min(total, kChunk), dst.ram_offset,
                                                   /*force_snapshot*/ true);
    for (u64 done = 0; done < total; done += kChunk) {
        cmd_writer_.EmitUploadBufferData(dst.pool_id, dst.offset + done, std::min(kChunk, total - done), ram_off);
    }
    if (auto pit = pools_.find(dst.pool_id); pit != pools_.end()) {
        pit->second.uploaded_cpu_slices.Invalidate(dst.offset, total);
    }
}

void NvnRuntime::WriteReport(const GuestMemCallbacks& mem, u64 addr, u64 value) {
    unmeasured_reports_.erase(addr);
    const auto dst = ResolveGpuAddress(addr);
    if (!dst || dst->max_size < kNvnReportSize) return;
    const u64 ns = DeviceGetCurrentTimestampInNanoseconds();
    const u64 ticks = (ns / 625ULL) * 384ULL + ((ns % 625ULL) * 384ULL) / 625ULL;
    const std::array<u64, 2> report{value, ticks};
    static_assert(sizeof(report) == kNvnReportSize);
    WriteBufferFromGpu(mem, *dst, report.data(), sizeof(report));
}

void NvnRuntime::CompleteSampleReport(const GuestMemCallbacks& mem, u64 addr, u64 samples, u32 seq) {
    WriteReport(mem, addr, samples);
    if (sample_answer_times_.size() >= kMaxSampleAnswerTimes) sample_answer_times_.clear();
    sample_answer_times_[addr] = std::chrono::steady_clock::now();
    open_reports_.erase(seq);
}

// Games draw into small linear targets in cached memory to read the result with the CPU, without a copy command.
void NvnRuntime::NoteCpuReadTarget(const NvnTextureInfo& tex) {
    constexpr u64 kMaxBytes = 64ULL << 10;
    if ((tex.flags & kNvnTexFlagLinearRenderTarget) == 0 || tex.nvn_target != kNvnTarget2D || tex.cpu_va == 0) return;
    if (static_cast<u64>(tex.stride) * tex.height > kMaxBytes) return;
    const auto pool = pools_.find(tex.pool_id);
    if (pool == pools_.end() || !pool->second.cpu_mapped || (pool->second.flags & kNvnPoolCpuCached) == 0) return;
    if (std::ranges::find(cpu_read_targets_, tex.tex_id) == cpu_read_targets_.end()) {
        cpu_read_targets_.push_back(tex.tex_id);
    }
}

void NvnRuntime::ReadBackCpuTargets() {
    for (const u32 tex_id : cpu_read_targets_) {
        const auto it = textures_.find(tex_id);
        if (it == textures_.end()) continue;
        NvnTextureInfo& tex = it->second;
        const u32 row_bytes = tex.width * std::max(1u, GetNvnFormatInfo(tex.nvn_format).bytes_per_block);
        cmd_writer_.EmitReadTexture(tex_id, tex.width, tex.height, ++report_seq_);
        open_reports_.insert(report_seq_);
        target_reads_[report_seq_] = TargetRead{tex_id, tex.cpu_va, row_bytes, std::max(tex.stride, row_bytes), tex.height};
        // What is drawn all the time can be a few frames old, which is much faster than waiting for the GPU
        const bool is_first = tex.last_read_back_submit == 0;
        if (is_first || submit_seq_ - tex.last_read_back_submit > kReadbackSubmitWindow) {
            awaited_report_seq_ = report_seq_;
        }
        tex.last_read_back_submit = submit_seq_;
    }
    cpu_read_targets_.clear();
}

void NvnRuntime::CompleteTargetRead(const GuestMemCallbacks& mem, u32 seq, std::span<const u8> pixels) {
    open_reports_.erase(seq);
    const auto read = target_reads_.extract(seq);
    if (read.empty() || pixels.empty()) return;
    const TargetRead& target = read.mapped();
    const auto it = textures_.find(target.tex_id);
    // The game may have reused the memory in the meantime
    if (it == textures_.end() || it->second.cpu_va != target.cpu_va) return;
    const auto pool = pools_.find(it->second.pool_id);
    if (pool == pools_.end() || pixels.size() < static_cast<size_t>(target.row_bytes) * target.height) return;
    for (u32 row = 0; row < target.height; ++row) {
        mem.WriteBytes(target.cpu_va + static_cast<u64>(row) * target.stride,
                       pixels.data() + static_cast<size_t>(row) * target.row_bytes, target.row_bytes);
    }
    pool->second.uploaded_cpu_slices.Invalidate(it->second.pool_offset, static_cast<u64>(target.stride) * target.height);
}

// The host holds the calling thread until it has handled the queued readback
void NvnRuntime::WaitForReports(u32 seq) {
    if (open_reports_.empty() || *open_reports_.begin() > seq) return;
    PendingGpuReadback job{};
    job.reports = true;
    QueueReadback(job);
}

bool NvnRuntime::EvaluateRenderCondition(const GuestMemCallbacks& mem, i32 mode, u64 addr) const {
    const u64 second = addr + kNvnReportSize;
    // Better to draw something hidden than to lose something visible
    if (unmeasured_reports_.contains(addr) || unmeasured_reports_.contains(second)) return true;
    const auto res = ResolveGpuAddress(addr);
    if (!res || res->cpu_va == 0 || res->max_size < 2 * kNvnReportSize) return true;
    const bool equal = mem.Read<u64>(res->cpu_va) == mem.Read<u64>(res->cpu_va + kNvnReportSize);
    switch (mode) {
        case kNvnRenderIfEqual:    return equal;
        case kNvnRenderIfNotEqual: return !equal;
        default:                   return true;
    }
}

static void SetStencilFaces(NvnQueueState& st, std::array<u8, 2>& faces, const RecordedCommand& cmd) {
    for (u32 face = 0; face < 2; ++face) {
        if (cmd.u0 & (1u << face)) faces[face] = static_cast<u8>(cmd.u1);
    }
    st.pipeline_dirty |= st.stencil != 0;
}

static void TrackFragmentUniforms(NvnQueueState& st, u32 gpu_stage, u32 bank, VAddr cpu_va, u64 size) {
    if (gpu_stage == static_cast<u32>(GpuShaderStage::Fragment) && bank < st.fs_uniforms.size()) {
        st.fs_uniforms[bank] = {cpu_va, size};
    }
}

// The host can't tell how much of a draw was visible, so all of it counts as visible.
static void CountSamplesPassed(NvnQueueState& st) {
    st.samples_passed += static_cast<u64>(std::max(1.0f, std::abs(st.vp_w * st.vp_h)));
}

void NvnRuntime::ExecuteCommandList(const GuestMemCallbacks& mem, NvnQueueHost& queue, const NvnCommandList& list, u32 depth) {
    if (depth > 16) return;
    NvnQueueState& st = queue.state;

    for (const auto& cmd : list.commands) {
        if (replay_lock_ != nullptr && replay_lock_->Contended()) YieldReplay();
        switch (cmd.op) {
            case RecordedOp::BindProgram: {
                const u32 stages = cmd.u0;
                if (stages & (1u << kNvnStageVertex)) {
                    st.vs_id = (cmd.u1 & (1u << kNvnStageVertex)) ? cmd.u2 : 0;
                    st.pipeline_dirty = true;
                }
                if (stages & (1u << kNvnStageFragment)) {
                    st.fs_id = (cmd.u1 & (1u << kNvnStageFragment)) ? cmd.u3 : 0;
                    st.large_fs_id = large_shaders_.contains(st.fs_id) ? st.fs_id : 0;
                    st.pipeline_dirty = true;
                }
                if (stages & (1u << kNvnStageCompute)) {
                    st.cs_id = (cmd.u1 & (1u << kNvnStageCompute)) ? cmd.u4 : 0;
                }
                // Bind per-stage Maxwell compiler constant buffer (cb1) when present on the program.
                const u64* const_addrs = nullptr;
                const u32* const_sizes = nullptr;
                if (cmd.u5 != 0) {
                    if (auto pit = programs_.find(cmd.u5); pit != programs_.end()) {
                        const_addrs = pit->second.const_addrs.data();
                        const_sizes = pit->second.const_sizes.data();
                    }
                }
                if ((!const_addrs || !const_sizes) &&
                    cmd.handles.size() >= kNvnStageCount && cmd.words.size() >= kNvnStageCount) {
                    const_addrs = cmd.handles.data();
                    const_sizes = cmd.words.data();
                }
                if (const_addrs && const_sizes) {
                    for (i32 s = 0; s < kNvnStageCount; ++s) {
                        const u32 bit = 1u << static_cast<u32>(s);
                        if ((stages & bit) == 0 || (cmd.u1 & bit) == 0) continue;
                        const u64 caddr = const_addrs[static_cast<size_t>(s)];
                        const u32 csize = const_sizes[static_cast<size_t>(s)];
                        if (caddr == 0 || csize == 0) continue;
                        if (auto res = ResolveGpuAddress(caddr)) {
                            const u64 sz = std::min<u64>(csize, res->max_size);
                            if (sz == 0) continue;
                            const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                            EnsureBufferSliceUploaded(mem, *res, upload_sz, /*is_cb1*/ true);
                            const u32 gpu_stage = static_cast<u32>(NvnStageToGpuStage(s));
                            cmd_writer_.EmitBindBuffer(
                                GpuCmdOp::BindUniformBuffer, gpu_stage, /*cb1*/ 1u,
                                res->pool_id, res->offset, sz);
                        }
                    }
                }
                break;
            }
            case RecordedOp::BindBlendState: {
                const u64 v = cmd.a0;
                const u32 target = static_cast<u32>(v & 7u);
                if (target != 0u) break;
                st.blend_src_rgb = NvnBlendFactorToGpu(static_cast<u32>((v >> 8) & 0xFFu));
                st.blend_dst_rgb = NvnBlendFactorToGpu(static_cast<u32>((v >> 16) & 0xFFu));
                st.blend_src_a = NvnBlendFactorToGpu(static_cast<u32>((v >> 24) & 0xFFu));
                st.blend_dst_a = NvnBlendFactorToGpu(static_cast<u32>((v >> 32) & 0xFFu));
                const u32 eq = static_cast<u32>((v >> 40) & 0xFFu);
                st.blend_op_rgb = NvnBlendOpToGpu(eq & 7u);
                st.blend_op_a = NvnBlendOpToGpu((eq >> 3) & 7u);
                st.pipeline_dirty = true;
                break;
            }
            case RecordedOp::BindColorState: {
                st.blend_enable = cmd.u0 & 0xFFu;
                st.pipeline_dirty = true;
                break;
            }
            case RecordedOp::BindChannelMaskState: {
                st.color_write_mask = cmd.u0;
                st.pipeline_dirty = true;
                break;
            }
            case RecordedOp::BindDepthStencilState: {
                const u64 v = cmd.a0;
                st.depth_test = (v & 1u) ? 1u : 0u;
                st.depth_write = (v & 2u) ? 1u : 0u;
                st.depth_func = NvnCompareFuncToGpu(static_cast<u32>((v >> 8) & 0xFFu));
                st.stencil = NvnStencilStateToGpu(v);
                st.pipeline_dirty = true;
                break;
            }
            case RecordedOp::BindPolygonState: {
                const u32 cull = cmd.u0 & 0xFFu;       // NVN: 0=NONE, 1=FRONT, 2=BACK, 3=FRONT_AND_BACK
                const u32 ff = (cmd.u0 >> 8) & 0xFFu;  // NVN: 0=CW, 1=CCW
                st.cull_mode = cull <= 3u ? cull : 2u;
                st.front_face_ccw = (ff != 0);
                st.polygon_offset_fill = ((cmd.u0 >> 24) & nvn_off::kPolyOffsetFillBit) != 0;
                st.pipeline_dirty = true;
                break;
            }
            case RecordedOp::SetStencilRef:
                SetStencilFaces(st, st.stencil_ref, cmd);
                break;
            case RecordedOp::SetStencilValueMask:
                SetStencilFaces(st, st.stencil_read_mask, cmd);
                break;
            case RecordedOp::SetStencilMask:
                SetStencilFaces(st, st.stencil_write_mask, cmd);
                break;
            case RecordedOp::SetDepthClamp:
                st.pipeline_dirty = st.pipeline_dirty || st.depth_clamp != (cmd.u0 != 0);
                st.depth_clamp = cmd.u0 != 0;
                break;
            case RecordedOp::SetPolygonOffset:
                if (st.polygon_offset_factor == cmd.f0 && st.polygon_offset_units == cmd.f1 &&
                    st.polygon_offset_clamp == cmd.f2) {
                    break;
                }
                st.polygon_offset_factor = cmd.f0;
                st.polygon_offset_units = cmd.f1;
                st.polygon_offset_clamp = cmd.f2;
                st.pipeline_dirty = st.pipeline_dirty || st.polygon_offset_fill;
                break;
            case RecordedOp::BindMultisampleState:
                break;
            case RecordedOp::BindVertexAttribState: {
                st.vertex_attribs.clear();
                for (u32 loc = 0; loc < cmd.words.size(); ++loc) {
                    const u32 w = cmd.words[loc];
                    if (w & nvn_off::kVertexAttribEnable) {
                        GpuVertexAttrib a{};
                        a.location = loc;
                        a.stream = w & 0x1Fu;
                        a.offset = (w >> 7) & 0x3FFFu;
                        a.format = static_cast<u32>(NvnFormatToGpuFormat(static_cast<i32>((w >> 21) & 0x3FFu)));
                        st.vertex_attribs.push_back(a);
                    }
                }
                st.vertex_format_dirty = true;
                break;
            }
            case RecordedOp::BindVertexStreamState: {
                const size_t n = cmd.words.size() / 2;
                st.vertex_streams.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    st.vertex_streams[i].stride = cmd.words[i * 2 + 0];
                    st.vertex_streams[i].divisor = cmd.words[i * 2 + 1];
                }
                st.vertex_format_dirty = true;
                break;
            }
            case RecordedOp::BindVertexBuffer: {
                if (auto res = ResolveGpuAddress(cmd.a0)) {
                    const u64 sz = cmd.a1 > 0 ? cmd.a1 : res->max_size;
                    if (sz > 0) {
                        const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                        EnsureBufferSliceUploaded(mem, *res, upload_sz);
                    }
                    cmd_writer_.EmitBindBuffer(GpuCmdOp::BindVertexBuffer, 0, cmd.u0, res->pool_id, res->offset, sz);
                }
                break;
            }
            case RecordedOp::BindUniformBuffer: {
                if (auto res = ResolveGpuAddress(cmd.a0)) {
                    const u64 sz = cmd.a1 > 0 ? cmd.a1 : res->max_size;
                    if (sz > 0) {
                        const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                        EnsureBufferSliceUploaded(mem, *res, upload_sz);
                    }
                    // cmd.u0 is already GpuShaderStage (converted in CommandBufferBindUniformBuffer).
                    // Maxwell / NVN constant buffer banks: cb0=driver, cb1=compiler consts, cb2=internal,
                    // cb3..cb15 = NVN user uniform buffers index 0..12.
                    const u32 cbuf_bank = cmd.u1 + 3u;
                    TrackFragmentUniforms(st, cmd.u0, cbuf_bank, res->cpu_va, sz);
                    cmd_writer_.EmitBindBuffer(GpuCmdOp::BindUniformBuffer, cmd.u0, cbuf_bank, res->pool_id, res->offset, sz);
                }
                break;
            }
            case RecordedOp::BindUniformBuffersDeferred: {
                const u32 count = std::min<u32>(cmd.u2, 32u);
                for (u32 i = 0; i < count; ++i) {
                    const u64 addr = mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 16ULL);
                    const u64 req_sz = mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 16ULL + 8ULL);
                    if (auto res = ResolveGpuAddress(addr)) {
                        const u64 sz = req_sz > 0 ? req_sz : res->max_size;
                        if (sz > 0) {
                            const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                            EnsureBufferSliceUploaded(mem, *res, upload_sz);
                        }
                        const u32 cbuf_bank = (cmd.u1 + i) + 3u;
                        TrackFragmentUniforms(st, cmd.u0, cbuf_bank, res->cpu_va, sz);
                        cmd_writer_.EmitBindBuffer(GpuCmdOp::BindUniformBuffer, cmd.u0, cbuf_bank, res->pool_id, res->offset, sz);
                    }
                }
                break;
            }
            case RecordedOp::BindStorageBuffer: {
                if (auto res = ResolveGpuAddress(cmd.a0)) {
                    const u64 sz = cmd.a1 > 0 ? cmd.a1 : res->max_size;
                    if (sz > 0) {
                        const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                        EnsureBufferSliceUploaded(mem, *res, upload_sz);
                        if (auto pit = pools_.find(res->pool_id); pit != pools_.end()) {
                            pit->second.MarkGpuWritten(res->offset, upload_sz);
                            pit->second.uploaded_cpu_slices.Invalidate(res->offset, upload_sz);
                        }
                    }
                    cmd_writer_.EmitBindBuffer(GpuCmdOp::BindStorageBuffer, cmd.u0, cmd.u1, res->pool_id, res->offset, sz);
                }
                break;
            }
            case RecordedOp::BindStorageBuffersDeferred: {
                const u32 count = std::min<u32>(cmd.u2, 32u);
                for (u32 i = 0; i < count; ++i) {
                    const u64 addr = mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 16ULL);
                    const u64 req_sz = mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 16ULL + 8ULL);
                    if (auto res = ResolveGpuAddress(addr)) {
                        const u64 sz = req_sz > 0 ? req_sz : res->max_size;
                        if (sz > 0) {
                            const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                            EnsureBufferSliceUploaded(mem, *res, upload_sz);
                            if (auto pit = pools_.find(res->pool_id); pit != pools_.end()) {
                                pit->second.MarkGpuWritten(res->offset, upload_sz);
                                pit->second.uploaded_cpu_slices.Invalidate(res->offset, upload_sz);
                            }
                        }
                        cmd_writer_.EmitBindBuffer(GpuCmdOp::BindStorageBuffer, cmd.u0, cmd.u1 + i, res->pool_id, res->offset, sz);
                    }
                }
                break;
            }
            case RecordedOp::SetTexturePool:
                st.active_tex_pool_id = cmd.u0;
                break;
            case RecordedOp::SetSamplerPool:
                st.active_samp_pool_id = cmd.u0;
                break;
            case RecordedOp::BindTexture:
            case RecordedOp::BindTexturesDeferred: {
                const bool deferred = (cmd.op == RecordedOp::BindTexturesDeferred);
                const u32 count = deferred ? std::min<u32>(cmd.u2, 64u) : 1u;
                for (u32 i = 0; i < count; ++i) {
                    const u64 handle = deferred ? mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 8ULL) : cmd.a0;
                    const u32 tex_slot = static_cast<u32>(handle & 0xFFFFFu);
                    const u32 samp_slot = static_cast<u32>((handle >> 20) & 0xFFFu);
                    u32 tex_id = 0, samp_id = 0;
                    if (auto tp = tex_pools_.find(st.active_tex_pool_id); tp != tex_pools_.end()) {
                        if (auto ti = tp->second.slot_to_resource_id.find(tex_slot); ti != tp->second.slot_to_resource_id.end()) {
                            tex_id = ti->second;
                        }
                    }
                    if (auto sp = samp_pools_.find(st.active_samp_pool_id); sp != samp_pools_.end()) {
                        if (auto si = sp->second.slot_to_resource_id.find(samp_slot); si != sp->second.slot_to_resource_id.end()) {
                            samp_id = si->second;
                        }
                    }
                    tex_id = ResolveBoundTextureId(tex_id);
                    if (auto tit = textures_.find(tex_id); tit != textures_.end()) {
                        EnsureHostTextureCreated(tit->second);
                        if (!tit->second.host_video_owned && !tit->second.gpu_rendered &&
                            tit->second.last_uncached_check_seq != submit_seq_) {
                            if (auto pit = pools_.find(tit->second.pool_id);
                                pit != pools_.end() &&
                                (pit->second.flags & kNvnPoolCpuUncached) != 0 &&
                                (pit->second.flags & kNvnPoolCpuNoAccess) == 0 &&
                                pit->second.cpu_va != 0 &&
                                (pit->second.cpu_mapped || tit->second.is_pitch ||
                                 tit->second.storage_size <= (4ULL << 20))) {
                                tit->second.last_uncached_check_seq = submit_seq_;
                                if (!tit->second.dirty_upload) {
                                    tit->second.dirty_from_uncached_bind = true;
                                }
                                MarkTextureDirty(tit->second);
                            }
                        }
                    }
                    const u32 dst_slot = cmd.u1 + i;
                    if (cmd.u0 < kNvnStageCount && dst_slot < 32) {
                        st.sep_textures[cmd.u0][dst_slot] = tex_id;
                        st.sep_samplers[cmd.u0][dst_slot] = samp_id;
                    }
                    cmd_writer_.EmitBindTextureSampler(cmd.u0, dst_slot, tex_id, samp_id);
                }
                break;
            }
            case RecordedOp::BindSeparateTexture:
            case RecordedOp::BindSeparateTexturesDeferred: {
                const bool deferred = (cmd.op == RecordedOp::BindSeparateTexturesDeferred);
                const u32 count = deferred ? std::min<u32>(cmd.u2, 64u) : 1u;
                for (u32 i = 0; i < count; ++i) {
                    const u64 handle = deferred ? mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 8ULL) : cmd.a0;
                    const u32 tex_slot = static_cast<u32>(handle & 0xFFFFFu);
                    u32 tex_id = 0;
                    if (auto tp = tex_pools_.find(st.active_tex_pool_id); tp != tex_pools_.end()) {
                        if (auto ti = tp->second.slot_to_resource_id.find(tex_slot); ti != tp->second.slot_to_resource_id.end()) {
                            tex_id = ti->second;
                        }
                    }
                    tex_id = ResolveBoundTextureId(tex_id);
                    if (auto tit = textures_.find(tex_id); tit != textures_.end()) {
                        EnsureHostTextureCreated(tit->second);
                        if (!tit->second.host_video_owned && !tit->second.gpu_rendered &&
                            tit->second.last_uncached_check_seq != submit_seq_) {
                            if (auto pit = pools_.find(tit->second.pool_id);
                                pit != pools_.end() &&
                                (pit->second.flags & kNvnPoolCpuUncached) != 0 &&
                                (pit->second.flags & kNvnPoolCpuNoAccess) == 0 &&
                                pit->second.cpu_va != 0 &&
                                (pit->second.cpu_mapped || tit->second.is_pitch ||
                                 tit->second.storage_size <= (4ULL << 20))) {
                                tit->second.last_uncached_check_seq = submit_seq_;
                                if (!tit->second.dirty_upload) {
                                    tit->second.dirty_from_uncached_bind = true;
                                }
                                MarkTextureDirty(tit->second);
                            }
                        }
                    }
                    const u32 dst_slot = cmd.u1 + i;
                    if (cmd.u0 < kNvnStageCount && dst_slot < 32) {
                        st.sep_textures[cmd.u0][dst_slot] = tex_id;
                        cmd_writer_.EmitBindTextureSampler(cmd.u0, dst_slot, tex_id, st.sep_samplers[cmd.u0][dst_slot]);
                    }
                }
                break;
            }
            case RecordedOp::BindSeparateSampler:
            case RecordedOp::BindSeparateSamplersDeferred: {
                const bool deferred = (cmd.op == RecordedOp::BindSeparateSamplersDeferred);
                const u32 count = deferred ? std::min<u32>(cmd.u2, 64u) : 1u;
                for (u32 i = 0; i < count; ++i) {
                    const u64 handle = deferred ? mem.Read<u64>(cmd.a0 + static_cast<u64>(i) * 8ULL) : cmd.a0;
                    const u32 samp_slot = static_cast<u32>((handle >> 20) & 0xFFFu);
                    u32 samp_id = 0;
                    if (auto sp = samp_pools_.find(st.active_samp_pool_id); sp != samp_pools_.end()) {
                        if (auto si = sp->second.slot_to_resource_id.find(samp_slot); si != sp->second.slot_to_resource_id.end()) {
                            samp_id = si->second;
                        }
                    }
                    const u32 dst_slot = cmd.u1 + i;
                    if (cmd.u0 < kNvnStageCount && dst_slot < 32) {
                        st.sep_samplers[cmd.u0][dst_slot] = samp_id;
                        EnsureHostTextureCreatedById(st.sep_textures[cmd.u0][dst_slot]);
                        cmd_writer_.EmitBindTextureSampler(cmd.u0, dst_slot, st.sep_textures[cmd.u0][dst_slot], samp_id);
                    }
                }
                break;
            }
            case RecordedOp::SetRenderTargets: {
                // The previous targets may have been drawn to after another view of their memory was updated
                for (const u32 old_id : st.last_rt.color_tex_ids) {
                    if (auto oit = textures_.find(old_id); oit != textures_.end() && !oit->second.sample_peers.empty()) {
                        oit->second.last_render_seq = ++render_seq_;
                    }
                }
                GpuCmdSetRenderTargets pkt{};
                pkt.color_count = cmd.u0;
                pkt.depth_tex_id = cmd.u1;
                pkt.width = cmd.u2;
                pkt.height = cmd.u3;
                for (u32 i = 0; i < 8 && i < cmd.words.size(); ++i) {
                    pkt.color_tex_ids[i] = cmd.words[i];
                    if (8 + i < cmd.words.size()) {
                        pkt.color_view_formats[i] = static_cast<u8>(cmd.words[8 + i] & 0xFFu);
                    }
                    if (16 + i < cmd.words.size()) {
                        pkt.color_view_mips[i] = static_cast<u8>(cmd.words[16 + i] & 0xFFu);
                    }
                    if (24 + i < cmd.words.size()) {
                        pkt.color_view_layers[i] = static_cast<u16>(cmd.words[24 + i] & 0xFFFFu);
                    }
                    if (pkt.color_tex_ids[i] != 0) {
                        pkt.color_tex_ids[i] = CanonicalAliasId(pkt.color_tex_ids[i]);
                        SyncSampleAliases(pkt.color_tex_ids[i]);
                    }
                    if (auto tit = textures_.find(pkt.color_tex_ids[i]); tit != textures_.end()) {
                        MarkTextureGpuRendered(tit->second);
                    }
                }
                if (33 < cmd.words.size()) {
                    pkt.depth_view_mip = static_cast<u8>(cmd.words[32] & 0xFFu);
                    pkt.depth_view_layer = static_cast<u16>(cmd.words[33] & 0xFFFFu);
                }
                if (pkt.depth_tex_id != 0) {
                    if (auto dit = textures_.find(pkt.depth_tex_id); dit != textures_.end()) {
                        MarkTextureGpuRendered(dit->second);
                    }
                }
                cmd_writer_.EmitSetRenderTargets(pkt);
                st.last_rt = pkt;
                st.has_last_rt = true;
                break;
            }
            case RecordedOp::SetViewport:
                st.vp_x = cmd.f0; st.vp_y = cmd.f1; st.vp_w = cmd.f2; st.vp_h = cmd.f3;
                st.viewport_dirty = true;
                break;
            case RecordedOp::SetViewportSwizzles: {
                const std::array<u32, 4> next{cmd.u0, cmd.u1, cmd.u2, cmd.u3};
                if (st.vp_swizzle != next) {
                    st.vp_swizzle = next;
                    st.pipeline_dirty = true;
                }
                break;
            }
            case RecordedOp::SetDepthRange:
                st.depth_near = cmd.f0; st.depth_far = cmd.f1;
                st.viewport_dirty = true;
                break;
            case RecordedOp::SetScissor:
                st.sc_x = static_cast<i32>(cmd.u0);
                st.sc_y = static_cast<i32>(cmd.u1);
                st.sc_w = static_cast<i32>(cmd.u2);
                st.sc_h = static_cast<i32>(cmd.u3);
                st.scissor_dirty = true;
                break;
            case RecordedOp::SetRasterizerDiscard:
                st.rasterizer_discard = (cmd.u0 != 0);
                break;
            case RecordedOp::SetRenderEnable:
                st.render_enable = (cmd.u0 != 0);
                break;
            case RecordedOp::SetRenderEnableConditional:
                st.render_enable = EvaluateRenderCondition(mem, static_cast<i32>(cmd.u0), cmd.a0);
                break;
            case RecordedOp::ReportValue:
                WriteReport(mem, cmd.a0, cmd.u0);
                break;
            case RecordedOp::ReportCounter:
                if (cmd.u0 == kNvnCounterTimestamp || cmd.u0 == kNvnCounterTimestampTop) {
                    WriteReport(mem, cmd.a0, 0);
                } else {
                    if (cmd.u0 == kNvnCounterSamplesPassed) {
                        cmd_writer_.EmitReportSamples(cmd.a0, st.samples_passed, ++report_seq_);
                        open_reports_.insert(report_seq_);
                        // A count that is taken every frame can be a few frames old, which is much
                        // faster than waiting for the GPU
                        const auto answered = sample_answer_times_.find(cmd.a0);
                        if (answered == sample_answer_times_.end() ||
                            std::chrono::steady_clock::now() - answered->second > kSampleAnswerLifetime) {
                            awaited_report_seq_ = report_seq_;
                        }
                    }
                    unmeasured_reports_.insert(cmd.a0);
                }
                break;
            case RecordedOp::ResetCounter:
                if (cmd.u0 == kNvnCounterSamplesPassed) {
                    cmd_writer_.EmitResetSamples();
                    st.samples_passed = 0;
                }
                break;
            case RecordedOp::ClearColor:
                if (!st.render_enable) break;
                if (st.scissor_dirty) {
                    cmd_writer_.EmitSetScissor(st.sc_x, st.sc_y, st.sc_w, st.sc_h);
                    st.scissor_dirty = false;
                }
                cmd_writer_.EmitClearColor(cmd.u0, cmd.f0, cmd.f1, cmd.f2, cmd.f3, cmd.u1);
                break;
            case RecordedOp::ClearDepthStencil:
                if (!st.render_enable) break;
                if (st.scissor_dirty) {
                    cmd_writer_.EmitSetScissor(st.sc_x, st.sc_y, st.sc_w, st.sc_h);
                    st.scissor_dirty = false;
                }
                cmd_writer_.EmitClearDepthStencil(cmd.f0, cmd.u0, cmd.u1);
                break;
            case RecordedOp::ClearTexture: {
                // Clear through a temporary render target binding, then restore the guest's targets.
                const u32 clear_id = CanonicalAliasId(cmd.u0);
                auto tit = textures_.find(clear_id);
                if (tit == textures_.end()) break;
                auto& td = tit->second;
                EnsureHostTextureCreated(td);
                MarkTextureGpuRendered(td);
                const u32 mip = std::min(cmd.u2, 15u);
                const u32 mw = std::max(1u, td.width >> mip);
                const u32 mh = std::max(1u, td.height >> mip);
                i32 rx = static_cast<i32>(cmd.words.size() > 0 ? cmd.words[0] : 0);
                i32 ry = static_cast<i32>(cmd.words.size() > 1 ? cmd.words[1] : 0);
                i32 rw = static_cast<i32>(cmd.words.size() > 2 ? cmd.words[2] : 0);
                i32 rh = static_cast<i32>(cmd.words.size() > 3 ? cmd.words[3] : 0);
                if (rw <= 0 || rh <= 0) {
                    rx = 0; ry = 0;
                    rw = static_cast<i32>(mw); rh = static_cast<i32>(mh);
                }
                for (u32 l = 0; l < cmd.u4; ++l) {
                    GpuCmdSetRenderTargets pkt{};
                    pkt.color_count = 1;
                    pkt.color_tex_ids[0] = clear_id;
                    pkt.color_view_formats[0] = static_cast<u8>(cmd.u5 & 0xFFu);
                    pkt.color_view_mips[0] = static_cast<u8>(mip);
                    pkt.color_view_layers[0] = static_cast<u16>((cmd.u3 + l) & 0xFFFFu);
                    pkt.width = mw;
                    pkt.height = mh;
                    cmd_writer_.EmitSetRenderTargets(pkt);
                    cmd_writer_.EmitSetScissor(rx, ry, rw, rh);
                    cmd_writer_.EmitClearColor(0, cmd.f0, cmd.f1, cmd.f2, cmd.f3, cmd.u1);
                }
                GpuCmdSetRenderTargets restore{};
                if (st.has_last_rt) restore = st.last_rt;
                cmd_writer_.EmitSetRenderTargets(restore);
                st.scissor_dirty = true;
                break;
            }
            case RecordedOp::SetBlendColor:
                cmd_writer_.EmitSetBlendConstant(cmd.f0, cmd.f1, cmd.f2, cmd.f3);
                break;
            case RecordedOp::DrawArrays: {
                if (st.rasterizer_discard || !st.render_enable || st.cull_mode == 3u) break;
                CountSamplesPassed(st);
                FlushDirtyPoolsAndTextures(mem);
                const GpuTopology topo = NvnPrimitiveToGpuTopology(static_cast<i32>(cmd.u0));
                if (NeedsExpandedIndices(topo)) {
                    if (const u32 n = BindExpandedIndices(mem, topo, cmd.u2, 0, 0)) {
                        FlushGraphicsStateBeforeDraw(mem, st, GpuTopology::TriangleList);
                        cmd_writer_.EmitDrawElements(GpuTopology::TriangleList, 2, n, 0, cmd.u1, cmd.u3, cmd.u4);
                    }
                    break;
                }
                FlushGraphicsStateBeforeDraw(mem, st, topo);
                cmd_writer_.EmitDrawArrays(topo, cmd.u1, cmd.u2, cmd.u3, cmd.u4);
                break;
            }
            case RecordedOp::DrawElements: {
                if (st.rasterizer_discard || !st.render_enable || st.cull_mode == 3u) break;
                CountSamplesPassed(st);
                FlushDirtyPoolsAndTextures(mem);
                const GpuTopology topo = NvnPrimitiveToGpuTopology(static_cast<i32>(cmd.u0));
                if (auto res = ResolveGpuAddress(cmd.a0)) {
                    const u32 elem_bytes = cmd.u1 == 0 ? 1u : (cmd.u1 == 1 ? 2u : 4u);
                    const u64 sz = std::min<u64>(static_cast<u64>(cmd.u2) * elem_bytes, res->max_size);
                    if (NeedsExpandedIndices(topo) && res->cpu_va != 0) {
                        const u32 count = static_cast<u32>(sz / elem_bytes);
                        if (const u32 n = BindExpandedIndices(mem, topo, count, res->cpu_va, elem_bytes)) {
                            FlushGraphicsStateBeforeDraw(mem, st, GpuTopology::TriangleList);
                            cmd_writer_.EmitDrawElements(GpuTopology::TriangleList, 2, n, 0, cmd.u3, cmd.u4, cmd.u5);
                        }
                        break;
                    }
                    if (sz > 0) {
                        const u64 upload_sz = std::min<u64>(res->max_size, (sz + 3ULL) & ~3ULL);
                        EnsureBufferSliceUploaded(mem, *res, upload_sz);
                    }
                    cmd_writer_.EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0, res->pool_id, res->offset, sz, cmd.u1);
                }
                FlushGraphicsStateBeforeDraw(mem, st, topo);
                cmd_writer_.EmitDrawElements(topo, cmd.u1, cmd.u2, 0, cmd.u3, cmd.u4, cmd.u5);
                break;
            }
            case RecordedOp::DispatchCompute:
                FlushDirtyPoolsAndTextures(mem);
                cmd_writer_.EmitDispatchCompute(st.cs_id, cmd.u0, cmd.u1, cmd.u2);
                break;
            case RecordedOp::CopyBufferToBuffer: {
                auto src = ResolveGpuAddress(cmd.a0);
                auto dst = ResolveGpuAddress(cmd.a1);
                if (src && dst) {
                    const u64 sz = std::min<u64>(cmd.a2, std::min<u64>(src->max_size, dst->max_size));
                    if (sz > 0) {
                        const u64 upload_sz = std::min<u64>(src->max_size, (sz + 3ULL) & ~3ULL);
                        EnsureBufferSliceUploaded(mem, *src, upload_sz);
                    }
                    cmd_writer_.EmitCopyBufferToBuffer(src->pool_id, src->offset, dst->pool_id, dst->offset, cmd.a2);
                    if (auto dpit = pools_.find(dst->pool_id); dpit != pools_.end()) {
                        dpit->second.MarkGpuWritten(dst->offset, sz);
                        dpit->second.uploaded_cpu_slices.Invalidate(dst->offset, sz);
                    }
                    if (src->cpu_va != 0 && dst->cpu_va != 0 && sz > 0 && sz <= (16ULL << 20)) {
                        const auto spit = pools_.find(src->pool_id);
                        const bool src_gpu_dirty =
                            spit != pools_.end() && spit->second.OverlapsGpuWritten(src->offset, sz);
                        if (src->cpu_accessible || !src_gpu_dirty) {
                            std::vector<u8> tmp(static_cast<size_t>(sz));
                            mem.ReadBytes(src->cpu_va, tmp.data(), tmp.size());
                            mem.WriteBytes(dst->cpu_va, tmp.data(), tmp.size());
                        }
                    }
                }
                break;
            }
            case RecordedOp::CopyBufferToTexture: {
                if (auto src = ResolveGpuAddress(cmd.a0)) {
                    GpuCmdCopyBufferToTexture pkt{};
                    pkt.src_pool = src->pool_id;
                    pkt.dst_tex = cmd.u0;
                    pkt.src_off = src->offset;
                    pkt.x = cmd.u1; pkt.y = cmd.u2; pkt.z = cmd.u3;
                    pkt.w = cmd.u4; pkt.h = cmd.u5; pkt.d = cmd.u6;
                    pkt.mip = cmd.u7 & 0xFFFFu;
                    pkt.layer = cmd.u7 >> 16;
                    u64 upload_sz = src->max_size;
                    bool emitted_direct_upload = false;
                    GpuCmdUploadTexture direct_up{};
                    if (auto it = textures_.find(pkt.dst_tex); it != textures_.end()) {
                        auto& td = it->second;
                        td.dirty_upload = false;
                        td.initial_pool_upload = false;
                        td.uploaded_once = true;
                        EnsureHostTextureCreated(td);
                        const NvnFormatInfo& fmt = GetNvnFormatInfo(td.nvn_format);
                        const u32 bw = std::max(1u, fmt.block_width);
                        const u32 bh = std::max(1u, fmt.block_height);
                        const u32 w = std::max(1u, pkt.w ? pkt.w : td.width);
                        const u32 h = std::max(1u, pkt.h ? pkt.h : td.height);
                        const u32 d = std::max(1u, pkt.d ? pkt.d : 1u);
                        const u64 blocks_x = (static_cast<u64>(w) + bw - 1u) / bw;
                        const u64 blocks_y = (static_cast<u64>(h) + bh - 1u) / bh;
                        const u64 row_bytes = blocks_x * std::max<u32>(1u, fmt.bytes_per_block);
                        const u64 eff_row_bytes = (cmd.a1 >= row_bytes) ? cmd.a1 : row_bytes;
                        const u64 slice_bytes = (cmd.a2 >= eff_row_bytes * blocks_y)
                                                    ? cmd.a2
                                                    : (eff_row_bytes * blocks_y);
                        const u64 est = slice_bytes * d;
                        if (est > 0) upload_sz = std::min<u64>(est, src->max_size);
                        const u32 mip_w = std::max(1u, td.width >> pkt.mip);
                        const u32 mip_h = std::max(1u, td.height >> pkt.mip);
                        if (src->cpu_accessible && pkt.x == 0 && pkt.y == 0 && pkt.z == 0 &&
                            w == mip_w && h == mip_h && d == 1u && est > 0 && est <= src->max_size) {
                            const PAddr ram_off = StageOrResolveGuestRange(
                                mem, src->cpu_va, est, src->ram_offset, /*force_snapshot*/ true);
                            direct_up.tex_id = pkt.dst_tex;
                            direct_up.mip_level = pkt.mip;
                            direct_up.array_layer = pkt.layer;
                            direct_up.is_block_linear = 0u;
                            direct_up.gob_height_log2 = 0u;
                            direct_up.row_stride = static_cast<u32>(eff_row_bytes);
                            direct_up.guest_ram_offset = ram_off;
                            direct_up.byte_size = est;
                            cmd_writer_.EmitUploadTexture(direct_up);
                            emitted_direct_upload = true;
                        }
                    }
                    if (!emitted_direct_upload) {
                        if (src->cpu_accessible && upload_sz > 0) {
                            const PAddr ram_off = StageOrResolveGuestRange(mem, src->cpu_va, upload_sz, src->ram_offset, /*force_snapshot*/ true);
                            cmd_writer_.EmitUploadBufferData(src->pool_id, src->offset, upload_sz, ram_off);
                        }
                        cmd_writer_.EmitCopyBufferToTexture(pkt);
                    }
                    // Propagate buffer-to-texture uploads to any registered view aliases of dst_tex.
                    for (auto& [aid, ainfo] : textures_) {
                        if (ainfo.base_tex_id != pkt.dst_tex) continue;
                        if (pkt.layer < ainfo.view_min_layer ||
                            pkt.layer >= ainfo.view_min_layer + ainfo.layers) {
                            continue;
                        }
                        ainfo.dirty_upload = false;
                        ainfo.initial_pool_upload = false;
                        ainfo.uploaded_once = true;
                        EnsureHostTextureCreated(ainfo);
                        if (emitted_direct_upload) {
                            GpuCmdUploadTexture aup = direct_up;
                            aup.tex_id = aid;
                            aup.array_layer = pkt.layer - ainfo.view_min_layer;
                            cmd_writer_.EmitUploadTexture(aup);
                        } else {
                            GpuCmdCopyBufferToTexture apkt = pkt;
                            apkt.dst_tex = aid;
                            apkt.layer = pkt.layer - ainfo.view_min_layer;
                            cmd_writer_.EmitCopyBufferToTexture(apkt);
                        }
                    }
                }
                break;
            }
            case RecordedOp::CopyTextureToTexture: {
                if (cmd.words.size() >= 16) {
                    EnsureHostTextureCreatedById(cmd.u0);
                    if (auto sit = textures_.find(cmd.u0);
                        sit != textures_.end() && sit->second.dirty_upload) {
                        FlushDirtyPoolsAndTextures(mem);
                    }
                    const u32 src_id = ResolveBoundTextureId(cmd.u0);
                    if (auto dit = textures_.find(cmd.u1); dit != textures_.end()) {
                        MarkTextureGpuRendered(dit->second);
                    }
                    GpuCmdCopyTextureToTexture pkt{};
                    pkt.src_tex = src_id;
                    pkt.dst_tex = cmd.u1;
                    pkt.src_x = cmd.words[0]; pkt.src_y = cmd.words[1]; pkt.src_z = cmd.words[2];
                    pkt.dst_x = cmd.words[3]; pkt.dst_y = cmd.words[4]; pkt.dst_z = cmd.words[5];
                    pkt.width = cmd.words[6]; pkt.height = cmd.words[7]; pkt.depth = cmd.words[8];
                    pkt.src_mip = cmd.words[9]; pkt.src_layer = cmd.words[10];
                    pkt.dst_mip = cmd.words[11]; pkt.dst_layer = cmd.words[12];
                    if (cmd.words[13] != pkt.width || cmd.words[14] != pkt.height) {
                        pkt.dst_width = static_cast<u16>(cmd.words[13]);
                        pkt.dst_height = static_cast<u16>(cmd.words[14]);
                    }
                    const bool linear = (cmd.words[15] & kNvnCopyFlagLinearFilter) != 0;
                    cmd_writer_.EmitCopyTextureToTexture(pkt, linear ? kGpuCopyFlagLinearFilter : 0);
                }
                break;
            }
            case RecordedOp::CopyTextureToBuffer: {
                EnsureHostTextureCreatedById(cmd.u0);
                FlushDirtyPoolsAndTextures(mem);
                auto dst = ResolveGpuAddress(cmd.a0);
                // It may have been drawn through another texture on the same memory
                auto tit = textures_.find(ResolveBoundTextureId(cmd.u0));
                if (dst && dst->cpu_va != 0 && dst->max_size > 0 && tit != textures_.end()) {
                    const NvnTextureInfo& tex = tit->second;
                    const u32 mip = cmd.u7 & 0xFFFFu;
                    const u32 view_layer = cmd.u7 >> 16;
                    const u32 mip_w = std::max(1u, tex.width >> mip);
                    const u32 mip_h = std::max(1u, tex.height >> mip);
                    const u32 x = cmd.u1;
                    const u32 y = cmd.u2;
                    const u32 z = cmd.u3;
                    const u32 w = cmd.u4 ? cmd.u4 : mip_w;
                    const u32 h = cmd.u5 ? cmd.u5 : mip_h;
                    const u32 d = std::max(1u, cmd.u6);
                    if (w > 0 && h > 0) {
                        const NvnFormatInfo& fmt = GetNvnFormatInfo(tex.nvn_format);
                        const u32 bpp = std::max(1u, fmt.bytes_per_block);
                        const u32 flags = cmd.words.empty() ? 0u : cmd.words[0];
                        const u32 row_stride = static_cast<u32>(cmd.a1);
                        const u64 eff_row_stride = row_stride ? static_cast<u64>(row_stride)
                                                              : (static_cast<u64>(w) * bpp);
                        const u64 eff_img_stride = cmd.a2 ? cmd.a2 : (eff_row_stride * h);
                        const bool mirror_z = (flags & kNvnCopyFlagMirrorZ) != 0;
                        const u32 base_layer = (tex.nvn_target != kNvnTarget3D) ? (view_layer + z) : view_layer;

                        for (u32 slice = 0; slice < d; ++slice) {
                            const u32 dst_slice = mirror_z ? (d - 1u - slice) : slice;
                            const u64 byte_off = static_cast<u64>(dst_slice) * eff_img_stride;
                            if (byte_off >= dst->max_size) continue;
                            PendingGpuReadback job{};
                            job.tex_id = tex.base_tex_id != 0 ? tex.base_tex_id : tex.tex_id;
                            job.x = x;
                            job.y = y;
                            job.width = w;
                            job.height = h;
                            job.mip = mip;
                            job.layer = base_layer + slice;
                            job.dst_cpu_va = dst->cpu_va + byte_off;
                            job.dst_max_bytes = dst->max_size - byte_off;
                            job.row_stride = row_stride;
                            job.flags = flags;
                            job.format = static_cast<u32>(tex.gpu_format);
                            job.bpp = bpp;
                            QueueReadback(job);
                            readback_window_end_ = submit_seq_ + kReadbackSubmitWindow;
                        }
                    }
                }
                break;
            }
            case RecordedOp::UpdateUniformBuffer: {
                if (const auto res = ResolveGpuAddress(cmd.a0)) {
                    WriteBufferFromGpu(mem, *res, cmd.bytes.data(), cmd.bytes.size());
                }
                break;
            }
            case RecordedOp::ClearBuffer:
                unmeasured_reports_.erase(cmd.a0);
                if (const auto res = ResolveGpuAddress(cmd.a0)) {
                    FillBufferFromGpu(mem, *res, cmd.a1, cmd.u0);
                }
                break;
            case RecordedOp::CallCommands: {
                for (u64 h : cmd.handles) {
                    auto it = recorded_lists_.find(h);
                    if (it != recorded_lists_.end() && it->second) {
                        // Another thread may drop the list while the replay lets it in.
                        const std::shared_ptr<NvnCommandList> called = it->second;
                        called->last_used_seq = ++recorded_list_lru_seq_;
                        called->last_exec_submit_seq = submit_seq_;
                        ExecuteCommandList(mem, queue, *called, depth + 1);
                    }
                }
                break;
            }
            case RecordedOp::FenceSync: {
                const u64 val = ++queue.fence_counter;
                const u32 sync_id = mem.Read<u32>(cmd.a0 + nvn_off::kSyncHostId);
                mem.Write<u32>(cmd.a0 + nvn_off::kSyncQueue, queue.queue_id);
                mem.Write<u32>(cmd.a0 + nvn_off::kSyncValLo, static_cast<u32>(val));
                mem.Write<u64>(cmd.a0 + nvn_off::kSyncValue, val);
                mem.Write<i32>(cmd.a0 + nvn_off::kSyncType, 1);  // Signaled
                ReadBackCpuTargets();
                sync_reports_[sync_id] = awaited_report_seq_;
                cmd_writer_.EmitSignalSync(sync_id, val);
                break;
            }
            default:
                break;
        }
    }
}

void NvnRuntime::QueueSubmitCommands(const GuestMemCallbacks& mem, VAddr queue, i32 num_commands, VAddr handles) {
    NvnQueueHost* q = GetQueue(mem, queue);
    if (!q || num_commands <= 0 || handles == 0) return;

    PendingSubmit submit{};
    submit.queue_id = q->queue_id;
    submit.lists.reserve(static_cast<size_t>(num_commands));
    for (i32 i = 0; i < num_commands; ++i) {
        const u64 h = mem.Read<u64>(handles + static_cast<u64>(i) * 8ULL);
        auto it = recorded_lists_.find(h);
        if (it != recorded_lists_.end() && it->second) submit.lists.push_back(it->second);
    }
    SwapDirtyLists(submit);
    pending_submits_.push_back(std::move(submit));
    pending_submit_count_.fetch_add(1, std::memory_order_acq_rel);
    if (!DefersSubmits()) ReplayNextSubmit(mem);
}

bool NvnRuntime::MustReplayNow() const {
    return pending_submits_.size() >= kMaxPendingSubmits || submit_seq_ < readback_window_end_;
}

void NvnRuntime::SwapDirtyLists(PendingSubmit& submit) {
    dirty_pool_ids_.swap(submit.dirty_pool_ids);
    dirty_tex_ids_.swap(submit.dirty_tex_ids);
}

void NvnRuntime::YieldReplay() {
    // Keep what other threads mark as dirty apart from what this replay still has to upload.
    SwapDirtyLists(*active_submit_);
    replay_lock_->YieldToWaiters();
    SwapDirtyLists(*active_submit_);
}

void NvnRuntime::ReplayNextSubmit(const GuestMemCallbacks& mem) {
    if (pending_submits_.empty() || replaying_) return;
    // A deque keeps this reference valid while other threads queue more submits.
    PendingSubmit& submit = pending_submits_.front();
    replaying_ = true;
    active_submit_ = &submit;
    SwapDirtyLists(submit);
    try {
        ReplaySubmit(mem, submit);
    } catch (...) {
        EndReplay();
        throw;
    }
    EndReplay();
}

void NvnRuntime::EndReplay() {
    // Anything left was marked during the replay and goes out with the next one.
    const PendingSubmit& submit = *active_submit_;
    dirty_pool_ids_.insert(dirty_pool_ids_.end(), submit.dirty_pool_ids.begin(), submit.dirty_pool_ids.end());
    dirty_tex_ids_.insert(dirty_tex_ids_.end(), submit.dirty_tex_ids.begin(), submit.dirty_tex_ids.end());
    active_submit_ = nullptr;
    replaying_ = false;
    pending_submits_.pop_front();
    pending_submit_count_.fetch_sub(1, std::memory_order_acq_rel);
    if (pending_submits_.empty()) DestroyRetiredResources();
}

void NvnRuntime::ReplaySubmit(const GuestMemCallbacks& mem, PendingSubmit& submit) {
    if (submit.present) {
        EmitPresentFor(mem, *submit.present);
        for (const PendingFence& fence : submit.fences) SignalFence(fence);
        replayed_presents_.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    ++submit_seq_;
    FlushDirtyPoolsAndTextures(mem);
    if (const auto queue = queues_.find(submit.queue_id); queue != queues_.end()) {
        for (const auto& list : submit.lists) {
            list->last_used_seq = ++recorded_list_lru_seq_;
            list->last_exec_submit_seq = submit_seq_;
            ExecuteCommandList(mem, queue->second, *list, 0);
        }
    }
    ReadBackCpuTargets();
    for (const PendingFence& fence : submit.fences) SignalFence(fence);
}

void NvnRuntime::SignalFence(const PendingFence& fence) {
    sync_reports_[fence.sync_id] = awaited_report_seq_;
    cmd_writer_.EmitSignalSync(fence.sync_id, fence.value);
}

void NvnRuntime::QueueFlush(const GuestMemCallbacks& mem, VAddr) {
    if (HasPendingSubmits()) return;
    FlushDirtyPoolsAndTextures(mem);
}

void NvnRuntime::QueueFinish(const GuestMemCallbacks& mem, VAddr) {
    FlushDirtyPoolsAndTextures(mem);
    WaitForReports(report_seq_);
}

void NvnRuntime::QueuePresentTexture(const GuestMemCallbacks& mem, VAddr queue, VAddr window, i32 tex_index) {
    NvnQueueHost* q = GetQueue(mem, queue);
    NvnWindowHost* w = GetWindow(mem, window);
    if (!q || !w) return;

    u32 tex_id = 0;
    if (tex_index >= 0 && tex_index < w->num_textures && tex_index < 8) {
        tex_id = w->texture_ids[static_cast<size_t>(tex_index)];
    } else if (w->num_textures > 0) {
        tex_id = w->texture_ids[0];
    }
    PendingPresent present{};
    present.tex_id = tex_id;
    present.crop_x = w->crop_x;
    present.crop_y = w->crop_y;
    present.crop_w = w->crop_w;
    present.crop_h = w->crop_h;
    present.interval = static_cast<u32>(std::max(0, w->present_interval));
    present.flags = (window_origin_mode_ == 0) ? kGpuPresentFlagFlipY : 0u;
    if (!DefersSubmits()) {
        EmitPresentFor(mem, present);
        return;
    }
    PendingSubmit submit{};
    submit.present = present;
    SwapDirtyLists(submit);
    pending_submits_.push_back(std::move(submit));
    pending_submit_count_.fetch_add(1, std::memory_order_acq_rel);
    queued_presents_.fetch_add(1, std::memory_order_acq_rel);
}

void NvnRuntime::EmitPresentFor(const GuestMemCallbacks& mem, const PendingPresent& present) {
    EnsureHostTextureCreatedById(present.tex_id);
    FlushDirtyPoolsAndTextures(mem);
    cmd_writer_.EmitPresent(present.tex_id, present.crop_x, present.crop_y, present.crop_w, present.crop_h,
                            present.interval, present.flags);
}

void NvnRuntime::QueueFenceSync(const GuestMemCallbacks& mem, VAddr queue, VAddr sync, i32, i32) {
    NvnQueueHost* q = GetQueue(mem, queue);
    if (!q || sync == 0) return;
    const u64 val = ++q->fence_counter;
    const u32 sync_id = mem.Read<u32>(sync + nvn_off::kSyncHostId);
    mem.Write<u32>(sync + nvn_off::kSyncQueue, q->queue_id);
    mem.Write<u32>(sync + nvn_off::kSyncValLo, static_cast<u32>(val));
    mem.Write<u64>(sync + nvn_off::kSyncValue, val);
    mem.Write<i32>(sync + nvn_off::kSyncType, 1);  // Signaled
    const PendingFence fence{sync_id, val};
    if (pending_submits_.empty()) {
        SignalFence(fence);
    } else {
        pending_submits_.back().fences.push_back(fence);
    }
}

i32 NvnRuntime::QueueWaitSync(const GuestMemCallbacks& mem, VAddr, VAddr sync) {
    if (sync == 0) return 0;
    return mem.Read<i32>(sync + nvn_off::kSyncType) != 0 ? 1 : 0;
}

// ============================================================================
// Window API
// ============================================================================

void NvnRuntime::WindowBuilderSetDevice(const GuestMemCallbacks& mem, VAddr b, VAddr dev) { mem.Write<u64>(b + nvn_off::kWinBuilderDevice, dev); }
void NvnRuntime::WindowBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr b) { mem.WriteZeroes(b + nvn_off::kWinBuilderNumTex, 0x20); }
void NvnRuntime::WindowBuilderSetNativeWindow(const GuestMemCallbacks& mem, VAddr b, VAddr nw) { mem.Write<u64>(b + nvn_off::kWinBuilderNativeWin, nw); }
void NvnRuntime::WindowBuilderSetTextures(const GuestMemCallbacks& mem, VAddr b, i32 num_tex, VAddr textures) {
    mem.Write<i32>(b + nvn_off::kWinBuilderNumTex, num_tex);
    mem.Write<u64>(b + nvn_off::kWinBuilderTextures, textures);
}
void NvnRuntime::WindowBuilderSetPresentInterval(const GuestMemCallbacks& mem, VAddr b, i32 interval) {
    mem.Write<i32>(b + nvn_off::kWinBuilderInterval, interval - 1);
}
void NvnRuntime::WindowBuilderSetNumActiveTextures(const GuestMemCallbacks& mem, VAddr b, i32 num_active) {
    mem.Write<i32>(b + nvn_off::kWinBuilderNumActive, num_active);
}

i32 NvnRuntime::WindowInitialize(const GuestMemCallbacks& mem, VAddr window, VAddr builder) {
    const u32 id = next_window_id_++;
    NvnWindowHost w{};
    w.window_id = id;
    w.device = mem.Read<u64>(builder + nvn_off::kWinBuilderDevice);
    w.native_window = mem.Read<u64>(builder + nvn_off::kWinBuilderNativeWin);
    w.num_textures = std::clamp(mem.Read<i32>(builder + nvn_off::kWinBuilderNumTex), 0, 8);
    w.present_interval = mem.Read<i32>(builder + nvn_off::kWinBuilderInterval) + 1;

    const VAddr tex_arr = mem.Read<u64>(builder + nvn_off::kWinBuilderTextures);
    for (i32 i = 0; i < w.num_textures; ++i) {
        const VAddr tobj = tex_arr != 0 ? mem.Read<u64>(tex_arr + static_cast<u64>(i) * 8ULL) : 0;
        w.texture_objs[static_cast<size_t>(i)] = tobj;
        w.texture_ids[static_cast<size_t>(i)] = EnsureTextureAlive(mem, tobj);
    }
    const i32 num_act = mem.Read<i32>(builder + nvn_off::kWinBuilderNumActive);
    w.num_active_textures = num_act != 0 ? std::min(num_act, w.num_textures) : w.num_textures;

    if (w.num_textures > 0 && w.texture_objs[0] != 0) {
        w.crop_w = mem.Read<i32>(w.texture_objs[0] + nvn_off::kTexWidth);
        w.crop_h = mem.Read<i32>(w.texture_objs[0] + nvn_off::kTexHeight);
    }

    windows_[id] = w;
    mem.Write<u32>(window + nvn_off::kWinIndex, id);
    mem.Write<u32>(window + nvn_off::kWinTag, nvn_off::kWinTagVal);
    mem.Write<u64>(window + nvn_off::kWinDevice, w.device);
    return 1;
}

void NvnRuntime::WindowFinalize(const GuestMemCallbacks& mem, VAddr window) {
    if (window != 0 && mem.Read<u32>(window + nvn_off::kWinTag) == nvn_off::kWinTagVal) {
        windows_.erase(mem.Read<u32>(window + nvn_off::kWinIndex));
        mem.Write<u32>(window + nvn_off::kWinTag, 0);
    }
}

i32 NvnRuntime::WindowAcquireTexture(const GuestMemCallbacks& mem, VAddr window, VAddr sync, VAddr out_tex_index) {
    NvnWindowHost* w = GetWindow(mem, window);
    i32 idx = 0;
    if (w && w->num_active_textures > 0) {
        idx = w->acquire_cursor % w->num_active_textures;
        w->acquire_cursor = (w->acquire_cursor + 1) % w->num_active_textures;
    }
    // System Buffer Sharing SharedNativeWindow ("_wnd" at +0x00 and "_bfr" at +0x180):
    // map pending shared pool slot at +0x158 through slot_map[16] at +0x118, then reset
    // +0x158 to -1 and zero the 0x24-byte fence at +0x15C so the next AcquireSharedFrameBuffer
    // assertion (*(i32*)(nw + 0x158) < 0) succeeds.
    if (w && w->native_window != 0 &&
        mem.Read<u32>(w->native_window + 0x00) == 0x5F776E64u &&
        mem.Read<u32>(w->native_window + 0x180) == 0x5F626672u) {
        const i32 pending = mem.Read<i32>(w->native_window + 0x158);
        if (pending >= 0 && pending < 16) {
            const i32 mapped = mem.Read<i32>(
                w->native_window + 0x118 + static_cast<u64>(pending) * 4ULL);
            if (mapped >= 0 && mapped < w->num_textures) {
                idx = mapped;
            }
            mem.Write<i32>(w->native_window + 0x158, -1);
            mem.WriteZeroes(w->native_window + 0x15C, 0x24);
        }
    }
    if (sync != 0) {
        mem.Write<i32>(sync + nvn_off::kSyncType, 1);  // Signaled immediately
    }
    if (out_tex_index != 0) {
        mem.Write<i32>(out_tex_index, idx);
    }
    return 0;  // NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS
}

void NvnRuntime::WindowSetCrop(const GuestMemCallbacks& mem, VAddr window, i32 x, i32 y, i32 w, i32 h) {
    if (auto* win = GetWindow(mem, window)) {
        win->crop_x = x; win->crop_y = y; win->crop_w = w; win->crop_h = h;
    }
}
void NvnRuntime::WindowGetCrop(const GuestMemCallbacks& mem, VAddr window, VAddr out_crop) {
    if (auto* win = GetWindow(mem, window); win && out_crop != 0) {
        mem.Write<i32>(out_crop + 0, win->crop_x);
        mem.Write<i32>(out_crop + 4, win->crop_y);
        mem.Write<i32>(out_crop + 8, win->crop_w);
        mem.Write<i32>(out_crop + 12, win->crop_h);
    }
}
void  NvnRuntime::WindowSetPresentInterval(const GuestMemCallbacks& mem, VAddr window, i32 iv) { if (auto* w = GetWindow(mem, window)) w->present_interval = iv; }
i32   NvnRuntime::WindowGetPresentInterval(const GuestMemCallbacks& mem, VAddr window) { auto* w = GetWindow(mem, window); return w ? w->present_interval : 1; }
i32   NvnRuntime::WindowGetNumTextures(const GuestMemCallbacks& mem, VAddr window) { auto* w = GetWindow(mem, window); return w ? w->num_textures : 0; }
i32   NvnRuntime::WindowGetNumActiveTextures(const GuestMemCallbacks& mem, VAddr window) { auto* w = GetWindow(mem, window); return w ? w->num_active_textures : 0; }
void  NvnRuntime::WindowSetNumActiveTextures(const GuestMemCallbacks& mem, VAddr window, i32 n) {
    if (auto* w = GetWindow(mem, window)) w->num_active_textures = std::clamp(n, 1, std::max(1, w->num_textures));
}
VAddr NvnRuntime::WindowGetNativeWindow(const GuestMemCallbacks& mem, VAddr window) { auto* w = GetWindow(mem, window); return w ? w->native_window : 0; }

// ============================================================================
// Sync & Event API
// ============================================================================

i32 NvnRuntime::SyncInitialize(const GuestMemCallbacks& mem, VAddr sync, VAddr device) {
    const u32 sync_id = next_sync_id_++;
    mem.Write<u64>(sync + nvn_off::kSyncDevice, device);
    mem.Write<i32>(sync + nvn_off::kSyncType, 0);
    mem.Write<u32>(sync + nvn_off::kSyncHostId, sync_id);
    mem.Write<u32>(sync + nvn_off::kSyncQueue, 0);
    mem.Write<u32>(sync + nvn_off::kSyncValLo, 0);
    mem.Write<u64>(sync + nvn_off::kSyncValue, 0);
    return 1;
}

i32 NvnRuntime::SyncInitializeFromNvRmSyncNVX(const GuestMemCallbacks& mem, VAddr sync, VAddr device, VAddr) {
    const u32 sync_id = next_sync_id_++;
    mem.WriteZeroes(sync, 0x40);
    mem.Write<u64>(sync + nvn_off::kSyncDevice, device);
    mem.Write<i32>(sync + nvn_off::kSyncType, 5);  // Signaled NvRmSync
    mem.Write<u32>(sync + nvn_off::kSyncHostId, sync_id);
    return 1;
}

VAddr NvnRuntime::SyncGetNvRmSyncNVX(const GuestMemCallbacks&, VAddr) {
    return 0;
}

i32 NvnRuntime::SyncGetSyncpointsCountNVX(const GuestMemCallbacks& mem, VAddr, VAddr out_count) {
    if (out_count != 0) mem.Write<i32>(out_count, 0);
    return 1;
}

i32 NvnRuntime::SyncGetSyncpointsNVX(const GuestMemCallbacks&, VAddr, VAddr, i32) {
    return 1;
}

i32 NvnRuntime::SyncSetSyncpointsNVX(const GuestMemCallbacks&, VAddr, VAddr, i32) {
    return 1;
}

void NvnRuntime::SyncFinalize(const GuestMemCallbacks& mem, VAddr sync) {
    sync_reports_.erase(mem.Read<u32>(sync + nvn_off::kSyncHostId));
}

i32 NvnRuntime::SyncWait(const GuestMemCallbacks& mem, VAddr sync, u64) {
    const i32 type = mem.Read<i32>(sync + nvn_off::kSyncType);
    if (type == 0) return 3;  // FAILED (never fenced)
    const auto reports = sync_reports_.find(mem.Read<u32>(sync + nvn_off::kSyncHostId));
    if (reports != sync_reports_.end()) WaitForReports(reports->second);
    return 0;                 // ALREADY_SIGNALED
}

void NvnRuntime::EventBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder) {
    mem.Write<u64>(builder + nvn_off::kEvBuilderPool, 0);
    mem.Write<u64>(builder + nvn_off::kEvBuilderOffset, 0);
}

void NvnRuntime::EventBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr pool, u64 offset) {
    mem.Write<u64>(builder + nvn_off::kEvBuilderPool, pool);
    mem.Write<u64>(builder + nvn_off::kEvBuilderOffset, offset);
}

i32 NvnRuntime::EventInitialize(const GuestMemCallbacks& mem, VAddr event, VAddr builder) {
    const VAddr pool = mem.Read<u64>(builder + nvn_off::kEvBuilderPool);
    const u64 offset = mem.Read<u64>(builder + nvn_off::kEvBuilderOffset);
    if (pool == 0) return 0;
    const VAddr cpu = mem.Read<u64>(pool + nvn_off::kPoolStorage);
    const u64 gpu = mem.Read<u64>(pool + nvn_off::kPoolGpuAddr);
    mem.Write<u64>(event + nvn_off::kEvPool, pool);
    mem.Write<u64>(event + nvn_off::kEvOffset, offset);
    mem.Write<u64>(event + nvn_off::kEvCpuAddr, cpu != 0 ? (cpu + offset) : 0);
    mem.Write<u64>(event + nvn_off::kEvGpuAddr, gpu + offset);
    return 1;
}

void NvnRuntime::EventFinalize(const GuestMemCallbacks&, VAddr) {}

i32 NvnRuntime::EventGetValue(const GuestMemCallbacks& mem, VAddr event) {
    const VAddr cpu = mem.Read<u64>(event + nvn_off::kEvCpuAddr);
    return cpu != 0 ? mem.Read<i32>(cpu) : 0;
}

void NvnRuntime::EventSignal(const GuestMemCallbacks& mem, VAddr event, i32 mode, i32 value) {
    const VAddr cpu = mem.Read<u64>(event + nvn_off::kEvCpuAddr);
    if (cpu == 0) return;
    if (mode == 1) {
        mem.Write<i32>(cpu, mem.Read<i32>(cpu) + value);
    } else {
        mem.Write<i32>(cpu, value);
    }
}

VAddr NvnRuntime::EventGetMemoryPool(const GuestMemCallbacks& mem, VAddr event) { return mem.Read<u64>(event + nvn_off::kEvPool); }
u64   NvnRuntime::EventGetMemoryOffset(const GuestMemCallbacks& mem, VAddr event) { return mem.Read<u64>(event + nvn_off::kEvOffset); }

}  // namespace wasmnx::gpu
