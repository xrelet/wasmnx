#include "gpu/shader/translation_cache.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

#ifndef WASMNX_SHADER_TRANSLATOR_VERSION
#define WASMNX_SHADER_TRANSLATOR_VERSION "dev"
#endif

namespace wasmnx::gpu {
namespace {

constexpr size_t kMaxCacheBytes = 96u << 20;

struct EntryHeader {
    ShaderKey key;
    u32 cbuf_mask;
    u32 ssbo_mask;
    u32 texture_count;
    u32 wgsl_size;
};
static_assert(sizeof(EntryHeader) == 32);

// Entries are padded to 4 bytes.
u64 EntrySize(const EntryHeader& h) {
    return sizeof(EntryHeader) + u64{h.texture_count} * sizeof(u32) + ((u64{h.wgsl_size} + 3) & ~u64{3});
}

}  // namespace

void ShaderKeyHasher::Add(u64 value) {
    a_ = (a_ ^ value) * 0x9FB21C651E98DF25ULL;
    a_ ^= a_ >> 32;
    b_ = std::rotl(b_ + value * 0xC2B2AE3D27D4EB4FULL, 31) * 0x9E3779B185EBCA87ULL;
}

void ShaderKeyHasher::Add(std::span<const u8> bytes) {
    Add(static_cast<u64>(bytes.size()));
    while (!bytes.empty()) {
        u64 word = 0;
        const size_t n = std::min(bytes.size(), sizeof(word));
        std::memcpy(&word, bytes.data(), n);
        Add(word);
        bytes = bytes.subspan(n);
    }
}

ShaderKey ShaderKeyHasher::Finish() const {
    const auto mix = [](u64 v) {
        v = (v ^ (v >> 33)) * 0xFF51AFD7ED558CCDULL;
        v = (v ^ (v >> 33)) * 0xC4CEB9FE1A85EC53ULL;
        return v ^ (v >> 33);
    };
    return {mix(a_), mix(b_)};
}

namespace {

// Where a relative branch, call or stack push leads, or 0 for any other instruction.
size_t BranchTarget(u64 inst, size_t offset) {
    constexpr u64 kConstantBufferTarget = 1ULL << 5;
    if ((inst & kConstantBufferTarget) != 0) return 0;
    switch (inst >> 52) {
    case 0xE23:  // PEXIT
    case 0xE24:  // BRA
    case 0xE26:  // CAL
    case 0xE29:  // SSY
    case 0xE2A:  // PBK
    case 0xE2B: {  // PCNT
        const i64 relative = static_cast<i64>(inst << 20) >> 40;
        const i64 target = static_cast<i64>(offset) + 8 + relative;
        return target > 0 ? static_cast<size_t>(target) : 0;
    }
    default:
        return 0;
    }
}

}  // namespace

size_t FindMaxwellProgramSize(std::span<const u8> bytes, GpuShaderStage stage) {
    constexpr size_t kGraphicsHeaderSize = 0x50;
    constexpr u64 kBranchToSelf = 0xE2400FFFFF87000FULL;
    constexpr u64 kBranchToSelfAlt = 0xE2400FFFFF07000FULL;
    const size_t start = stage == GpuShaderStage::Compute ? 0 : kGraphicsHeaderSize;
    size_t furthest = 0;
    for (size_t pos = start; pos + sizeof(u64) <= bytes.size(); pos += sizeof(u64)) {
        if ((pos - start) % 32 == 0) continue;  // Scheduling word
        u64 inst;
        std::memcpy(&inst, bytes.data() + pos, sizeof(inst));
        if (inst != kBranchToSelf && inst != kBranchToSelfAlt) {
            furthest = std::max(furthest, BranchTarget(inst, pos));
            continue;
        }
        // Subroutines can follow the main function, each ending the same way
        if (furthest <= pos) return pos + sizeof(u64);
    }
    return 0;
}

const char* ShaderTranslationCache::Version() { return WASMNX_SHADER_TRANSLATOR_VERSION; }

void ShaderTranslationCache::Load(std::span<const u8> entries) {
    std::lock_guard lock(mutex_);
    loaded_.assign(entries.begin(), entries.end());
    index_.clear();
    size_t pos = 0;
    while (loaded_.size() - pos >= sizeof(EntryHeader)) {
        EntryHeader h;
        std::memcpy(&h, loaded_.data() + pos, sizeof(h));
        const u64 size = EntrySize(h);
        if (size > loaded_.size() - pos) break;
        index_[h.key] = Slice{pos, static_cast<size_t>(size)};
        pos += static_cast<size_t>(size);
    }
}

std::optional<CompiledWgslShader> ShaderTranslationCache::Find(const ShaderKey& key, GpuShaderStage stage) const {
    std::lock_guard lock(mutex_);
    const auto it = index_.find(key);
    if (it == index_.end()) return std::nullopt;

    const u8* src = loaded_.data() + it->second.offset;
    EntryHeader h;
    std::memcpy(&h, src, sizeof(h));
    src += sizeof(h);

    CompiledWgslShader out{};
    out.success = true;
    out.stage = stage;
    out.used_cbuf_mask = h.cbuf_mask;
    out.used_ssbo_mask = h.ssbo_mask;
    out.textures.resize(h.texture_count);
    for (u32 i = 0; i < h.texture_count; ++i) {
        out.textures[i].binding_index = i;
        out.textures[i].is_bindless = true;
        std::memcpy(&out.textures[i].cbuf_offset, src, sizeof(u32));
        src += sizeof(u32);
    }
    out.wgsl.assign(reinterpret_cast<const char*>(src), h.wgsl_size);
    return out;
}

void ShaderTranslationCache::Add(const ShaderKey& key, const CompiledWgslShader& shader) {
    const EntryHeader h{key, shader.used_cbuf_mask, shader.used_ssbo_mask,
                        static_cast<u32>(shader.textures.size()), static_cast<u32>(shader.wgsl.size())};
    const auto size = static_cast<size_t>(EntrySize(h));

    std::lock_guard lock(mutex_);
    if (loaded_.size() + added_bytes_ + size > kMaxCacheBytes) return;
    added_bytes_ += size;
    const size_t base = pending_.size();
    pending_.resize(base + size);
    u8* dst = pending_.data() + base;
    std::memcpy(dst, &h, sizeof(h));
    dst += sizeof(h);
    for (const TextureBindingInfo& tex : shader.textures) {
        std::memcpy(dst, &tex.cbuf_offset, sizeof(u32));
        dst += sizeof(u32);
    }
    std::memcpy(dst, shader.wgsl.data(), shader.wgsl.size());
}

std::vector<u8> ShaderTranslationCache::TakePending() {
    std::lock_guard lock(mutex_);
    return std::exchange(pending_, {});
}

void ShaderDump::Add(u32 id, const ShaderCompileOptions& options, std::span<const u8> code,
                     std::span<const u8> constants, const std::string& error) {
    if (!enabled_) return;
    const u32 header[] = {
        id,
        static_cast<u32>(options.stage),
        (options.flip_y ? 1u : 0u) | (options.depth_minus_one_to_one ? 2u : 0u),
        options.compute.workgroup_x,
        options.compute.workgroup_y,
        options.compute.workgroup_z,
        options.compute.shared_memory_size,
        options.compute.local_memory_size,
        static_cast<u32>(code.size()),
        static_cast<u32>(constants.size()),
        static_cast<u32>(error.size()),
    };
    std::scoped_lock lock{mutex_};
    for (const u32 value : header) {
        for (u32 shift = 0; shift < 32; shift += 8) pending_.push_back(static_cast<u8>(value >> shift));
    }
    pending_.insert(pending_.end(), code.begin(), code.end());
    pending_.insert(pending_.end(), constants.begin(), constants.end());
    pending_.insert(pending_.end(), error.begin(), error.end());
}

std::vector<u8> ShaderDump::Take() {
    std::scoped_lock lock{mutex_};
    return std::exchange(pending_, {});
}

}  // namespace wasmnx::gpu
