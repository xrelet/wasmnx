#pragma once

#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"
#include "gpu/shader/wgsl_compiler.hpp"

namespace wasmnx::gpu {

struct ShaderKey {
    u64 lo = 0;
    u64 hi = 0;
    bool operator==(const ShaderKey&) const = default;
};

struct ShaderKeyHash {
    size_t operator()(const ShaderKey& key) const { return static_cast<size_t>(key.lo); }
};

class ShaderKeyHasher {
public:
    void Add(u64 value);
    void Add(std::span<const u8> bytes);
    ShaderKey Finish() const;

private:
    u64 a_ = 0x9E3779B97F4A7C15ULL;
    u64 b_ = 0xC2B2AE3D27D4EB4FULL;
};

// Length of the Maxwell program at the start of `bytes`, up to and including the branch to itself
// that ends every program, or 0 when it isn't there.
size_t FindMaxwellProgramSize(std::span<const u8> bytes, GpuShaderStage stage);

// Finished translations, kept between runs by the host. Loading and draining happen on the host's
// thread while guest threads look shaders up.
class ShaderTranslationCache {
public:
    // Changes whenever the translator does, so the host can drop translations of an older one.
    static const char* Version();

    void Load(std::span<const u8> entries);
    std::optional<CompiledWgslShader> Find(const ShaderKey& key, GpuShaderStage stage) const;
    void Add(const ShaderKey& key, const CompiledWgslShader& shader);
    // Entries added since the last call, in the format Load takes.
    std::vector<u8> TakePending();

private:
    struct Slice {
        size_t offset;
        size_t size;
    };

    mutable std::mutex mutex_;
    std::vector<u8> loaded_;
    std::unordered_map<ShaderKey, Slice, ShaderKeyHash> index_;
    std::vector<u8> pending_;
    size_t added_bytes_ = 0;
};

}  // namespace wasmnx::gpu
