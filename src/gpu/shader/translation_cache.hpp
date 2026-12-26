#pragma once

#include <atomic>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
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

    // Adds to what was loaded before.
    void Load(std::span<const u8> entries);
    // Removes a loaded translation. Callers remember the shader they create from it.
    std::optional<CompiledWgslShader> Take(const ShaderKey& key, GpuShaderStage stage);
    void Add(const ShaderKey& key, const CompiledWgslShader& shader);
    // The oldest part of what was added, in the format Load takes. Empty once there is no more.
    std::vector<u8> TakePending();

private:
    std::mutex mutex_;
    // Separate allocations, so that memory of taken translations can be used again
    std::unordered_map<ShaderKey, std::vector<u8>, ShaderKeyHash> loaded_;
    std::deque<std::vector<u8>> pending_;
    size_t total_bytes_ = 0;
};

// Original programs, collected for debugging while enabled. The host drains it like the cache.
class ShaderDump {
public:
    void Enable() { enabled_ = true; }
    // Record: 11 little-endian u32 (id, stage, flags, workgroup x/y/z, shared size, local size,
    // code size, constants size, error size), then the code, constants and error text.
    // Flags: 1 = flipped y, 2 = depth from -1 to 1.
    void Add(u32 id, const ShaderCompileOptions& options, std::span<const u8> code,
             std::span<const u8> constants, const std::string& error);
    std::vector<u8> Take();

private:
    std::atomic<bool> enabled_ = false;
    std::mutex mutex_;
    std::vector<u8> pending_;
};

}  // namespace wasmnx::gpu
