#pragma once

#include <array>
#include <cstring>
#include <span>

#include "common/types.hpp"

namespace wasmnx::gpu {

// Matches gpu_cmd.hpp CreateShaderModule stage numbering (0=VS,1=FS,2=CS,3=GS,4=TCS,5=TES)
enum class GpuShaderStage : u32 {
    Vertex      = 0,
    Fragment    = 1,
    Compute     = 2,
    Geometry    = 3,
    TessControl = 4,
    TessEval    = 5,
};

enum class PixelImap : u8 {
    Unused       = 0,
    Constant     = 1,
    Perspective  = 2,
    ScreenLinear = 3,
};

inline constexpr size_t kMaxwellSphSize = 0x50;

// Parsed 0x50-byte NVIDIA Maxwell Shader Program Header (SPH)
struct ShaderHeader {
    u32 sph_type = 0;
    u32 version = 0;
    u32 shader_type = 0;  // 1=VS, 2=TCS, 3=TES, 4=GS, 5=FS
    bool mrt_enable = false;
    bool kills_pixels = false;
    bool does_global_store = false;
    u32 sass_version = 0;
    bool does_load_or_store = false;
    bool does_fp64 = false;

    u64 local_memory_size = 0;
    u32 crs_size = 0;
    u32 max_output_vertices = 0;
    u32 output_topology = 0;

    // VTG (Vertex / Tess / Geometry) input & output attribute bitmasks
    u8 vtg_imap_systemb = 0;
    std::array<u8, 16> vtg_imap_generic{};
    u16 vtg_imap_systemc = 0;

    u8 vtg_omap_systemb = 0;
    std::array<u8, 16> vtg_omap_generic{};
    u16 vtg_omap_systemc = 0;

    // PS (Fragment) input interpolation maps & render target output masks
    u8 ps_imap_systemb = 0;
    std::array<u8, 32> ps_imap_generic{};
    u32 ps_omap_target = 0;
    bool ps_omap_sample_mask = false;
    bool ps_omap_depth = false;

    bool valid = false;

    std::array<bool, 4> VtgInputGeneric(u32 index) const {
        if (index >= 32) return {false, false, false, false};
        const u8 data = static_cast<u8>(vtg_imap_generic[index >> 1] >> ((index & 1u) * 4u));
        return {(data & 1u) != 0, (data & 2u) != 0, (data & 4u) != 0, (data & 8u) != 0};
    }

    std::array<bool, 4> VtgOutputGeneric(u32 index) const {
        if (index >= 32) return {false, false, false, false};
        const u8 data = static_cast<u8>(vtg_omap_generic[index >> 1] >> ((index & 1u) * 4u));
        return {(data & 1u) != 0, (data & 2u) != 0, (data & 4u) != 0, (data & 8u) != 0};
    }

    bool VtgHasOutputPosition() const {
        return (vtg_omap_systemb & 0xF0u) != 0;
    }

    bool VtgReadsVertexId() const {
        return ((vtg_imap_systemc >> 15) & 1u) != 0;
    }

    bool VtgReadsInstanceId() const {
        return ((vtg_imap_systemc >> 14) & 1u) != 0;
    }

    std::array<PixelImap, 4> PsGenericInputMap(u32 index) const {
        if (index >= 32) {
            return {PixelImap::Unused, PixelImap::Unused, PixelImap::Unused, PixelImap::Unused};
        }
        const u8 raw = ps_imap_generic[index];
        return {
            static_cast<PixelImap>(raw & 3u),
            static_cast<PixelImap>((raw >> 2) & 3u),
            static_cast<PixelImap>((raw >> 4) & 3u),
            static_cast<PixelImap>((raw >> 6) & 3u),
        };
    }

    bool PsIsGenericActive(u32 index) const {
        return index < 32 && ps_imap_generic[index] != 0;
    }

    bool PsHasOutputTarget(u32 rt) const {
        return rt < 8 && ((ps_omap_target >> (rt * 4u)) & 0xFu) != 0;
    }

    std::array<bool, 4> PsOutputComponents(u32 rt) const {
        if (rt >= 8) return {false, false, false, false};
        const u32 bits = (ps_omap_target >> (rt * 4u)) & 0xFu;
        return {(bits & 1u) != 0, (bits & 2u) != 0, (bits & 4u) != 0, (bits & 8u) != 0};
    }

    static ShaderHeader Parse(std::span<const u8> bytes) {
        ShaderHeader h{};
        if (bytes.size() < kMaxwellSphSize) {
            return h;
        }

        auto read_u32 = [&](size_t off) -> u32 {
            u32 v = 0;
            std::memcpy(&v, bytes.data() + off, sizeof(u32));
            return v;
        };
        auto read_u16 = [&](size_t off) -> u16 {
            u16 v = 0;
            std::memcpy(&v, bytes.data() + off, sizeof(u16));
            return v;
        };

        const u32 c0 = read_u32(0x00);
        const u32 c1 = read_u32(0x04);
        const u32 c2 = read_u32(0x08);
        const u32 c3 = read_u32(0x0C);
        const u32 c4 = read_u32(0x10);

        h.sph_type = c0 & 0x1Fu;
        h.version = (c0 >> 5) & 0x1Fu;
        h.shader_type = (c0 >> 10) & 0xFu;
        h.mrt_enable = ((c0 >> 14) & 1u) != 0;
        h.kills_pixels = ((c0 >> 15) & 1u) != 0;
        h.does_global_store = ((c0 >> 16) & 1u) != 0;
        h.sass_version = (c0 >> 17) & 0xFu;
        h.does_load_or_store = ((c0 >> 26) & 1u) != 0;
        h.does_fp64 = ((c0 >> 27) & 1u) != 0;

        const u64 lmem_lo = c1 & 0x00FFFFFFu;
        const u64 lmem_hi = c2 & 0x00FFFFFFu;
        h.local_memory_size = lmem_lo | (lmem_hi << 24);
        h.crs_size = c3 & 0x00FFFFFFu;
        h.output_topology = (c3 >> 24) & 0xFu;
        h.max_output_vertices = c4 & 0xFFFu;

        // Union starts at offset 0x14 (20 bytes)
        // VTG layout:
        //   +0x00..0x02: ImapSystemValuesA (3)
        //   +0x03:       ImapSystemValuesB (1) -> offset 0x17
        //   +0x04..0x13: ImapGenericVector (16) -> offset 0x18..0x27
        //   +0x14..0x15: ImapColor (2) -> offset 0x28..0x29
        //   +0x16..0x17: ImapSystemValuesC (2) -> offset 0x2A..0x2B
        //   +0x18..0x1D: ImapFixedFncTexture(5) + Reserved(1) -> offset 0x2C..0x31
        //   +0x1E..0x20: OmapSystemValuesA (3) -> offset 0x32..0x34
        //   +0x21:       OmapSystemValuesB (1) -> offset 0x35
        //   +0x22..0x31: OmapGenericVector (16) -> offset 0x36..0x45
        //   +0x32..0x33: OmapColor (2) -> offset 0x46..0x47
        //   +0x34..0x35: OmapSystemValuesC (2) -> offset 0x48..0x49
        h.vtg_imap_systemb = bytes[0x17];
        std::memcpy(h.vtg_imap_generic.data(), bytes.data() + 0x18, 16);
        h.vtg_imap_systemc = read_u16(0x2A);

        h.vtg_omap_systemb = bytes[0x35];
        std::memcpy(h.vtg_omap_generic.data(), bytes.data() + 0x36, 16);
        h.vtg_omap_systemc = read_u16(0x48);

        // PS layout:
        //   +0x00..0x02: ImapSystemValuesA (3) -> 0x14..0x16
        //   +0x03:       ImapSystemValuesB (1) -> 0x17
        //   +0x04..0x23: ImapGenericVector[32] -> 0x18..0x37
        //   +0x24..0x33: Color(2)+SysC(2)+FixedFnc(10)+Res(2) -> 0x38..0x47
        //   +0x34..0x37: Omap.target (u32) -> 0x48..0x4B
        //   +0x38..0x3B: Omap.flags (u32)  -> 0x4C..0x4F
        h.ps_imap_systemb = bytes[0x17];
        std::memcpy(h.ps_imap_generic.data(), bytes.data() + 0x18, 32);
        h.ps_omap_target = read_u32(0x48);
        const u32 ps_flags = read_u32(0x4C);
        h.ps_omap_sample_mask = (ps_flags & 1u) != 0;
        h.ps_omap_depth = ((ps_flags >> 1) & 1u) != 0;

        h.valid = true;
        return h;
    }
};

struct ComputeShaderInfo {
    u32 workgroup_x = 1;
    u32 workgroup_y = 1;
    u32 workgroup_z = 1;
    u32 shared_memory_size = 0;
    u32 local_memory_size = 0;
};

}  // namespace wasmnx::gpu
