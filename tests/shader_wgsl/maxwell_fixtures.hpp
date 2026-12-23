#pragma once

#include <initializer_list>

#include "common/types.hpp"

namespace wasmnx::gpu::fixtures {

// Hand-assembled Maxwell SASS. Each bundle contains a scheduling word and
// three instructions. Branch displacements include the intervening schedules.
inline constexpr u64 kExit = 0xe30000000007000f;
inline constexpr u32 kVertexHeader = 0x00020461;
inline constexpr u32 kFragmentHeader = 0x00021462;

inline std::vector<u8> Binary(std::initializer_list<u64> instructions, u32 header = 0) {
    std::vector<u8> bytes(header ? 0x50 : 0);
    if (header) {
        for (u32 i = 0; i < 4; ++i) {
            bytes[i] = static_cast<u8>(header >> (8 * i));
        }
    }
    const auto append = [&](u64 word) {
        for (u32 i = 0; i < 8; ++i) {
            bytes.push_back(static_cast<u8>(word >> (8 * i)));
        }
    };
    auto it = instructions.begin();
    while (it != instructions.end()) {
        append(0x001ffc00ffe007ff);
        for (u32 slot = 0; slot < 3; ++slot) {
            append(it != instructions.end() ? *it++ : 0x50b0000000070f00); // NOP
        }
    }
    return bytes;
}

inline std::vector<u8> Vertex(u32 slot = 3) {
    const u64 cbuf = static_cast<u64>(slot) << 34;
    auto bytes = Binary({
        0xefd9ff800807ff00, // ALD.128 R0, a[0x80], RZ
        0xefd8ff800907ff04, // ALD.64  R4, a[0x90], RZ
        0x4c68000000470000 | cbuf, // FMUL R0, R0, c[slot][0x10]
        0x4c58000000570101 | cbuf, // FADD R1, R1, c[slot][0x14]
        0xeff1ff800707ff00, // AST.128 a[0x70], R0, RZ
        0xeff0ff800807ff04, // AST.64  a[0x80], R4, RZ
        kExit,
    }, kVertexHeader);
    bytes[0x18] = 0x3f; // Inputs 0.xyzw and 1.xy
    bytes[0x35] = 0xf0; // Position
    bytes[0x36] = 0x03; // Output 0.xy
    return bytes;
}

inline std::vector<u8> Fragment() {
    auto bytes = Binary({
        0xe0000007cff7ff07, // IPA R7, a[0x7c]
        0x5080000000470707, // MUFU.RCP R7, R7
        0xe04000080077ff04, // IPA.MUL R4, a[0x80], R7
        0xe04000084077ff05, // IPA.MUL R5, a[0x84], R7
        0xc0380087aff70400, // TEX R0, R4, RZ, 0x8, 2D, RGBA
        0xc0b800a7aff70408, // TEX.LZ R8, R4, RZ, 0xa, 2D, RGBA
        0x5c68000000870000, // FMUL R0, R0, R8
        0x5c68000000970101, // FMUL R1, R1, R9
        0x5c68000000a70202, // FMUL R2, R2, R10
        0x5c68000000b70303, // FMUL R3, R3, R11
        kExit,
    }, kFragmentHeader);
    bytes[0x17] = 0x80; // Position.w
    bytes[0x18] = 0x0a; // Perspective interpolation for 0.xy
    bytes[0x48] = 0x0f; // RT0.rgba
    return bytes;
}

inline std::vector<u8> DiscardFragment() {
    auto bytes = Binary({
        0xe08000080ff7ff00, // IPA.CONSTANT R0, a[0x80]
        0x36b103bf00070007, // FSETP.LT.AND P0, PT, R0, 0.5, PT
        0xe33000000000000f, // @P0 KIL
        kExit,
    }, kFragmentHeader);
    bytes[0x18] = 0x01;
    bytes[0x48] = 0x01;
    return bytes;
}

inline std::vector<u8> ConditionalFragment() {
    auto bytes = Binary({
        0xe08000080ff7ff00, // IPA.CONSTANT R0, a[0x80]
        0x36b103bf00070007, // FSETP.LT.AND P0, PT, R0, 0.5, PT
        0x0103f8000007f001, // MOV32I R1, 1.0
        0x010000000000f001, // @P0 MOV32I R1, 0.0
        0x010000000007f002, // MOV32I R2, 0.0
        0x0103f8000007f003, // MOV32I R3, 1.0
        0x010ffffffff7f004, // MOV32I R4, 0xffffffff
        0xe00000078ff7ff05, // IPA R5, a[0x78]
        kExit,
    }, kFragmentHeader);
    bytes[0x17] = 0x40; // Position.z
    bytes[0x18] = 0x01; // Flat interpolation for 0.x
    bytes[0x48] = 0x0f;
    bytes[0x4c] = 0x03; // Sample mask and depth
    return bytes;
}

// Query and fetch the center texel through one shared texture descriptor.
inline std::vector<u8> FetchFragment() {
    auto bytes = Binary({
        0xdf4800818047ff04, // TXQ.DIMENSION R4, RZ, 0x8, XY
        0x3828000000170404, // SHR.U32 R4, R4, 1
        0x3828000000170505, // SHR.U32 R5, R5, 1
        0xdc380087aff70400, // TLD.LZ R0, R4, RZ, 0x8, 2D, RGBA
        kExit,
    }, kFragmentHeader);
    bytes[0x48] = 0x0f;
    return bytes;
}

// Constants WGSL refuses to evaluate at compile time
inline std::vector<u8> InfinityFragment() {
    auto bytes = Binary({
        0xe00000080ff7ff04, // IPA R4, a[0x80]
        0x010ff8000007f005, // MOV32I R5, 0xff800000
        0x5c60038000570400, // FMNMX R0, R4, R5
        kExit,
    }, kFragmentHeader);
    bytes[0x18] = 0x0f;
    bytes[0x48] = 0x0f;
    return bytes;
}

// Two textures that share a sampler, with each handle ORed together from NVN's separate tables:
// texture 1 with sampler 0, then texture 0 with sampler 0.
inline std::vector<u8> SeparateSamplerFragment() {
    auto bytes = Binary({
        0xe00000080ff7ff04, // IPA R4, a[0x80]
        0xe00000084ff7ff05, // IPA R5, a[0x84]
        0x4c98078805c70006, // MOV R6, c[2][0x170]
        0x4c47020815a70606, // LOP.OR R6, R6, c[2][0x568]
        0xdeb80007a0670400, // TEX.B R0, R4, R6, 2D, RGBA
        0x4c98078805a70006, // MOV R6, c[2][0x168]
        0x4c47020815a70606, // LOP.OR R6, R6, c[2][0x568]
        0xdeb80007a0670408, // TEX.B R8, R4, R6, 2D, RGBA
        0x5c68000000870000, // FMUL R0, R0, R8
        kExit,
    }, kFragmentHeader);
    bytes[0x18] = 0x0f; // Screen-linear interpolation for 0.xy
    bytes[0x48] = 0x0f;
    return bytes;
}

inline std::vector<u8> GatherFragment() {
    auto bytes = Binary({
        0x0103e8000007f004, // MOV32I R4, 0.25
        0x0103f0000007f005, // MOV32I R5, 0.5
        0x010000102037f008, // Four signed 2D offsets packed across R8 and R9
        0x010040506077f009,
        0xcab80087a0870400, // TLD4.PTP.B R0, R4, R8, 0x8, 2D, RGBA
        kExit,
    }, kFragmentHeader);
    bytes[0x48] = 0x0f;
    return bytes;
}

inline std::vector<u8> DepthCompareFragment() {
    auto bytes = Binary({
        0xe00000080ff7ff04, // IPA R4, a[0x80]
        0xe00000084ff7ff05, // IPA R5, a[0x84]
        0xe00000078ff7ff07, // IPA R7, a[0x78]
        0xc03c0087a0770400, // TEX.DC R0, R4, R7, 0x8, 2D, RGBA
        kExit,
    }, kFragmentHeader);
    bytes[0x17] = 0x40; // Position.z is the depth reference
    bytes[0x18] = 0x0f; // Screen-linear interpolation for 0.xy
    bytes[0x48] = 0x0f;
    return bytes;
}

// Write the linear invocation number to the same index in NVN storage slot 0.
// The shader assumes 32 threads per workgroup along x.
inline std::vector<u8> Compute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0xf0c8000002570001, // S2R R1, SR_CTAID.X
        0x3848000000570101, // SHL R1, R1, 5
        0x5c10000000070102, // IADD R2, R1, R0
        0x3848000000270203, // SHL R3, R2, 2
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070402, // STG.E [R4], R2
        kExit,
    });
}

// A backwards branch carries both the counter and the sum across iterations.
inline std::vector<u8> LoopCompute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0x010000000007f001, // MOV32I R1, 0
        0x010000000007f002, // MOV32I R2, 0
        0x5c10000000270102, // 0x28: IADD R2, R1, R2
        0x3810000000170101, // IADD R1, R1, 1
        0x5b62038000070107, // ISETP.LT.U32.AND P0, PT, R1, R0, PT
        0xe2400ffffd80000f, // 0x48: @P0 BRA 0x28
        0x3848000000270003, // SHL R3, R0, 2
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070402, // STG.E [R4], R2
        kExit,
    });
}

// Read a dynamically indexed uniform, spill it to per-thread memory, and
// sign-extend the upper halfword. The destination can be inside an aligned SSBO.
inline std::vector<u8> LocalCompute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0x3848000000270003, // SHL R3, R0, 2
        0xef94001001070301, // LDC R1, c[1][R3+0x10]
        0xef5400000047ff01, // STL [RZ+4], R1
        0xef4300000067ff02, // LDL.S16 R2, [RZ+6]
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070402, // STG.E [R4], R2
        kExit,
    });
}

// Adjacent lanes exchange indices through shared memory.
inline std::vector<u8> SharedCompute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0x3848000000270003, // SHL R3, R0, 2
        0xef5c000000070300, // STS [R3], R0
        0xf0a81b8000070000, // BAR.SYNC 0
        0x3847040000470301, // LOP.XOR R1, R3, 4
        0xef4c000000070102, // LDS R2, [R1]
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070402, // STG.E [R4], R2
        kExit,
    });
}

inline std::vector<u8> AtomicCompute() {
    return Binary({
        0xef9500003107ff04, // LDC.64 R4, c[0][0x310]
        0x010000000017f002, // MOV32I R2, 1
        0xed01000000270406, // ATOM.E.ADD R6, [R4], R2
        kExit,
    });
}

// A single invocation sign-extends byte 1 into the high halfword of slot 7.
// The IR descriptor index is still zero because no other SSBO is referenced.
inline std::vector<u8> SparseCompute() {
    return Binary({
        0xef9500003807ff04, // LDC.64 R4, c[0][0x380]
        0xeed1200000170402, // LDG.E.S8 R2, [R4+1]
        0xeeda200000270402, // STG.E.U16 [R4+2], R2
        kExit,
    });
}

// Allocate a unique number to each lane from a workgroup counter.
inline std::vector<u8> SharedAtomicCompute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0x3848000000270003, // SHL R3, R0, 2
        0xef5c000000070300, // STS [R3], R0
        0xf0a81b8000070000, // BAR.SYNC 0
        0x010000000017f002, // MOV32I R2, 1
        0xec0000000027ff06, // ATOMS.ADD R6, [RZ], R2
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070406, // STG.E [R4], R6
        kExit,
    });
}

// Exchange adjacent lane IDs, then add a ballot with the first four bits set.
// The last warp can be shorter than 32 invocations.
inline std::vector<u8> WarpCompute() {
    return Binary({
        0xf0c8000002170000, // S2R R0, SR_TID.X
        0xf0c8000000070007, // S2R R7, SR_LANEID
        0x010000000047f001, // MOV32I R1, 4
        0x5b62038000170707, // ISETP.LT.U32.AND P0, PT, R7, R1, PT
        0x50d8e00000070006, // VOTE.ALL R6, PT, P0
        0xef11007cf0170702, // SHFL.BFLY P1, R2, R7, 1, 31
        0x5c10000000610202, // @P1 IADD R2, R2, R6
        0x3848000000270003, // SHL R3, R0, 2
        0x4c1080000c470304, // IADD.CC R4, R3, c[0][0x310]
        0x4c1008000c57ff05, // IADD.X R5, RZ, c[0][0x314]
        0xeedc200000070402, // STG.E [R4], R2
        kExit,
    });
}

} // namespace wasmnx::gpu::fixtures
