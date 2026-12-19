// 05_nvn_triangle.c - Progressive AArch64 Guest NSO Test #5
// Exercises:
//   - nvnBootstrapLoader("nvnDeviceGetProcAddress") exported in .dynsym for WasmNX interposition
//   - Full NVN initialization: Device, Queue, MemoryPools, Textures, Window, Sync, Buffer, Program, CommandBuffer
//   - Embedded valid Maxwell VS + FS shader binaries (0x50-byte Maxwell SPH + real Maxwell
//     ALD/MOV32I/AST/IPA/EXIT SASS words) + NVN GLSLC control sections (magic 0x98761234)
//   - ClearColor, VertexAttrib/Stream/Buffer bind, Shader Program bind, DrawArrays(Triangles, 0, 3)
//   - nvnQueueSubmitCommands & nvnQueuePresentTexture

#include "switch_min.h"
#include "nvn_min.h"

// =============================================================================
// Weak default-visibility stub for nvnBootstrapLoader in .dynsym.
// WasmNX's AOT recompiler / interposer hooks this symbol to redirect NVN calls
// directly to the host NVN HLE & WebGPU command stream.
// =============================================================================
__attribute__((weak, visibility("default"), noinline))
void* nvnBootstrapLoader(const char* name) {
    (void)name;
    return NULL;
}

// =============================================================================
// Embedded Maxwell Vertex & Fragment Shader Binaries (Tegra X1 SPH + SASS ABI)
//
// Each shader binary = 0x50-byte Maxwell SPH + 2 x 32-byte SASS bundles = 0x90 bytes.
// Maxwell 32-byte bundle: [64-bit scheduler word, insn0, insn1, insn2].
// =============================================================================
#define MAXWELL_SCHED_WORD 0x001F8407E10007E1ULL  /* stall=1, no barriers */
#define MAXWELL_EXIT_INSN  0xE30000000007000FULL  /* PT EXIT (FlowTest::T = 15) */

// Vertex Shader:
//   SPH (Type=1 VTG, Version=3, ShaderType=1 VertexB, SassVersion=1):
//     imap generic[0] = XYZW (pos), generic[1] = XYZW (color) -> byte 0x18 = 0xFF
//     omap systemb    = Position XYZW (0xF0 @ byte 0x35), generic[0] = XYZW (0x0F @ byte 0x36)
//   SASS:
//     0: ALD.128 R0, a[0x80]         ; load Generic0 (pos xyzw) into R0..R3
//     1: MOV32I  R3, 0x3F800000      ; force pos.w = 1.0f
//     2: ALD.128 R4, a[0x90]         ; load Generic1 (color rgba) into R4..R7
//     3: AST.128 a[0x70], R0         ; store Position (gl_Position) from R0..R3
//     4: AST.128 a[0x80], R4         ; store output Generic0 (vColor) from R4..R7
//     5: EXIT
static const struct {
    uint32_t sph[20];     // 0x50 bytes
    uint64_t code[8];     // 0x40 bytes (2 Maxwell bundles)
} kMaxwellVsBinary __attribute__((aligned(256))) = {
    .sph = {
        /* 0x00 common0 */ (1u) | (3u << 5) | (1u << 10) | (1u << 17),
        /* 0x04 common1 */ 0u,
        /* 0x08 common2 */ 0u,
        /* 0x0C common3 */ 0u,
        /* 0x10 common4 */ 0u,
        /* 0x14 imap_sys */ 0u,
        /* 0x18 imap_gen[0..1] */ 0x000000FFu,
        /* 0x1C..0x30 */ 0u, 0u, 0u, 0u, 0u, 0u,
        /* 0x34 omap_sysb(0x35)=0xF0 | omap_gen0(0x36)=0x0F */ 0x000FF000u,
        /* 0x38..0x4C */ 0u, 0u, 0u, 0u, 0u, 0u,
    },
    .code = {
        /* Bundle 0 */
        MAXWELL_SCHED_WORD,
        0xEFD9FF800807FF00ULL,  /* ALD.128 R0, a[0x80] */
        0x0103F8000007F003ULL,  /* MOV32I  R3, 0x3F800000 (1.0f) */
        0xEFD9FF800907FF04ULL,  /* ALD.128 R4, a[0x90] */
        /* Bundle 1 */
        MAXWELL_SCHED_WORD,
        0xEFF1FF800707FF00ULL,  /* AST.128 a[0x70], R0 */
        0xEFF1FF800807FF04ULL,  /* AST.128 a[0x80], R4 */
        MAXWELL_EXIT_INSN,      /* EXIT */
    },
};

// Fragment Shader:
//   SPH (Type=2 Pixel, Version=3, ShaderType=5 Pixel, MRT=1, SassVersion=1):
//     ps.imap_generic_vector[0] = ScreenLinear (0xFF @ byte 0x18)
//     ps.omap.target = RT0 RGBA (0xF @ byte 0x48)
//   SASS:
//     0: IPA.PASS R0, a[0x80] (attr 32 = Generic0X)
//     1: IPA.PASS R1, a[0x84] (attr 33 = Generic0Y)
//     2: IPA.PASS R2, a[0x88] (attr 34 = Generic0Z)
//     3: MOV32I   R3, 0x3F800000 (alpha = 1.0f)
//     4: EXIT     (writes R0..R3 to RT0.rgba)
static const struct {
    uint32_t sph[20];     // 0x50 bytes
    uint64_t code[8];     // 0x40 bytes (2 Maxwell bundles)
} kMaxwellFsBinary __attribute__((aligned(256))) = {
    .sph = {
        /* 0x00 common0 */ (2u) | (3u << 5) | (5u << 10) | (1u << 14) | (1u << 17),
        /* 0x04..0x14 */ 0u, 0u, 0u, 0u, 0u,
        /* 0x18 ps.imap_generic_vector[0] = 0xFF (ScreenLinear xyzw) */ 0x000000FFu,
        /* 0x1C..0x44 */ 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        /* 0x48 ps.omap.target = RT0 RGBA (0xF) */ 0x0000000Fu,
        /* 0x4C ps.omap.other = 0 */ 0u,
    },
    .code = {
        /* Bundle 0 */
        MAXWELL_SCHED_WORD,
        0xE00000080FF7FF00ULL,  /* IPA.PASS R0, attr=32 (Generic0X) */
        0xE00000084FF7FF01ULL,  /* IPA.PASS R1, attr=33 (Generic0Y) */
        0xE00000088FF7FF02ULL,  /* IPA.PASS R2, attr=34 (Generic0Z) */
        /* Bundle 1 */
        MAXWELL_SCHED_WORD,
        0x0103F8000007F003ULL,  /* MOV32I   R3, 0x3F800000 (1.0f) */
        MAXWELL_EXIT_INSN,      /* EXIT */
        MAXWELL_EXIT_INSN,      /* EXIT (padding slot) */
    },
};

_Static_assert(sizeof(kMaxwellVsBinary) == 0x90, "Maxwell VS binary must be 0x90 bytes");
_Static_assert(sizeof(kMaxwellFsBinary) == 0x90, "Maxwell FS binary must be 0x90 bytes");

// =============================================================================
// Static NVN Objects & GLSLC Control Sections (in .bss -> 0 bytes in NSO file)
// =============================================================================
typedef struct {
    float x, y, z, w;
    float r, g, b, a;
} TriangleVertex;

static const TriangleVertex kTriangleVerts[3] = {
    {  0.0f,  0.6f, 0.0f, 1.0f,  1.0f, 0.2f, 0.2f, 1.0f },  // Top    (Red)
    { -0.6f, -0.6f, 0.0f, 1.0f,  0.2f, 1.0f, 0.2f, 1.0f },  // Left   (Green)
    {  0.6f, -0.6f, 0.0f, 1.0f,  0.2f, 0.4f, 1.0f, 1.0f },  // Right  (Blue)
};

static NvnProcs         g_nvn;
static NVNdevice        g_device;
static NVNqueue         g_queue;
static NVNmemoryPool    g_shader_pool;
static NVNmemoryPool    g_data_pool;
static NVNmemoryPool    g_rt_pool;
static NVNbuffer        g_vbo;
static NVNtexture       g_rt_textures[2];
static NVNwindow        g_window;
static NVNprogram       g_program;
static NVNcommandBuffer g_cmdbuf;
static NVNsync          g_window_sync;
static NVNsync          g_frame_sync;

// NVN GLSLC control sections (0x900 bytes each)
static uint8_t g_vs_control[0x900] __attribute__((aligned(16)));
static uint8_t g_fs_control[0x900] __attribute__((aligned(16)));

static void write_u32_le(uint8_t* dst, size_t off, uint32_t val) {
    dst[off + 0] = (uint8_t)(val & 0xFFu);
    dst[off + 1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[off + 2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[off + 3] = (uint8_t)((val >> 24) & 0xFFu);
}

static void init_glslc_control(uint8_t ctrl[0x900], uint32_t stage, uint32_t color_outputs) {
    for (size_t i = 0; i < 0x900; ++i) {
        ctrl[i] = 0;
    }
    write_u32_le(ctrl, 0,    0x98761234u);  // ControlMagic
    write_u32_le(ctrl, 4,    1u);           // ControlMajorVersion = 1
    write_u32_le(ctrl, 8,    16u);          // ControlMinorVersion = 16
    write_u32_le(ctrl, 1788, 0u);           // ConstantSize
    write_u32_le(ctrl, 1792, 0u);           // ConstantOffset
    write_u32_le(ctrl, 1800, 0u);           // ProgramOffset (code at data + 0)
    write_u32_le(ctrl, 1804, 8u);           // RegisterCount
    write_u32_le(ctrl, 1808, 0u);           // LocalMemoryPerWarp
    write_u32_le(ctrl, 1812, stage);        // Stage (0=VS, 1=FS)
    write_u32_le(ctrl, 1844, color_outputs);// ColorOutputCount
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (a > 1u) ? ((v + a - 1u) & ~(a - 1u)) : v;
}

static void copy_bytes(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

uint64_t main(uint64_t arg0, uint64_t arg1) {
    (void)arg0;
    (void)arg1;

    // 1. Bootstrap NVN proc address loader through .dynsym nvnBootstrapLoader
    g_nvn.DeviceGetProcAddress =
        (PFNNVNDEVICEGETPROCADDRESSPROC)nvnBootstrapLoader("nvnDeviceGetProcAddress");
    if (!g_nvn.DeviceGetProcAddress) {
        debug_puts("05_nvn_triangle: nvnBootstrapLoader unhooked (returned NULL)\n");
        return 0x4E564E00ULL;
    }

    if (!nvn_load_device_procs(NULL, &g_nvn)) {
        debug_puts("05_nvn_triangle: FAIL missing NVN proc\n");
        return 1ULL;
    }

    // 2. Allocate 12 MiB heap (page-aligned) for NVN memory pools & queue memory
    void* heap_base = NULL;
    Result rc = svcSetHeapSize(&heap_base, 0xC00000ULL);
    if (R_FAILED(rc) || !heap_base) {
        debug_puts("05_nvn_triangle: FAIL svcSetHeapSize\n");
        return 2ULL;
    }

    uint8_t* p_shader_mem = (uint8_t*)heap_base + 0x000000ULL;  // 64 KiB
    uint8_t* p_data_mem   = (uint8_t*)heap_base + 0x010000ULL;  // 256 KiB
    uint8_t* p_ctrl_mem   = (uint8_t*)heap_base + 0x050000ULL;  // 64 KiB
    uint8_t* p_queue_mem  = (uint8_t*)heap_base + 0x060000ULL;  // 1 MiB
    uint8_t* p_rt_mem     = (uint8_t*)heap_base + 0x200000ULL;  // 8 MiB

    // 3. Initialize NVN Device
    NVNdeviceBuilder dev_b;
    g_nvn.DeviceBuilderSetDefaults(&dev_b);
    if (!g_nvn.DeviceInitialize(&g_device, &dev_b)) {
        debug_puts("05_nvn_triangle: FAIL DeviceInitialize\n");
        return 3ULL;
    }
    nvn_load_device_procs(&g_device, &g_nvn);

    // 4. Initialize NVN Queue
    NVNqueueBuilder q_b;
    g_nvn.QueueBuilderSetDefaults(&q_b);
    g_nvn.QueueBuilderSetDevice(&q_b, &g_device);
    size_t q_mem_sz = g_nvn.QueueBuilderGetQueueMemorySize(&q_b);
    if (q_mem_sz == 0 || q_mem_sz > 0x100000ULL) {
        q_mem_sz = 0x100000ULL;
    }
    g_nvn.QueueBuilderSetQueueMemory(&q_b, p_queue_mem, q_mem_sz);
    if (!g_nvn.QueueInitialize(&g_queue, &q_b)) {
        debug_puts("05_nvn_triangle: FAIL QueueInitialize\n");
        return 4ULL;
    }

    // 5. Initialize Memory Pools (Shader Code, Vertex/Command Data, Render Targets)
    NVNmemoryPoolBuilder mp_b;
    g_nvn.MemoryPoolBuilderSetDefaults(&mp_b);
    g_nvn.MemoryPoolBuilderSetDevice(&mp_b, &g_device);
    g_nvn.MemoryPoolBuilderSetStorage(&mp_b, p_shader_mem, 0x10000ULL);
    g_nvn.MemoryPoolBuilderSetFlags(
        &mp_b, NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED | NVN_MEMORY_POOL_FLAGS_SHADER_CODE);
    if (!g_nvn.MemoryPoolInitialize(&g_shader_pool, &mp_b)) {
        debug_puts("05_nvn_triangle: FAIL shader MemoryPoolInitialize\n");
        return 5ULL;
    }

    g_nvn.MemoryPoolBuilderSetDefaults(&mp_b);
    g_nvn.MemoryPoolBuilderSetDevice(&mp_b, &g_device);
    g_nvn.MemoryPoolBuilderSetStorage(&mp_b, p_data_mem, 0x40000ULL);
    g_nvn.MemoryPoolBuilderSetFlags(
        &mp_b, NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED);
    if (!g_nvn.MemoryPoolInitialize(&g_data_pool, &mp_b)) {
        debug_puts("05_nvn_triangle: FAIL data MemoryPoolInitialize\n");
        return 6ULL;
    }

    g_nvn.MemoryPoolBuilderSetDefaults(&mp_b);
    g_nvn.MemoryPoolBuilderSetDevice(&mp_b, &g_device);
    g_nvn.MemoryPoolBuilderSetStorage(&mp_b, p_rt_mem, 0x800000ULL);
    g_nvn.MemoryPoolBuilderSetFlags(
        &mp_b, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED | NVN_MEMORY_POOL_FLAGS_COMPRESSIBLE);
    if (!g_nvn.MemoryPoolInitialize(&g_rt_pool, &mp_b)) {
        debug_puts("05_nvn_triangle: FAIL rt MemoryPoolInitialize\n");
        return 7ULL;
    }

    // 6. Create 2x 1280x720 RGBA8 Display Textures & NVN Window
    const int kWidth = 1280;
    const int kHeight = 720;

    NVNtextureBuilder tex_b;
    g_nvn.TextureBuilderSetDefaults(&tex_b);
    g_nvn.TextureBuilderSetDevice(&tex_b, &g_device);
    g_nvn.TextureBuilderSetFlags(&tex_b, NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_COMPRESSIBLE);
    g_nvn.TextureBuilderSetTarget(&tex_b, NVN_TEXTURE_TARGET_2D);
    g_nvn.TextureBuilderSetSize2D(&tex_b, kWidth, kHeight);
    g_nvn.TextureBuilderSetLevels(&tex_b, 1);
    g_nvn.TextureBuilderSetFormat(&tex_b, NVN_FORMAT_RGBA8);

    size_t tex_sz = g_nvn.TextureBuilderGetStorageSize(&tex_b);
    size_t tex_align = g_nvn.TextureBuilderGetStorageAlignment(&tex_b);
    if (tex_sz == 0) tex_sz = (size_t)kWidth * (size_t)kHeight * 4u;
    if (tex_align < 0x1000u) tex_align = 0x10000u;

    uint64_t rt_offset = 0;
    for (int i = 0; i < 2; ++i) {
        g_nvn.TextureBuilderSetStorage(&tex_b, &g_rt_pool, (ptrdiff_t)rt_offset);
        if (!g_nvn.TextureInitialize(&g_rt_textures[i], &tex_b)) {
            debug_puts("05_nvn_triangle: FAIL TextureInitialize\n");
            return 8ULL;
        }
        rt_offset = align_up_u64(rt_offset + tex_sz, tex_align);
    }

    NVNtexture* win_textures[2] = { &g_rt_textures[0], &g_rt_textures[1] };
    NVNwindowBuilder win_b;
    g_nvn.WindowBuilderSetDefaults(&win_b);
    g_nvn.WindowBuilderSetDevice(&win_b, &g_device);
    g_nvn.WindowBuilderSetNativeWindow(&win_b, (NVNnativeWindow)(uintptr_t)1);
    g_nvn.WindowBuilderSetTextures(&win_b, 2, win_textures);
    g_nvn.WindowBuilderSetPresentInterval(&win_b, 1);
    if (!g_nvn.WindowInitialize(&g_window, &win_b)) {
        debug_puts("05_nvn_triangle: FAIL WindowInitialize\n");
        return 9ULL;
    }

    g_nvn.SyncInitialize(&g_window_sync, &g_device);
    g_nvn.SyncInitialize(&g_frame_sync, &g_device);

    // 7. Upload Triangle Vertex Buffer into data pool (offset 0x0000, size 96 bytes)
    NVNbufferBuilder buf_b;
    g_nvn.BufferBuilderSetDefaults(&buf_b);
    g_nvn.BufferBuilderSetDevice(&buf_b, &g_device);
    g_nvn.BufferBuilderSetStorage(&buf_b, &g_data_pool, 0, sizeof(kTriangleVerts));
    if (!g_nvn.BufferInitialize(&g_vbo, &buf_b)) {
        debug_puts("05_nvn_triangle: FAIL BufferInitialize\n");
        return 10ULL;
    }
    void* vb_cpu = g_nvn.BufferMap(&g_vbo);
    if (vb_cpu) {
        copy_bytes(vb_cpu, kTriangleVerts, sizeof(kTriangleVerts));
        g_nvn.BufferFlushMappedRange(&g_vbo, 0, sizeof(kTriangleVerts));
    }
    NVNbufferAddress vb_gpu = g_nvn.BufferGetAddress(&g_vbo);

    // 8. Upload Maxwell VS (offset 0x0000) & FS (offset 0x0400) into Shader Pool + Build NVN Program
    void* sh_cpu = g_nvn.MemoryPoolMap(&g_shader_pool);
    if (sh_cpu) {
        copy_bytes((uint8_t*)sh_cpu + 0x0000, &kMaxwellVsBinary, sizeof(kMaxwellVsBinary));
        copy_bytes((uint8_t*)sh_cpu + 0x0400, &kMaxwellFsBinary, sizeof(kMaxwellFsBinary));
        g_nvn.MemoryPoolFlushMappedRange(&g_shader_pool, 0, 0x1000);
    }
    NVNbufferAddress sh_gpu = g_nvn.MemoryPoolGetBufferAddress(&g_shader_pool);

    init_glslc_control(g_vs_control, NVN_SHADER_STAGE_VERTEX, 0u);
    init_glslc_control(g_fs_control, NVN_SHADER_STAGE_FRAGMENT, 1u);

    NVNshaderData stage_data[2];
    stage_data[0].data = sh_gpu + 0x0000ULL;
    stage_data[0].control = g_vs_control;
    stage_data[1].data = sh_gpu + 0x0400ULL;
    stage_data[1].control = g_fs_control;

    if (!g_nvn.ProgramInitialize(&g_program, &g_device) ||
        !g_nvn.ProgramSetShaders(&g_program, 2, stage_data)) {
        debug_puts("05_nvn_triangle: FAIL ProgramSetShaders\n");
        return 11ULL;
    }

    // 9. Initialize CommandBuffer (command memory at data pool + 0x10000, control memory at p_ctrl_mem)
    if (!g_nvn.CommandBufferInitialize(&g_cmdbuf, &g_device)) {
        debug_puts("05_nvn_triangle: FAIL CommandBufferInitialize\n");
        return 12ULL;
    }
    g_nvn.CommandBufferAddCommandMemory(&g_cmdbuf, &g_data_pool, 0x10000, 0x20000);
    g_nvn.CommandBufferAddControlMemory(&g_cmdbuf, p_ctrl_mem, 0x10000);

    // 10. Acquire swapchain texture, record Clear + Bind + DrawArrays(Triangles, 0, 3), Submit & Present
    int tex_idx = 0;
    g_nvn.WindowAcquireTexture(&g_window, &g_window_sync, &tex_idx);
    if (tex_idx < 0 || tex_idx > 1) {
        tex_idx = 0;
    }

    NVNblendState blend_st;
    NVNcolorState color_st;
    NVNchannelMaskState mask_st;
    NVNdepthStencilState ds_st;
    NVNpolygonState poly_st;
    NVNvertexAttribState attribs[2];
    NVNvertexStreamState stream;

    g_nvn.BlendStateSetDefaults(&blend_st);
    g_nvn.ColorStateSetDefaults(&color_st);
    g_nvn.ChannelMaskStateSetDefaults(&mask_st);
    g_nvn.DepthStencilStateSetDefaults(&ds_st);
    g_nvn.PolygonStateSetDefaults(&poly_st);

    g_nvn.VertexAttribStateSetDefaults(&attribs[0]);
    g_nvn.VertexAttribStateSetFormat(&attribs[0], NVN_FORMAT_RGBA32F, 0);
    g_nvn.VertexAttribStateSetStreamIndex(&attribs[0], 0);

    g_nvn.VertexAttribStateSetDefaults(&attribs[1]);
    g_nvn.VertexAttribStateSetFormat(&attribs[1], NVN_FORMAT_RGBA32F, 16);
    g_nvn.VertexAttribStateSetStreamIndex(&attribs[1], 0);

    g_nvn.VertexStreamStateSetDefaults(&stream);
    g_nvn.VertexStreamStateSetStride(&stream, sizeof(TriangleVertex));
    g_nvn.VertexStreamStateSetDivisor(&stream, 0);

    const NVNtexture* rt_ptr = &g_rt_textures[tex_idx];
    const float clear_color[4] = { 0.08f, 0.10f, 0.16f, 1.0f };

    g_nvn.CommandBufferBeginRecording(&g_cmdbuf);
    g_nvn.CommandBufferSetRenderTargets(&g_cmdbuf, 1, &rt_ptr, NULL, NULL, NULL);
    g_nvn.CommandBufferSetViewport(&g_cmdbuf, 0, 0, kWidth, kHeight);
    g_nvn.CommandBufferSetScissor(&g_cmdbuf, 0, 0, kWidth, kHeight);
    g_nvn.CommandBufferClearColor(&g_cmdbuf, 0, clear_color, NVN_CLEAR_COLOR_MASK_RGBA);
    g_nvn.CommandBufferBindBlendState(&g_cmdbuf, &blend_st);
    g_nvn.CommandBufferBindColorState(&g_cmdbuf, &color_st);
    g_nvn.CommandBufferBindChannelMaskState(&g_cmdbuf, &mask_st);
    g_nvn.CommandBufferBindDepthStencilState(&g_cmdbuf, &ds_st);
    g_nvn.CommandBufferBindPolygonState(&g_cmdbuf, &poly_st);
    g_nvn.CommandBufferBindProgram(&g_cmdbuf, &g_program,
                                   NVN_SHADER_STAGE_VERTEX_BIT | NVN_SHADER_STAGE_FRAGMENT_BIT);
    g_nvn.CommandBufferBindVertexAttribState(&g_cmdbuf, 2, attribs);
    g_nvn.CommandBufferBindVertexStreamState(&g_cmdbuf, 1, &stream);
    g_nvn.CommandBufferBindVertexBuffer(&g_cmdbuf, 0, vb_gpu, sizeof(kTriangleVerts));
    g_nvn.CommandBufferDrawArrays(&g_cmdbuf, NVN_DRAW_PRIMITIVE_TRIANGLES, 0, 3);
    NVNcommandHandle cmd_handle = g_nvn.CommandBufferEndRecording(&g_cmdbuf);

    g_nvn.QueueWaitSync(&g_queue, &g_window_sync);
    g_nvn.QueueSubmitCommands(&g_queue, 1, &cmd_handle);
    g_nvn.QueueFenceSync(&g_queue, &g_frame_sync,
                         NVN_SYNC_CONDITION_ALL_GPU_COMMANDS_COMPLETE,
                         NVN_SYNC_FLAG_FLUSH_FOR_CPU_BIT);
    g_nvn.QueuePresentTexture(&g_queue, &g_window, tex_idx);
    g_nvn.QueueFinish(&g_queue);
    g_nvn.SyncWait(&g_frame_sync, NVN_WAIT_TIMEOUT_MAXIMUM);

    // 11. Clean shutdown
    g_nvn.CommandBufferFinalize(&g_cmdbuf);
    g_nvn.ProgramFinalize(&g_program);
    g_nvn.BufferFinalize(&g_vbo);
    g_nvn.SyncFinalize(&g_frame_sync);
    g_nvn.SyncFinalize(&g_window_sync);
    g_nvn.WindowFinalize(&g_window);
    g_nvn.TextureFinalize(&g_rt_textures[1]);
    g_nvn.TextureFinalize(&g_rt_textures[0]);
    g_nvn.MemoryPoolFinalize(&g_rt_pool);
    g_nvn.MemoryPoolFinalize(&g_data_pool);
    g_nvn.MemoryPoolFinalize(&g_shader_pool);
    g_nvn.QueueFinalize(&g_queue);
    g_nvn.DeviceFinalize(&g_device);

    debug_puts("05_nvn_triangle: PASS\n");
    return 0;
}
