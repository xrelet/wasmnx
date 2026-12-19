#ifndef WASMNX_NVN_MIN_H
#define WASMNX_NVN_MIN_H

#include <stddef.h>
#include <stdint.h>

// =============================================================================
// Minimal Nintendo Switch NVN C API Declarations
// Struct sizes, enums, and signatures follow the Nintendo Switch NVN ABI.
// =============================================================================

typedef uint8_t  NVNboolean;
typedef uint64_t NVNbufferAddress;
typedef uint64_t NVNcommandHandle;
typedef uint64_t NVNtextureHandle;
typedef void*    NVNnativeWindow;

#define NVN_TRUE  ((NVNboolean)1)
#define NVN_FALSE ((NVNboolean)0)
#define NVN_WAIT_TIMEOUT_MAXIMUM (0xFFFFFFFFFFFFFFFFULL)

// Opaque NVN objects (canonical Switch NVN alignment & storage sizes)
typedef struct { uint64_t reserved[0x600]; } NVNdevice;           // 0x3000 bytes
typedef struct { uint64_t reserved[8];     } NVNdeviceBuilder;    // 0x40 bytes
typedef struct { uint64_t reserved[0x20];  } NVNmemoryPool;       // 0x100 bytes
typedef struct { uint64_t reserved[8];     } NVNmemoryPoolBuilder;// 0x40 bytes
typedef struct { uint64_t reserved[8];     } NVNbuffer;           // 0x40 bytes
typedef struct { uint64_t reserved[8];     } NVNbufferBuilder;    // 0x40 bytes
typedef struct { uint64_t reserved[0x18];  } NVNtexture;          // 0xC0 bytes
typedef struct { uint64_t reserved[0x10];  } NVNtextureBuilder;   // 0x80 bytes
typedef struct { uint64_t reserved[4];     } NVNtextureView;      // 0x20 bytes
typedef struct { uint64_t reserved[0x18];  } NVNprogram;          // 0xC0 bytes
typedef struct { uint64_t reserved[0x14];  } NVNcommandBuffer;    // 0xA0 bytes
typedef struct { uint64_t reserved[0x400]; } NVNqueue;            // 0x2000 bytes
typedef struct { uint64_t reserved[8];     } NVNqueueBuilder;     // 0x40 bytes
typedef struct { uint64_t reserved[0x30];  } NVNwindow;           // 0x180 bytes
typedef struct { uint64_t reserved[8];     } NVNwindowBuilder;    // 0x40 bytes
typedef struct { uint64_t reserved[8];     } NVNsync;             // 0x40 bytes

typedef struct { uint32_t reserved[1];     } NVNvertexAttribState;  // 4 bytes
typedef struct { uint32_t reserved[2];     } NVNvertexStreamState;  // 8 bytes
typedef struct { uint32_t reserved[2];     } NVNblendState;         // 8 bytes
typedef struct { uint32_t reserved[1];     } NVNcolorState;         // 4 bytes
typedef struct { uint32_t reserved[1];     } NVNchannelMaskState;   // 4 bytes
typedef struct { uint32_t reserved[2];     } NVNdepthStencilState;  // 8 bytes
typedef struct { uint32_t reserved[1];     } NVNpolygonState;       // 4 bytes
typedef struct { uint32_t reserved[6];     } NVNmultisampleState;   // 24 bytes

typedef struct {
    NVNbufferAddress data;
    const void*      control;
} NVNshaderData;

_Static_assert(sizeof(NVNshaderData) == 16, "NVNshaderData must be 16 bytes");
_Static_assert(sizeof(NVNvertexAttribState) == 4, "NVNvertexAttribState must be 4 bytes");
_Static_assert(sizeof(NVNvertexStreamState) == 8, "NVNvertexStreamState must be 8 bytes");

// =============================================================================
// NVN Enums
// =============================================================================
typedef enum {
    NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS  = 0x001,
    NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED   = 0x002,
    NVN_MEMORY_POOL_FLAGS_CPU_CACHED     = 0x004,
    NVN_MEMORY_POOL_FLAGS_GPU_NO_ACCESS  = 0x008,
    NVN_MEMORY_POOL_FLAGS_GPU_UNCACHED   = 0x010,
    NVN_MEMORY_POOL_FLAGS_GPU_CACHED     = 0x020,
    NVN_MEMORY_POOL_FLAGS_SHADER_CODE    = 0x040,
    NVN_MEMORY_POOL_FLAGS_COMPRESSIBLE   = 0x080,
    NVN_MEMORY_POOL_FLAGS_PHYSICAL       = 0x100,
    NVN_MEMORY_POOL_FLAGS_VIRTUAL        = 0x200,
} NVNmemoryPoolFlags;

typedef enum {
    NVN_TEXTURE_FLAGS_DISPLAY              = 0x001,
    NVN_TEXTURE_FLAGS_VIDEO_DECODE         = 0x002,
    NVN_TEXTURE_FLAGS_IMAGE                = 0x004,
    NVN_TEXTURE_FLAGS_COMPRESSIBLE         = 0x008,
    NVN_TEXTURE_FLAGS_LINEAR               = 0x010,
    NVN_TEXTURE_FLAGS_SPARSE               = 0x020,
    NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET = 0x040,
} NVNtextureFlags;

typedef enum {
    NVN_TEXTURE_TARGET_1D = 0,
    NVN_TEXTURE_TARGET_2D = 1,
    NVN_TEXTURE_TARGET_3D = 2,
} NVNtextureTarget;

typedef enum {
    NVN_FORMAT_NONE       = 0,
    NVN_FORMAT_RG32F      = 22,
    NVN_FORMAT_RGB32F     = 34,
    NVN_FORMAT_RGBA8      = 37,
    NVN_FORMAT_RGBA32F    = 46,
    NVN_FORMAT_RGBA8_SRGB = 56,
    NVN_FORMAT_BGRA8      = 154,
} NVNformat;

typedef enum {
    NVN_SHADER_STAGE_VERTEX          = 0,
    NVN_SHADER_STAGE_FRAGMENT        = 1,
    NVN_SHADER_STAGE_GEOMETRY        = 2,
    NVN_SHADER_STAGE_TESS_CONTROL    = 3,
    NVN_SHADER_STAGE_TESS_EVALUATION = 4,
    NVN_SHADER_STAGE_COMPUTE         = 5,
} NVNshaderStage;

typedef enum {
    NVN_SHADER_STAGE_VERTEX_BIT       = 1 << 0,
    NVN_SHADER_STAGE_FRAGMENT_BIT     = 1 << 1,
    NVN_SHADER_STAGE_ALL_GRAPHICS_BITS = 0x1F,
} NVNshaderStageBits;

typedef enum {
    NVN_DRAW_PRIMITIVE_POINTS         = 0,
    NVN_DRAW_PRIMITIVE_LINES          = 1,
    NVN_DRAW_PRIMITIVE_LINE_LOOP      = 2,
    NVN_DRAW_PRIMITIVE_LINE_STRIP     = 3,
    NVN_DRAW_PRIMITIVE_TRIANGLES      = 4,
    NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP = 5,
    NVN_DRAW_PRIMITIVE_TRIANGLE_FAN   = 6,
    NVN_DRAW_PRIMITIVE_QUADS          = 7,
} NVNdrawPrimitive;

typedef enum {
    NVN_CLEAR_COLOR_MASK_R    = 0x1,
    NVN_CLEAR_COLOR_MASK_G    = 0x2,
    NVN_CLEAR_COLOR_MASK_B    = 0x4,
    NVN_CLEAR_COLOR_MASK_A    = 0x8,
    NVN_CLEAR_COLOR_MASK_RGBA = 0xF,
} NVNclearColorMask;

typedef enum {
    NVN_SYNC_CONDITION_ALL_GPU_COMMANDS_COMPLETE = 0,
    NVN_SYNC_CONDITION_GRAPHICS_WORLD_SPACE_COMPLETE = 1,
} NVNsyncCondition;

typedef enum {
    NVN_SYNC_FLAG_FLUSH_FOR_CPU_BIT = 1,
} NVNsyncFlagBits;

typedef enum {
    NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT = 0,
    NVN_WINDOW_ORIGIN_MODE_UPPER_LEFT = 1,
} NVNwindowOriginMode;

typedef enum {
    NVN_DEPTH_MODE_NEAR_IS_MINUS_W = 0,
    NVN_DEPTH_MODE_NEAR_IS_ZERO    = 1,
} NVNdepthMode;

// =============================================================================
// Bootstrap Entrypoint (exported/imported in .dynsym for WasmNX AOT interposition)
// =============================================================================
extern void* nvnBootstrapLoader(const char* name);

// =============================================================================
// NVN Function Pointer Typedefs
// =============================================================================
typedef void (*PFNNVNGENERICFUNCPTRPROC)(void);
typedef PFNNVNGENERICFUNCPTRPROC (*PFNNVNDEVICEGETPROCADDRESSPROC)(const NVNdevice* device, const char* name);

// Device
typedef void (*PFNNVNDEVICEBUILDERSETDEFAULTSPROC)(NVNdeviceBuilder* builder);
typedef void (*PFNNVNDEVICEBUILDERSETFLAGSPROC)(NVNdeviceBuilder* builder, int flags);
typedef NVNboolean (*PFNNVNDEVICEINITIALIZEPROC)(NVNdevice* device, const NVNdeviceBuilder* builder);
typedef void (*PFNNVNDEVICEFINALIZEPROC)(NVNdevice* device);
typedef void (*PFNNVNDEVICEGETINTEGERPROC)(const NVNdevice* device, int pname, int* v);
typedef void (*PFNNVNDEVICESETWINDOWORIGINMODEPROC)(NVNdevice* device, NVNwindowOriginMode mode);
typedef void (*PFNNVNDEVICESETDEPTHMODEPROC)(NVNdevice* device, NVNdepthMode mode);

// MemoryPool
typedef void (*PFNNVNMEMORYPOOLBUILDERSETDEVICEPROC)(NVNmemoryPoolBuilder* builder, NVNdevice* device);
typedef void (*PFNNVNMEMORYPOOLBUILDERSETDEFAULTSPROC)(NVNmemoryPoolBuilder* builder);
typedef void (*PFNNVNMEMORYPOOLBUILDERSETSTORAGEPROC)(NVNmemoryPoolBuilder* builder, void* memory, size_t size);
typedef void (*PFNNVNMEMORYPOOLBUILDERSETFLAGSPROC)(NVNmemoryPoolBuilder* builder, int flags);
typedef NVNboolean (*PFNNVNMEMORYPOOLINITIALIZEPROC)(NVNmemoryPool* pool, const NVNmemoryPoolBuilder* builder);
typedef void (*PFNNVNMEMORYPOOLFINALIZEPROC)(NVNmemoryPool* pool);
typedef void* (*PFNNVNMEMORYPOOLMAPPROC)(const NVNmemoryPool* pool);
typedef NVNbufferAddress (*PFNNVNMEMORYPOOLGETBUFFERADDRESSPROC)(const NVNmemoryPool* pool);
typedef size_t (*PFNNVNMEMORYPOOLGETSIZEPROC)(const NVNmemoryPool* pool);
typedef void (*PFNNVNMEMORYPOOLFLUSHMAPPEDRANGEPROC)(const NVNmemoryPool* pool, ptrdiff_t offset, size_t size);

// Buffer
typedef void (*PFNNVNBUFFERBUILDERSETDEVICEPROC)(NVNbufferBuilder* builder, NVNdevice* device);
typedef void (*PFNNVNBUFFERBUILDERSETDEFAULTSPROC)(NVNbufferBuilder* builder);
typedef void (*PFNNVNBUFFERBUILDERSETSTORAGEPROC)(NVNbufferBuilder* builder, NVNmemoryPool* pool, ptrdiff_t offset, size_t size);
typedef NVNboolean (*PFNNVNBUFFERINITIALIZEPROC)(NVNbuffer* buffer, const NVNbufferBuilder* builder);
typedef void (*PFNNVNBUFFERFINALIZEPROC)(NVNbuffer* buffer);
typedef void* (*PFNNVNBUFFERMAPPROC)(const NVNbuffer* buffer);
typedef NVNbufferAddress (*PFNNVNBUFFERGETADDRESSPROC)(const NVNbuffer* buffer);
typedef size_t (*PFNNVNBUFFERGETSIZEPROC)(const NVNbuffer* buffer);
typedef void (*PFNNVNBUFFERFLUSHMAPPEDRANGEPROC)(const NVNbuffer* buffer, ptrdiff_t offset, size_t size);

// Texture
typedef void (*PFNNVNTEXTUREBUILDERSETDEVICEPROC)(NVNtextureBuilder* builder, NVNdevice* device);
typedef void (*PFNNVNTEXTUREBUILDERSETDEFAULTSPROC)(NVNtextureBuilder* builder);
typedef void (*PFNNVNTEXTUREBUILDERSETFLAGSPROC)(NVNtextureBuilder* builder, int flags);
typedef void (*PFNNVNTEXTUREBUILDERSETTARGETPROC)(NVNtextureBuilder* builder, NVNtextureTarget target);
typedef void (*PFNNVNTEXTUREBUILDERSETSIZE2DPROC)(NVNtextureBuilder* builder, int width, int height);
typedef void (*PFNNVNTEXTUREBUILDERSETLEVELSPROC)(NVNtextureBuilder* builder, int numLevels);
typedef void (*PFNNVNTEXTUREBUILDERSETFORMATPROC)(NVNtextureBuilder* builder, NVNformat format);
typedef void (*PFNNVNTEXTUREBUILDERSETSTORAGEPROC)(NVNtextureBuilder* builder, NVNmemoryPool* pool, ptrdiff_t offset);
typedef size_t (*PFNNVNTEXTUREBUILDERGETSTORAGESIZEPROC)(const NVNtextureBuilder* builder);
typedef size_t (*PFNNVNTEXTUREBUILDERGETSTORAGEALIGNMENTPROC)(const NVNtextureBuilder* builder);
typedef NVNboolean (*PFNNVNTEXTUREINITIALIZEPROC)(NVNtexture* texture, const NVNtextureBuilder* builder);
typedef void (*PFNNVNTEXTUREFINALIZEPROC)(NVNtexture* texture);
typedef int (*PFNNVNTEXTUREGETWIDTHPROC)(const NVNtexture* texture);
typedef int (*PFNNVNTEXTUREGETHEIGHTPROC)(const NVNtexture* texture);

// Program
typedef NVNboolean (*PFNNVNPROGRAMINITIALIZEPROC)(NVNprogram* program, NVNdevice* device);
typedef void (*PFNNVNPROGRAMFINALIZEPROC)(NVNprogram* program);
typedef NVNboolean (*PFNNVNPROGRAMSETSHADERSPROC)(NVNprogram* program, int count, const NVNshaderData* stageData);

// State objects
typedef void (*PFNNVNVERTEXATTRIBSTATESETDEFAULTSPROC)(NVNvertexAttribState* attrib);
typedef void (*PFNNVNVERTEXATTRIBSTATESETFORMATPROC)(NVNvertexAttribState* attrib, NVNformat format, ptrdiff_t relativeOffset);
typedef void (*PFNNVNVERTEXATTRIBSTATESETSTREAMINDEXPROC)(NVNvertexAttribState* attrib, int streamIndex);
typedef void (*PFNNVNVERTEXSTREAMSTATESETDEFAULTSPROC)(NVNvertexStreamState* stream);
typedef void (*PFNNVNVERTEXSTREAMSTATESETSTRIDEPROC)(NVNvertexStreamState* stream, ptrdiff_t stride);
typedef void (*PFNNVNVERTEXSTREAMSTATESETDIVISORPROC)(NVNvertexStreamState* stream, int divisor);
typedef void (*PFNNVNBLENDSTATESETDEFAULTSPROC)(NVNblendState* blend);
typedef void (*PFNNVNCOLORSTATESETDEFAULTSPROC)(NVNcolorState* color);
typedef void (*PFNNVNCHANNELMASKSTATESETDEFAULTSPROC)(NVNchannelMaskState* mask);
typedef void (*PFNNVNDEPTHSTENCILSTATESETDEFAULTSPROC)(NVNdepthStencilState* ds);
typedef void (*PFNNVNPOLYGONSTATESETDEFAULTSPROC)(NVNpolygonState* poly);

// CommandBuffer
typedef NVNboolean (*PFNNVNCOMMANDBUFFERINITIALIZEPROC)(NVNcommandBuffer* cmdBuf, NVNdevice* device);
typedef void (*PFNNVNCOMMANDBUFFERFINALIZEPROC)(NVNcommandBuffer* cmdBuf);
typedef void (*PFNNVNCOMMANDBUFFERADDCOMMANDMEMORYPROC)(NVNcommandBuffer* cmdBuf, const NVNmemoryPool* pool, ptrdiff_t offset, size_t size);
typedef void (*PFNNVNCOMMANDBUFFERADDCONTROLMEMORYPROC)(NVNcommandBuffer* cmdBuf, void* memory, size_t size);
typedef void (*PFNNVNCOMMANDBUFFERBEGINRECORDINGPROC)(NVNcommandBuffer* cmdBuf);
typedef NVNcommandHandle (*PFNNVNCOMMANDBUFFERENDRECORDINGPROC)(NVNcommandBuffer* cmdBuf);
typedef void (*PFNNVNCOMMANDBUFFERSETRENDERTARGETSPROC)(NVNcommandBuffer* cmdBuf, int numColors, const NVNtexture* const* colors, const NVNtextureView* const* colorViews, const NVNtexture* depthStencil, const NVNtextureView* depthStencilView);
typedef void (*PFNNVNCOMMANDBUFFERSETVIEWPORTPROC)(NVNcommandBuffer* cmdBuf, int x, int y, int w, int h);
typedef void (*PFNNVNCOMMANDBUFFERSETSCISSORPROC)(NVNcommandBuffer* cmdBuf, int x, int y, int w, int h);
typedef void (*PFNNVNCOMMANDBUFFERCLEARCOLORPROC)(NVNcommandBuffer* cmdBuf, int index, const float* color, int mask);
typedef void (*PFNNVNCOMMANDBUFFERBINDPROGRAMPROC)(NVNcommandBuffer* cmdBuf, const NVNprogram* program, int stages);
typedef void (*PFNNVNCOMMANDBUFFERBINDVERTEXATTRIBSTATEPROC)(NVNcommandBuffer* cmdBuf, int numAttribs, const NVNvertexAttribState* attribs);
typedef void (*PFNNVNCOMMANDBUFFERBINDVERTEXSTREAMSTATEPROC)(NVNcommandBuffer* cmdBuf, int numStreams, const NVNvertexStreamState* streams);
typedef void (*PFNNVNCOMMANDBUFFERBINDVERTEXBUFFERPROC)(NVNcommandBuffer* cmdBuf, int index, NVNbufferAddress buffer, size_t size);
typedef void (*PFNNVNCOMMANDBUFFERBINDBLENDSTATEPROC)(NVNcommandBuffer* cmdBuf, const NVNblendState* blend);
typedef void (*PFNNVNCOMMANDBUFFERBINDCOLORSTATEPROC)(NVNcommandBuffer* cmdBuf, const NVNcolorState* color);
typedef void (*PFNNVNCOMMANDBUFFERBINDCHANNELMASKSTATEPROC)(NVNcommandBuffer* cmdBuf, const NVNchannelMaskState* mask);
typedef void (*PFNNVNCOMMANDBUFFERBINDDEPTHSTENCILSTATEPROC)(NVNcommandBuffer* cmdBuf, const NVNdepthStencilState* ds);
typedef void (*PFNNVNCOMMANDBUFFERBINDPOLYGONSTATEPROC)(NVNcommandBuffer* cmdBuf, const NVNpolygonState* poly);
typedef void (*PFNNVNCOMMANDBUFFERDRAWARRAYSPROC)(NVNcommandBuffer* cmdBuf, NVNdrawPrimitive mode, int first, int count);
typedef void (*PFNNVNCOMMANDBUFFERFENCESYNCPROC)(NVNcommandBuffer* cmdBuf, NVNsync* sync, NVNsyncCondition condition, int flags);
typedef void (*PFNNVNCOMMANDBUFFERWAITSYNCPROC)(NVNcommandBuffer* cmdBuf, const NVNsync* sync);

// Queue
typedef void (*PFNNVNQUEUEBUILDERSETDEVICEPROC)(NVNqueueBuilder* builder, NVNdevice* device);
typedef void (*PFNNVNQUEUEBUILDERSETDEFAULTSPROC)(NVNqueueBuilder* builder);
typedef void (*PFNNVNQUEUEBUILDERSETQUEUEMEMORYPROC)(NVNqueueBuilder* builder, void* memory, size_t size);
typedef size_t (*PFNNVNQUEUEBUILDERGETQUEUEMEMORYSIZEPROC)(const NVNqueueBuilder* builder);
typedef NVNboolean (*PFNNVNQUEUEINITIALIZEPROC)(NVNqueue* queue, const NVNqueueBuilder* builder);
typedef void (*PFNNVNQUEUEFINALIZEPROC)(NVNqueue* queue);
typedef void (*PFNNVNQUEUESUBMITCOMMANDSPROC)(NVNqueue* queue, int numCommands, const NVNcommandHandle* handles);
typedef void (*PFNNVNQUEUEPRESENTTEXTUREPROC)(NVNqueue* queue, NVNwindow* window, int textureIndex);
typedef void (*PFNNVNQUEUEFENCESYNCPROC)(NVNqueue* queue, NVNsync* sync, NVNsyncCondition condition, int flags);
typedef NVNboolean (*PFNNVNQUEUEWAITSYNCPROC)(NVNqueue* queue, const NVNsync* sync);
typedef void (*PFNNVNQUEUEFLUSHPROC)(NVNqueue* queue);
typedef void (*PFNNVNQUEUEFINISHPROC)(NVNqueue* queue);

// Window
typedef void (*PFNNVNWINDOWBUILDERSETDEVICEPROC)(NVNwindowBuilder* builder, NVNdevice* device);
typedef void (*PFNNVNWINDOWBUILDERSETDEFAULTSPROC)(NVNwindowBuilder* builder);
typedef void (*PFNNVNWINDOWBUILDERSETNATIVEWINDOWPROC)(NVNwindowBuilder* builder, NVNnativeWindow nativeWindow);
typedef void (*PFNNVNWINDOWBUILDERSETTEXTURESPROC)(NVNwindowBuilder* builder, int numTextures, NVNtexture* const* textures);
typedef void (*PFNNVNWINDOWBUILDERSETPRESENTINTERVALPROC)(NVNwindowBuilder* builder, int presentInterval);
typedef NVNboolean (*PFNNVNWINDOWINITIALIZEPROC)(NVNwindow* window, const NVNwindowBuilder* builder);
typedef void (*PFNNVNWINDOWFINALIZEPROC)(NVNwindow* window);
typedef int (*PFNNVNWINDOWACQUIRETEXTUREPROC)(NVNwindow* window, NVNsync* textureAvailableSync, int* textureIndex);
typedef void (*PFNNVNWINDOWSETCROPPROC)(NVNwindow* window, int x, int y, int w, int h);

// Sync
typedef NVNboolean (*PFNNVNSYNCINITIALIZEPROC)(NVNsync* sync, NVNdevice* device);
typedef void (*PFNNVNSYNCFINALIZEPROC)(NVNsync* sync);
typedef int (*PFNNVNSYNCWAITPROC)(const NVNsync* sync, uint64_t timeoutNs);

// =============================================================================
// Consolidated NVN Proc Table
// =============================================================================
typedef struct {
    PFNNVNDEVICEGETPROCADDRESSPROC                 DeviceGetProcAddress;
    PFNNVNDEVICEBUILDERSETDEFAULTSPROC             DeviceBuilderSetDefaults;
    PFNNVNDEVICEBUILDERSETFLAGSPROC                DeviceBuilderSetFlags;
    PFNNVNDEVICEINITIALIZEPROC                     DeviceInitialize;
    PFNNVNDEVICEFINALIZEPROC                       DeviceFinalize;
    PFNNVNDEVICEGETINTEGERPROC                     DeviceGetInteger;
    PFNNVNDEVICESETWINDOWORIGINMODEPROC            DeviceSetWindowOriginMode;
    PFNNVNDEVICESETDEPTHMODEPROC                   DeviceSetDepthMode;

    PFNNVNMEMORYPOOLBUILDERSETDEVICEPROC           MemoryPoolBuilderSetDevice;
    PFNNVNMEMORYPOOLBUILDERSETDEFAULTSPROC         MemoryPoolBuilderSetDefaults;
    PFNNVNMEMORYPOOLBUILDERSETSTORAGEPROC          MemoryPoolBuilderSetStorage;
    PFNNVNMEMORYPOOLBUILDERSETFLAGSPROC            MemoryPoolBuilderSetFlags;
    PFNNVNMEMORYPOOLINITIALIZEPROC                 MemoryPoolInitialize;
    PFNNVNMEMORYPOOLFINALIZEPROC                   MemoryPoolFinalize;
    PFNNVNMEMORYPOOLMAPPROC                        MemoryPoolMap;
    PFNNVNMEMORYPOOLGETBUFFERADDRESSPROC           MemoryPoolGetBufferAddress;
    PFNNVNMEMORYPOOLGETSIZEPROC                    MemoryPoolGetSize;
    PFNNVNMEMORYPOOLFLUSHMAPPEDRANGEPROC           MemoryPoolFlushMappedRange;

    PFNNVNBUFFERBUILDERSETDEVICEPROC               BufferBuilderSetDevice;
    PFNNVNBUFFERBUILDERSETDEFAULTSPROC             BufferBuilderSetDefaults;
    PFNNVNBUFFERBUILDERSETSTORAGEPROC              BufferBuilderSetStorage;
    PFNNVNBUFFERINITIALIZEPROC                     BufferInitialize;
    PFNNVNBUFFERFINALIZEPROC                       BufferFinalize;
    PFNNVNBUFFERMAPPROC                            BufferMap;
    PFNNVNBUFFERGETADDRESSPROC                     BufferGetAddress;
    PFNNVNBUFFERGETSIZEPROC                        BufferGetSize;
    PFNNVNBUFFERFLUSHMAPPEDRANGEPROC               BufferFlushMappedRange;

    PFNNVNTEXTUREBUILDERSETDEVICEPROC              TextureBuilderSetDevice;
    PFNNVNTEXTUREBUILDERSETDEFAULTSPROC            TextureBuilderSetDefaults;
    PFNNVNTEXTUREBUILDERSETFLAGSPROC               TextureBuilderSetFlags;
    PFNNVNTEXTUREBUILDERSETTARGETPROC              TextureBuilderSetTarget;
    PFNNVNTEXTUREBUILDERSETSIZE2DPROC              TextureBuilderSetSize2D;
    PFNNVNTEXTUREBUILDERSETLEVELSPROC              TextureBuilderSetLevels;
    PFNNVNTEXTUREBUILDERSETFORMATPROC              TextureBuilderSetFormat;
    PFNNVNTEXTUREBUILDERSETSTORAGEPROC             TextureBuilderSetStorage;
    PFNNVNTEXTUREBUILDERGETSTORAGESIZEPROC         TextureBuilderGetStorageSize;
    PFNNVNTEXTUREBUILDERGETSTORAGEALIGNMENTPROC    TextureBuilderGetStorageAlignment;
    PFNNVNTEXTUREINITIALIZEPROC                    TextureInitialize;
    PFNNVNTEXTUREFINALIZEPROC                      TextureFinalize;
    PFNNVNTEXTUREGETWIDTHPROC                      TextureGetWidth;
    PFNNVNTEXTUREGETHEIGHTPROC                     TextureGetHeight;

    PFNNVNPROGRAMINITIALIZEPROC                    ProgramInitialize;
    PFNNVNPROGRAMFINALIZEPROC                      ProgramFinalize;
    PFNNVNPROGRAMSETSHADERSPROC                    ProgramSetShaders;

    PFNNVNVERTEXATTRIBSTATESETDEFAULTSPROC         VertexAttribStateSetDefaults;
    PFNNVNVERTEXATTRIBSTATESETFORMATPROC           VertexAttribStateSetFormat;
    PFNNVNVERTEXATTRIBSTATESETSTREAMINDEXPROC      VertexAttribStateSetStreamIndex;
    PFNNVNVERTEXSTREAMSTATESETDEFAULTSPROC         VertexStreamStateSetDefaults;
    PFNNVNVERTEXSTREAMSTATESETSTRIDEPROC           VertexStreamStateSetStride;
    PFNNVNVERTEXSTREAMSTATESETDIVISORPROC          VertexStreamStateSetDivisor;
    PFNNVNBLENDSTATESETDEFAULTSPROC                BlendStateSetDefaults;
    PFNNVNCOLORSTATESETDEFAULTSPROC                ColorStateSetDefaults;
    PFNNVNCHANNELMASKSTATESETDEFAULTSPROC          ChannelMaskStateSetDefaults;
    PFNNVNDEPTHSTENCILSTATESETDEFAULTSPROC         DepthStencilStateSetDefaults;
    PFNNVNPOLYGONSTATESETDEFAULTSPROC              PolygonStateSetDefaults;

    PFNNVNCOMMANDBUFFERINITIALIZEPROC              CommandBufferInitialize;
    PFNNVNCOMMANDBUFFERFINALIZEPROC                CommandBufferFinalize;
    PFNNVNCOMMANDBUFFERADDCOMMANDMEMORYPROC        CommandBufferAddCommandMemory;
    PFNNVNCOMMANDBUFFERADDCONTROLMEMORYPROC        CommandBufferAddControlMemory;
    PFNNVNCOMMANDBUFFERBEGINRECORDINGPROC          CommandBufferBeginRecording;
    PFNNVNCOMMANDBUFFERENDRECORDINGPROC            CommandBufferEndRecording;
    PFNNVNCOMMANDBUFFERSETRENDERTARGETSPROC        CommandBufferSetRenderTargets;
    PFNNVNCOMMANDBUFFERSETVIEWPORTPROC             CommandBufferSetViewport;
    PFNNVNCOMMANDBUFFERSETSCISSORPROC              CommandBufferSetScissor;
    PFNNVNCOMMANDBUFFERCLEARCOLORPROC              CommandBufferClearColor;
    PFNNVNCOMMANDBUFFERBINDPROGRAMPROC             CommandBufferBindProgram;
    PFNNVNCOMMANDBUFFERBINDVERTEXATTRIBSTATEPROC   CommandBufferBindVertexAttribState;
    PFNNVNCOMMANDBUFFERBINDVERTEXSTREAMSTATEPROC   CommandBufferBindVertexStreamState;
    PFNNVNCOMMANDBUFFERBINDVERTEXBUFFERPROC        CommandBufferBindVertexBuffer;
    PFNNVNCOMMANDBUFFERBINDBLENDSTATEPROC          CommandBufferBindBlendState;
    PFNNVNCOMMANDBUFFERBINDCOLORSTATEPROC          CommandBufferBindColorState;
    PFNNVNCOMMANDBUFFERBINDCHANNELMASKSTATEPROC    CommandBufferBindChannelMaskState;
    PFNNVNCOMMANDBUFFERBINDDEPTHSTENCILSTATEPROC   CommandBufferBindDepthStencilState;
    PFNNVNCOMMANDBUFFERBINDPOLYGONSTATEPROC        CommandBufferBindPolygonState;
    PFNNVNCOMMANDBUFFERDRAWARRAYSPROC              CommandBufferDrawArrays;
    PFNNVNCOMMANDBUFFERFENCESYNCPROC               CommandBufferFenceSync;
    PFNNVNCOMMANDBUFFERWAITSYNCPROC                CommandBufferWaitSync;

    PFNNVNQUEUEBUILDERSETDEVICEPROC                QueueBuilderSetDevice;
    PFNNVNQUEUEBUILDERSETDEFAULTSPROC              QueueBuilderSetDefaults;
    PFNNVNQUEUEBUILDERSETQUEUEMEMORYPROC           QueueBuilderSetQueueMemory;
    PFNNVNQUEUEBUILDERGETQUEUEMEMORYSIZEPROC       QueueBuilderGetQueueMemorySize;
    PFNNVNQUEUEINITIALIZEPROC                      QueueInitialize;
    PFNNVNQUEUEFINALIZEPROC                        QueueFinalize;
    PFNNVNQUEUESUBMITCOMMANDSPROC                  QueueSubmitCommands;
    PFNNVNQUEUEPRESENTTEXTUREPROC                  QueuePresentTexture;
    PFNNVNQUEUEFENCESYNCPROC                       QueueFenceSync;
    PFNNVNQUEUEWAITSYNCPROC                        QueueWaitSync;
    PFNNVNQUEUEFLUSHPROC                           QueueFlush;
    PFNNVNQUEUEFINISHPROC                          QueueFinish;

    PFNNVNWINDOWBUILDERSETDEVICEPROC               WindowBuilderSetDevice;
    PFNNVNWINDOWBUILDERSETDEFAULTSPROC             WindowBuilderSetDefaults;
    PFNNVNWINDOWBUILDERSETNATIVEWINDOWPROC         WindowBuilderSetNativeWindow;
    PFNNVNWINDOWBUILDERSETTEXTURESPROC             WindowBuilderSetTextures;
    PFNNVNWINDOWBUILDERSETPRESENTINTERVALPROC      WindowBuilderSetPresentInterval;
    PFNNVNWINDOWINITIALIZEPROC                     WindowInitialize;
    PFNNVNWINDOWFINALIZEPROC                       WindowFinalize;
    PFNNVNWINDOWACQUIRETEXTUREPROC                 WindowAcquireTexture;
    PFNNVNWINDOWSETCROPPROC                        WindowSetCrop;

    PFNNVNSYNCINITIALIZEPROC                       SyncInitialize;
    PFNNVNSYNCFINALIZEPROC                         SyncFinalize;
    PFNNVNSYNCWAITPROC                             SyncWait;
} NvnProcs;

#define NVN_LOAD_PROC(procs, dev, field, sym) \
    ((procs)->field = (__typeof__((procs)->field))(procs)->DeviceGetProcAddress((dev), (sym)))

static inline int nvn_load_device_procs(const NVNdevice* device, NvnProcs* p) {
    if (!p || !p->DeviceGetProcAddress) {
        return 0;
    }
    NVN_LOAD_PROC(p, device, DeviceBuilderSetDefaults,           "nvnDeviceBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, DeviceBuilderSetFlags,              "nvnDeviceBuilderSetFlags");
    NVN_LOAD_PROC(p, device, DeviceInitialize,                   "nvnDeviceInitialize");
    NVN_LOAD_PROC(p, device, DeviceFinalize,                     "nvnDeviceFinalize");
    NVN_LOAD_PROC(p, device, DeviceGetInteger,                   "nvnDeviceGetInteger");
    NVN_LOAD_PROC(p, device, DeviceSetWindowOriginMode,          "nvnDeviceSetWindowOriginMode");
    NVN_LOAD_PROC(p, device, DeviceSetDepthMode,                 "nvnDeviceSetDepthMode");

    NVN_LOAD_PROC(p, device, MemoryPoolBuilderSetDevice,         "nvnMemoryPoolBuilderSetDevice");
    NVN_LOAD_PROC(p, device, MemoryPoolBuilderSetDefaults,       "nvnMemoryPoolBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, MemoryPoolBuilderSetStorage,        "nvnMemoryPoolBuilderSetStorage");
    NVN_LOAD_PROC(p, device, MemoryPoolBuilderSetFlags,          "nvnMemoryPoolBuilderSetFlags");
    NVN_LOAD_PROC(p, device, MemoryPoolInitialize,               "nvnMemoryPoolInitialize");
    NVN_LOAD_PROC(p, device, MemoryPoolFinalize,                 "nvnMemoryPoolFinalize");
    NVN_LOAD_PROC(p, device, MemoryPoolMap,                      "nvnMemoryPoolMap");
    NVN_LOAD_PROC(p, device, MemoryPoolGetBufferAddress,         "nvnMemoryPoolGetBufferAddress");
    NVN_LOAD_PROC(p, device, MemoryPoolGetSize,                  "nvnMemoryPoolGetSize");
    NVN_LOAD_PROC(p, device, MemoryPoolFlushMappedRange,         "nvnMemoryPoolFlushMappedRange");

    NVN_LOAD_PROC(p, device, BufferBuilderSetDevice,             "nvnBufferBuilderSetDevice");
    NVN_LOAD_PROC(p, device, BufferBuilderSetDefaults,           "nvnBufferBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, BufferBuilderSetStorage,            "nvnBufferBuilderSetStorage");
    NVN_LOAD_PROC(p, device, BufferInitialize,                   "nvnBufferInitialize");
    NVN_LOAD_PROC(p, device, BufferFinalize,                     "nvnBufferFinalize");
    NVN_LOAD_PROC(p, device, BufferMap,                          "nvnBufferMap");
    NVN_LOAD_PROC(p, device, BufferGetAddress,                   "nvnBufferGetAddress");
    NVN_LOAD_PROC(p, device, BufferGetSize,                      "nvnBufferGetSize");
    NVN_LOAD_PROC(p, device, BufferFlushMappedRange,             "nvnBufferFlushMappedRange");

    NVN_LOAD_PROC(p, device, TextureBuilderSetDevice,            "nvnTextureBuilderSetDevice");
    NVN_LOAD_PROC(p, device, TextureBuilderSetDefaults,          "nvnTextureBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, TextureBuilderSetFlags,             "nvnTextureBuilderSetFlags");
    NVN_LOAD_PROC(p, device, TextureBuilderSetTarget,            "nvnTextureBuilderSetTarget");
    NVN_LOAD_PROC(p, device, TextureBuilderSetSize2D,            "nvnTextureBuilderSetSize2D");
    NVN_LOAD_PROC(p, device, TextureBuilderSetLevels,            "nvnTextureBuilderSetLevels");
    NVN_LOAD_PROC(p, device, TextureBuilderSetFormat,            "nvnTextureBuilderSetFormat");
    NVN_LOAD_PROC(p, device, TextureBuilderSetStorage,           "nvnTextureBuilderSetStorage");
    NVN_LOAD_PROC(p, device, TextureBuilderGetStorageSize,       "nvnTextureBuilderGetStorageSize");
    NVN_LOAD_PROC(p, device, TextureBuilderGetStorageAlignment,  "nvnTextureBuilderGetStorageAlignment");
    NVN_LOAD_PROC(p, device, TextureInitialize,                  "nvnTextureInitialize");
    NVN_LOAD_PROC(p, device, TextureFinalize,                    "nvnTextureFinalize");
    NVN_LOAD_PROC(p, device, TextureGetWidth,                    "nvnTextureGetWidth");
    NVN_LOAD_PROC(p, device, TextureGetHeight,                   "nvnTextureGetHeight");

    NVN_LOAD_PROC(p, device, ProgramInitialize,                  "nvnProgramInitialize");
    NVN_LOAD_PROC(p, device, ProgramFinalize,                    "nvnProgramFinalize");
    NVN_LOAD_PROC(p, device, ProgramSetShaders,                  "nvnProgramSetShaders");

    NVN_LOAD_PROC(p, device, VertexAttribStateSetDefaults,       "nvnVertexAttribStateSetDefaults");
    NVN_LOAD_PROC(p, device, VertexAttribStateSetFormat,         "nvnVertexAttribStateSetFormat");
    NVN_LOAD_PROC(p, device, VertexAttribStateSetStreamIndex,    "nvnVertexAttribStateSetStreamIndex");
    NVN_LOAD_PROC(p, device, VertexStreamStateSetDefaults,       "nvnVertexStreamStateSetDefaults");
    NVN_LOAD_PROC(p, device, VertexStreamStateSetStride,         "nvnVertexStreamStateSetStride");
    NVN_LOAD_PROC(p, device, VertexStreamStateSetDivisor,        "nvnVertexStreamStateSetDivisor");
    NVN_LOAD_PROC(p, device, BlendStateSetDefaults,              "nvnBlendStateSetDefaults");
    NVN_LOAD_PROC(p, device, ColorStateSetDefaults,              "nvnColorStateSetDefaults");
    NVN_LOAD_PROC(p, device, ChannelMaskStateSetDefaults,        "nvnChannelMaskStateSetDefaults");
    NVN_LOAD_PROC(p, device, DepthStencilStateSetDefaults,       "nvnDepthStencilStateSetDefaults");
    NVN_LOAD_PROC(p, device, PolygonStateSetDefaults,            "nvnPolygonStateSetDefaults");

    NVN_LOAD_PROC(p, device, CommandBufferInitialize,            "nvnCommandBufferInitialize");
    NVN_LOAD_PROC(p, device, CommandBufferFinalize,              "nvnCommandBufferFinalize");
    NVN_LOAD_PROC(p, device, CommandBufferAddCommandMemory,      "nvnCommandBufferAddCommandMemory");
    NVN_LOAD_PROC(p, device, CommandBufferAddControlMemory,      "nvnCommandBufferAddControlMemory");
    NVN_LOAD_PROC(p, device, CommandBufferBeginRecording,        "nvnCommandBufferBeginRecording");
    NVN_LOAD_PROC(p, device, CommandBufferEndRecording,          "nvnCommandBufferEndRecording");
    NVN_LOAD_PROC(p, device, CommandBufferSetRenderTargets,      "nvnCommandBufferSetRenderTargets");
    NVN_LOAD_PROC(p, device, CommandBufferSetViewport,           "nvnCommandBufferSetViewport");
    NVN_LOAD_PROC(p, device, CommandBufferSetScissor,            "nvnCommandBufferSetScissor");
    NVN_LOAD_PROC(p, device, CommandBufferClearColor,            "nvnCommandBufferClearColor");
    NVN_LOAD_PROC(p, device, CommandBufferBindProgram,           "nvnCommandBufferBindProgram");
    NVN_LOAD_PROC(p, device, CommandBufferBindVertexAttribState, "nvnCommandBufferBindVertexAttribState");
    NVN_LOAD_PROC(p, device, CommandBufferBindVertexStreamState, "nvnCommandBufferBindVertexStreamState");
    NVN_LOAD_PROC(p, device, CommandBufferBindVertexBuffer,      "nvnCommandBufferBindVertexBuffer");
    NVN_LOAD_PROC(p, device, CommandBufferBindBlendState,        "nvnCommandBufferBindBlendState");
    NVN_LOAD_PROC(p, device, CommandBufferBindColorState,        "nvnCommandBufferBindColorState");
    NVN_LOAD_PROC(p, device, CommandBufferBindChannelMaskState,  "nvnCommandBufferBindChannelMaskState");
    NVN_LOAD_PROC(p, device, CommandBufferBindDepthStencilState, "nvnCommandBufferBindDepthStencilState");
    NVN_LOAD_PROC(p, device, CommandBufferBindPolygonState,      "nvnCommandBufferBindPolygonState");
    NVN_LOAD_PROC(p, device, CommandBufferDrawArrays,            "nvnCommandBufferDrawArrays");
    NVN_LOAD_PROC(p, device, CommandBufferFenceSync,             "nvnCommandBufferFenceSync");
    NVN_LOAD_PROC(p, device, CommandBufferWaitSync,              "nvnCommandBufferWaitSync");

    NVN_LOAD_PROC(p, device, QueueBuilderSetDevice,              "nvnQueueBuilderSetDevice");
    NVN_LOAD_PROC(p, device, QueueBuilderSetDefaults,            "nvnQueueBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, QueueBuilderSetQueueMemory,         "nvnQueueBuilderSetQueueMemory");
    NVN_LOAD_PROC(p, device, QueueBuilderGetQueueMemorySize,     "nvnQueueBuilderGetQueueMemorySize");
    NVN_LOAD_PROC(p, device, QueueInitialize,                    "nvnQueueInitialize");
    NVN_LOAD_PROC(p, device, QueueFinalize,                      "nvnQueueFinalize");
    NVN_LOAD_PROC(p, device, QueueSubmitCommands,                "nvnQueueSubmitCommands");
    NVN_LOAD_PROC(p, device, QueuePresentTexture,                "nvnQueuePresentTexture");
    NVN_LOAD_PROC(p, device, QueueFenceSync,                     "nvnQueueFenceSync");
    NVN_LOAD_PROC(p, device, QueueWaitSync,                      "nvnQueueWaitSync");
    NVN_LOAD_PROC(p, device, QueueFlush,                         "nvnQueueFlush");
    NVN_LOAD_PROC(p, device, QueueFinish,                        "nvnQueueFinish");

    NVN_LOAD_PROC(p, device, WindowBuilderSetDevice,             "nvnWindowBuilderSetDevice");
    NVN_LOAD_PROC(p, device, WindowBuilderSetDefaults,           "nvnWindowBuilderSetDefaults");
    NVN_LOAD_PROC(p, device, WindowBuilderSetNativeWindow,       "nvnWindowBuilderSetNativeWindow");
    NVN_LOAD_PROC(p, device, WindowBuilderSetTextures,           "nvnWindowBuilderSetTextures");
    NVN_LOAD_PROC(p, device, WindowBuilderSetPresentInterval,    "nvnWindowBuilderSetPresentInterval");
    NVN_LOAD_PROC(p, device, WindowInitialize,                   "nvnWindowInitialize");
    NVN_LOAD_PROC(p, device, WindowFinalize,                     "nvnWindowFinalize");
    NVN_LOAD_PROC(p, device, WindowAcquireTexture,               "nvnWindowAcquireTexture");
    NVN_LOAD_PROC(p, device, WindowSetCrop,                      "nvnWindowSetCrop");

    NVN_LOAD_PROC(p, device, SyncInitialize,                     "nvnSyncInitialize");
    NVN_LOAD_PROC(p, device, SyncFinalize,                       "nvnSyncFinalize");
    NVN_LOAD_PROC(p, device, SyncWait,                           "nvnSyncWait");

    return p->DeviceInitialize != NULL &&
           p->MemoryPoolInitialize != NULL &&
           p->BufferInitialize != NULL &&
           p->TextureInitialize != NULL &&
           p->ProgramInitialize != NULL &&
           p->ProgramSetShaders != NULL &&
           p->CommandBufferInitialize != NULL &&
           p->CommandBufferDrawArrays != NULL &&
           p->QueueInitialize != NULL &&
           p->QueueSubmitCommands != NULL &&
           p->QueuePresentTexture != NULL &&
           p->WindowInitialize != NULL &&
           p->SyncInitialize != NULL;
}

#endif  // WASMNX_NVN_MIN_H
