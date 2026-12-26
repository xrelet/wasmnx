#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/abi.hpp"
#include "common/gpu_cmd.hpp"
#include "common/types.hpp"
#include "gpu/gles/glsl_to_wgsl.hpp"
#include "gpu/nvn/gpu_cmd_writer.hpp"
#include "gpu/nvn/nvn_mem.hpp"

namespace wasmnx::gpu {

// ============================================================================
// Self-contained EGL 1.5 + OpenGL ES 3.2 / Desktop GL constants
// (zero host <GL/gl.h> or <EGL/egl.h> dependency for WASM64 portability)
// ============================================================================
namespace gl {

// EGL constants
inline constexpr u32 kEglFalse                = 0;
inline constexpr u32 kEglTrue                 = 1;
inline constexpr u32 kEglSuccess              = 0x3000;
inline constexpr u32 kEglNotInitialized       = 0x3001;
inline constexpr u32 kEglBadAlloc             = 0x3003;
inline constexpr u32 kEglBadAttribute         = 0x3004;
inline constexpr u32 kEglBadConfig            = 0x3005;
inline constexpr u32 kEglBadContext           = 0x3006;
inline constexpr u32 kEglBadDisplay           = 0x3008;
inline constexpr u32 kEglBadParameter         = 0x300C;
inline constexpr u32 kEglBadSurface           = 0x300D;

inline constexpr u32 kEglBufferSize           = 0x3020;
inline constexpr u32 kEglAlphaSize            = 0x3021;
inline constexpr u32 kEglBlueSize             = 0x3022;
inline constexpr u32 kEglGreenSize            = 0x3023;
inline constexpr u32 kEglRedSize              = 0x3024;
inline constexpr u32 kEglDepthSize            = 0x3025;
inline constexpr u32 kEglStencilSize          = 0x3026;
inline constexpr u32 kEglConfigCaveat         = 0x3027;
inline constexpr u32 kEglConfigId             = 0x3028;
inline constexpr u32 kEglMaxPbufferHeight     = 0x302A;
inline constexpr u32 kEglMaxPbufferPixels     = 0x302B;
inline constexpr u32 kEglMaxPbufferWidth      = 0x302C;
inline constexpr u32 kEglNativeRenderable     = 0x302D;
inline constexpr u32 kEglNativeVisualId       = 0x302E;
inline constexpr u32 kEglSampleBuffers        = 0x3032;
inline constexpr u32 kEglSamples              = 0x3031;
inline constexpr u32 kEglSurfaceType          = 0x3033;
inline constexpr u32 kEglNone                 = 0x3038;
inline constexpr u32 kEglRenderableType       = 0x3040;
inline constexpr u32 kEglVendor               = 0x3053;
inline constexpr u32 kEglVersion              = 0x3054;
inline constexpr u32 kEglExtensions           = 0x3055;
inline constexpr u32 kEglHeight               = 0x3056;
inline constexpr u32 kEglWidth                = 0x3057;
inline constexpr u32 kEglDraw                 = 0x3059;
inline constexpr u32 kEglRead                 = 0x305A;
inline constexpr u32 kEglClientApis           = 0x308D;
inline constexpr u32 kEglContextClientType    = 0x3097;
inline constexpr u32 kEglContextClientVersion = 0x3098;
inline constexpr u32 kEglOpenglEsApi          = 0x30A0;
inline constexpr u32 kEglOpenglApi            = 0x30A2;
inline constexpr u32 kEglWindowBit            = 0x0004;
inline constexpr u32 kEglPbufferBit           = 0x0001;
inline constexpr u32 kEglOpenglEs2Bit         = 0x0004;
inline constexpr u32 kEglOpenglEs3Bit         = 0x0040;
inline constexpr u32 kEglOpenglBit            = 0x0008;

// GL error codes
inline constexpr u32 kGlNoError               = 0x0000;
inline constexpr u32 kGlInvalidEnum           = 0x0500;
inline constexpr u32 kGlInvalidValue          = 0x0501;
inline constexpr u32 kGlInvalidOperation      = 0x0502;
inline constexpr u32 kGlOutOfMemory           = 0x0505;
inline constexpr u32 kGlInvalidFramebufferOp  = 0x0506;

// Clear masks
inline constexpr u32 kGlDepthBufferBit        = 0x0100;
inline constexpr u32 kGlStencilBufferBit      = 0x0400;
inline constexpr u32 kGlColorBufferBit        = 0x4000;

// Primitive topologies
inline constexpr u32 kGlPoints                = 0x0000;
inline constexpr u32 kGlLines                 = 0x0001;
inline constexpr u32 kGlLineLoop              = 0x0002;
inline constexpr u32 kGlLineStrip             = 0x0003;
inline constexpr u32 kGlTriangles             = 0x0004;
inline constexpr u32 kGlTriangleStrip         = 0x0005;
inline constexpr u32 kGlTriangleFan           = 0x0006;
inline constexpr u32 kGlQuads                 = 0x0007;

// Compare functions
inline constexpr u32 kGlNever                 = 0x0200;
inline constexpr u32 kGlLess                  = 0x0201;
inline constexpr u32 kGlEqual                 = 0x0202;
inline constexpr u32 kGlLequal                = 0x0203;
inline constexpr u32 kGlGreater               = 0x0204;
inline constexpr u32 kGlNotequal              = 0x0205;
inline constexpr u32 kGlGequal                = 0x0206;
inline constexpr u32 kGlAlways                = 0x0207;

// Blend factors & equations
inline constexpr u32 kGlZero                  = 0;
inline constexpr u32 kGlOne                   = 1;
inline constexpr u32 kGlSrcColor              = 0x0300;
inline constexpr u32 kGlOneMinusSrcColor      = 0x0301;
inline constexpr u32 kGlSrcAlpha              = 0x0302;
inline constexpr u32 kGlOneMinusSrcAlpha      = 0x0303;
inline constexpr u32 kGlDstAlpha              = 0x0304;
inline constexpr u32 kGlOneMinusDstAlpha      = 0x0305;
inline constexpr u32 kGlDstColor              = 0x0306;
inline constexpr u32 kGlOneMinusDstColor      = 0x0307;
inline constexpr u32 kGlSrcAlphaSaturate      = 0x0308;
inline constexpr u32 kGlConstantColor         = 0x8001;
inline constexpr u32 kGlOneMinusConstantColor = 0x8002;
inline constexpr u32 kGlConstantAlpha         = 0x8003;
inline constexpr u32 kGlOneMinusConstantAlpha = 0x8004;
inline constexpr u32 kGlFuncAdd               = 0x8006;
inline constexpr u32 kGlMin                   = 0x8007;
inline constexpr u32 kGlMax                   = 0x8008;
inline constexpr u32 kGlFuncSubtract          = 0x800A;
inline constexpr u32 kGlFuncReverseSubtract   = 0x800B;

// Capabilities / Enable flags
inline constexpr u32 kGlCullFace              = 0x0B44;
inline constexpr u32 kGlDepthTest             = 0x0B71;
inline constexpr u32 kGlStencilTest           = 0x0B90;
inline constexpr u32 kGlBlend                 = 0x0BE2;
inline constexpr u32 kGlScissorTest           = 0x0C11;
inline constexpr u32 kGlPolygonOffsetFill     = 0x8037;
inline constexpr u32 kGlFront                 = 0x0404;
inline constexpr u32 kGlBack                  = 0x0405;
inline constexpr u32 kGlFrontAndBack          = 0x0408;
inline constexpr u32 kGlCw                    = 0x0900;
inline constexpr u32 kGlCcw                   = 0x0901;

// Pixel store parameters
inline constexpr u32 kGlUnpackRowLength       = 0x0CF2;
inline constexpr u32 kGlUnpackSkipRows        = 0x0CF3;
inline constexpr u32 kGlUnpackSkipPixels      = 0x0CF4;
inline constexpr u32 kGlUnpackAlignment       = 0x0CF5;
inline constexpr u32 kGlPackAlignment         = 0x0D05;
inline constexpr u32 kGlUnpackImageHeight     = 0x806E;

// Data types
inline constexpr u32 kGlByte                  = 0x1400;
inline constexpr u32 kGlUnsignedByte          = 0x1401;
inline constexpr u32 kGlShort                 = 0x1402;
inline constexpr u32 kGlUnsignedShort         = 0x1403;
inline constexpr u32 kGlInt                   = 0x1404;
inline constexpr u32 kGlUnsignedInt           = 0x1405;
inline constexpr u32 kGlFloat                 = 0x1406;
inline constexpr u32 kGlHalfFloat             = 0x140B;
inline constexpr u32 kGlUnsignedShort565      = 0x8363;
inline constexpr u32 kGlUnsignedShort4444     = 0x8033;
inline constexpr u32 kGlUnsignedShort5551     = 0x8034;
inline constexpr u32 kGlUnsignedInt2101010Rev = 0x8368;
inline constexpr u32 kGlUnsignedInt248        = 0x84FA;
inline constexpr u32 kGlFloat32UnsignedInt248 = 0x8DAD;

// Texture targets & units & parameters
inline constexpr u32 kGlTexture2D             = 0x0DE1;
inline constexpr u32 kGlTexture3D             = 0x806F;
inline constexpr u32 kGlTextureCubeMap        = 0x8513;
inline constexpr u32 kGlTextureCubeMapPosX    = 0x8515;
inline constexpr u32 kGlTextureCubeMapNegZ    = 0x851A;
inline constexpr u32 kGlTexture2DArray        = 0x8C1A;
inline constexpr u32 kGlTexture0              = 0x84C0;
inline constexpr u32 kGlTextureMagFilter      = 0x2800;
inline constexpr u32 kGlTextureMinFilter      = 0x2801;
inline constexpr u32 kGlTextureWrapS          = 0x2802;
inline constexpr u32 kGlTextureWrapT          = 0x2803;
inline constexpr u32 kGlTextureWrapR          = 0x8072;
inline constexpr u32 kGlTextureMinLod         = 0x813A;
inline constexpr u32 kGlTextureMaxLod         = 0x813B;
inline constexpr u32 kGlTextureBaseLevel      = 0x813C;
inline constexpr u32 kGlTextureMaxLevel       = 0x813D;
inline constexpr u32 kGlTextureCompareMode    = 0x884C;
inline constexpr u32 kGlTextureCompareFunc    = 0x884D;
inline constexpr u32 kGlCompareRefToTexture   = 0x884E;
inline constexpr u32 kGlTextureMaxAnisotropy  = 0x84FE;
inline constexpr u32 kGlNearest               = 0x2600;
inline constexpr u32 kGlLinear                = 0x2601;
inline constexpr u32 kGlNearestMipmapNearest  = 0x2700;
inline constexpr u32 kGlLinearMipmapNearest   = 0x2701;
inline constexpr u32 kGlNearestMipmapLinear   = 0x2702;
inline constexpr u32 kGlLinearMipmapLinear    = 0x2703;
inline constexpr u32 kGlRepeat                = 0x2901;
inline constexpr u32 kGlClampToEdge           = 0x812F;
inline constexpr u32 kGlMirroredRepeat        = 0x8370;

// Texture pixel & internal formats
inline constexpr u32 kGlDepthComponent        = 0x1902;
inline constexpr u32 kGlRed                   = 0x1903;
inline constexpr u32 kGlAlpha                 = 0x1906;
inline constexpr u32 kGlRgb                   = 0x1907;
inline constexpr u32 kGlRgba                  = 0x1908;
inline constexpr u32 kGlLuminance             = 0x1909;
inline constexpr u32 kGlLuminanceAlpha        = 0x190A;
inline constexpr u32 kGlBgra                  = 0x80E1;
inline constexpr u32 kGlRg                    = 0x8227;
inline constexpr u32 kGlDepthStencil          = 0x84F9;
inline constexpr u32 kGlRgb8                  = 0x8051;
inline constexpr u32 kGlRgba4                 = 0x8056;
inline constexpr u32 kGlRgb5A1                = 0x8057;
inline constexpr u32 kGlRgba8                 = 0x8058;
inline constexpr u32 kGlRgb10A2               = 0x8059;
inline constexpr u32 kGlRgb565                = 0x8D62;
inline constexpr u32 kGlDepthComponent16      = 0x81A5;
inline constexpr u32 kGlDepthComponent24      = 0x81A6;
inline constexpr u32 kGlDepthComponent32F     = 0x8CAC;
inline constexpr u32 kGlDepth24Stencil8       = 0x88F0;
inline constexpr u32 kGlDepth32FStencil8      = 0x8CAD;
inline constexpr u32 kGlR8                    = 0x8229;
inline constexpr u32 kGlRg8                   = 0x822B;
inline constexpr u32 kGlR16F                  = 0x822D;
inline constexpr u32 kGlR32F                  = 0x822E;
inline constexpr u32 kGlRg16F                 = 0x822F;
inline constexpr u32 kGlRg32F                 = 0x8230;
inline constexpr u32 kGlR8I                   = 0x8231;
inline constexpr u32 kGlR8UI                  = 0x8232;
inline constexpr u32 kGlR16I                  = 0x8233;
inline constexpr u32 kGlR16UI                 = 0x8234;
inline constexpr u32 kGlR32I                  = 0x8235;
inline constexpr u32 kGlR32UI                 = 0x8236;
inline constexpr u32 kGlRgba32F               = 0x8814;
inline constexpr u32 kGlRgba16F               = 0x881A;
inline constexpr u32 kGlR11FG11FB10F          = 0x8C3A;
inline constexpr u32 kGlSrgb8                 = 0x8C41;
inline constexpr u32 kGlSrgb8Alpha8           = 0x8C43;
inline constexpr u32 kGlRgba8Snorm            = 0x8F97;
inline constexpr u32 kGlRgba8UI               = 0x8D7C;
inline constexpr u32 kGlRgba8I                = 0x8D8E;
inline constexpr u32 kGlRgba32UI              = 0x8D70;

// Compressed formats (BC / S3TC / RGTC / BPTC / ASTC)
inline constexpr u32 kGlCompressedRgbS3tcDxt1       = 0x83F0;
inline constexpr u32 kGlCompressedRgbaS3tcDxt1      = 0x83F1;
inline constexpr u32 kGlCompressedRgbaS3tcDxt3      = 0x83F2;
inline constexpr u32 kGlCompressedRgbaS3tcDxt5      = 0x83F3;
inline constexpr u32 kGlCompressedSrgbS3tcDxt1      = 0x8C4C;
inline constexpr u32 kGlCompressedSrgbAlphaS3tcDxt1 = 0x8C4D;
inline constexpr u32 kGlCompressedSrgbAlphaS3tcDxt3 = 0x8C4E;
inline constexpr u32 kGlCompressedSrgbAlphaS3tcDxt5 = 0x8C4F;
inline constexpr u32 kGlCompressedRedRgtc1          = 0x8DBB;
inline constexpr u32 kGlCompressedSignedRedRgtc1    = 0x8DBC;
inline constexpr u32 kGlCompressedRgRgtc2           = 0x8DBD;
inline constexpr u32 kGlCompressedSignedRgRgtc2     = 0x8DBE;
inline constexpr u32 kGlCompressedRgbaBptcUnorm     = 0x8E8C;
inline constexpr u32 kGlCompressedSrgbAlphaBptc     = 0x8E8D;
inline constexpr u32 kGlCompressedRgbBptcSignedF    = 0x8E8E;
inline constexpr u32 kGlCompressedRgbBptcUnsignedF  = 0x8E8F;
inline constexpr u32 kGlCompressedRgbaAstc4x4       = 0x93B0;
inline constexpr u32 kGlCompressedRgbaAstc5x5       = 0x93B2;
inline constexpr u32 kGlCompressedRgbaAstc6x6       = 0x93B4;
inline constexpr u32 kGlCompressedRgbaAstc8x8       = 0x93B7;
inline constexpr u32 kGlCompressedSrgb8Alpha8Astc4x4 = 0x93D0;

// Buffer targets & map flags
inline constexpr u32 kGlArrayBuffer           = 0x8892;
inline constexpr u32 kGlElementArrayBuffer    = 0x8893;
inline constexpr u32 kGlPixelPackBuffer       = 0x88EB;
inline constexpr u32 kGlPixelUnpackBuffer     = 0x88EC;
inline constexpr u32 kGlUniformBuffer         = 0x8A11;
inline constexpr u32 kGlCopyReadBuffer        = 0x8F36;
inline constexpr u32 kGlCopyWriteBuffer       = 0x8F37;
inline constexpr u32 kGlShaderStorageBuffer   = 0x90D2;
inline constexpr u32 kGlMapReadBit            = 0x0001;
inline constexpr u32 kGlMapWriteBit           = 0x0002;
inline constexpr u32 kGlMapInvalidateRangeBit = 0x0004;
inline constexpr u32 kGlMapInvalidateBufBit   = 0x0008;
inline constexpr u32 kGlMapFlushExplicitBit   = 0x0010;
inline constexpr u32 kGlWriteOnly             = 0x88B9;
inline constexpr u32 kGlReadWrite             = 0x88BA;

// Framebuffer & Renderbuffer constants
inline constexpr u32 kGlFramebuffer           = 0x8D40;
inline constexpr u32 kGlRenderbuffer          = 0x8D41;
inline constexpr u32 kGlReadFramebuffer       = 0x8CA8;
inline constexpr u32 kGlDrawFramebuffer       = 0x8CA9;
inline constexpr u32 kGlColorAttachment0      = 0x8CE0;
inline constexpr u32 kGlDepthAttachment       = 0x8D00;
inline constexpr u32 kGlStencilAttachment     = 0x8D20;
inline constexpr u32 kGlDepthStencilAttach    = 0x821A;
inline constexpr u32 kGlFramebufferComplete   = 0x8CD5;
inline constexpr u32 kGlColor                 = 0x1800;
inline constexpr u32 kGlDepth                 = 0x1801;
inline constexpr u32 kGlStencil               = 0x1802;

// Shader & Program constants
inline constexpr u32 kGlFragmentShader        = 0x8B30;
inline constexpr u32 kGlVertexShader          = 0x8B31;
inline constexpr u32 kGlComputeShader         = 0x91B9;
inline constexpr u32 kGlShaderType            = 0x8B4F;
inline constexpr u32 kGlDeleteStatus          = 0x8B80;
inline constexpr u32 kGlCompileStatus         = 0x8B81;
inline constexpr u32 kGlLinkStatus            = 0x8B82;
inline constexpr u32 kGlValidateStatus        = 0x8B83;
inline constexpr u32 kGlInfoLogLength         = 0x8B84;
inline constexpr u32 kGlAttachedShaders       = 0x8B85;
inline constexpr u32 kGlActiveUniforms        = 0x8B86;
inline constexpr u32 kGlActiveUniformMaxLen   = 0x8B87;
inline constexpr u32 kGlShaderSourceLength    = 0x8B88;
inline constexpr u32 kGlActiveAttributes      = 0x8B89;
inline constexpr u32 kGlActiveAttrMaxLen      = 0x8B8A;
inline constexpr u32 kGlActiveUniformBlocks   = 0x8A36;
inline constexpr u32 kGlInvalidIndex          = 0xFFFFFFFFu;

// String & Integer query enums
inline constexpr u32 kGlVendor                = 0x1F00;
inline constexpr u32 kGlRenderer              = 0x1F01;
inline constexpr u32 kGlVersion               = 0x1F02;
inline constexpr u32 kGlExtensions            = 0x1F03;
inline constexpr u32 kGlShadingLangVersion    = 0x8B8C;
inline constexpr u32 kGlNumExtensions         = 0x821D;
inline constexpr u32 kGlMajorVersion          = 0x821B;
inline constexpr u32 kGlMinorVersion          = 0x821C;
inline constexpr u32 kGlViewport              = 0x0BA2;
inline constexpr u32 kGlScissorBox            = 0x0C10;
inline constexpr u32 kGlMaxTextureSize        = 0x0D33;
inline constexpr u32 kGlMaxViewportDims       = 0x0D3A;
inline constexpr u32 kGlMaxVertexAttribs      = 0x8869;
inline constexpr u32 kGlMaxTextureImageUnits  = 0x8872;
inline constexpr u32 kGlMaxCombinedTexUnits   = 0x8B4D;
inline constexpr u32 kGlMaxUniformBufferBinds = 0x8A2F;
inline constexpr u32 kGlUniformBufOffAlign    = 0x8A34;
inline constexpr u32 kGlMaxColorAttachments   = 0x8CDF;
inline constexpr u32 kGlMaxDrawBuffers        = 0x8824;
inline constexpr u32 kGlMaxSamples            = 0x8D57;
inline constexpr u32 kGlMaxArrayTexLayers     = 0x88FF;
inline constexpr u32 kGlMaxCubeMapTexSize     = 0x851C;
inline constexpr u32 kGlMax3DTextureSize      = 0x8073;
inline constexpr u32 kGlCurrentProgram        = 0x8B8D;
inline constexpr u32 kGlArrayBufferBinding    = 0x8894;
inline constexpr u32 kGlElemArrayBufBinding   = 0x8895;
inline constexpr u32 kGlVertexArrayBinding    = 0x85B5;
inline constexpr u32 kGlFramebufferBinding    = 0x8CA6;
inline constexpr u32 kGlActiveTexture         = 0x84E0;
inline constexpr u32 kGlTextureBinding2D      = 0x8069;

// Sync constants
inline constexpr u32 kGlSyncGpuCommandsComplete = 0x9117;
inline constexpr u32 kGlAlreadySignaled         = 0x911A;
inline constexpr u32 kGlConditionSatisfied      = 0x911C;

}  // namespace gl

// ============================================================================
// EGL + OpenGL ES 3.2 / Desktop GL Interposition Runtime
// Emits directly into wasmnx::gpu::GpuCmdWriter (WebGPU command stream)
// ============================================================================
class GlesRuntime {
public:
    GlesRuntime();
    explicit GlesRuntime(GpuCmdWriter& external_writer, u32 resource_id_base = 1);

    GpuCmdWriter& CmdWriter() { return *writer_; }
    const GpuCmdWriter& CmdWriter() const { return *writer_; }
    std::vector<u8> DrainCommands() {
        OnCommandsDrained();
        return writer_->Drain();
    }
    void OnCommandsDrained() {
        const u32 prev_bank = active_staging_bank_ ^ 1u;
        staging_bank_in_use_[prev_bank] = false;
        OnCommandsDrainedBank(active_staging_bank_);
    }
    void OnCommandsDrainedBank(u32& out_bank) {
        out_bank = active_staging_bank_;
        staging_bank_in_use_[out_bank] = true;
        client_array_cursor_ = 0;
        const u32 next_bank = out_bank ^ 1u;
        if (!staging_bank_in_use_[next_bank]) {
            active_staging_bank_ = next_bank;
            upload_staging_cursor_[next_bank] = 0;
            overflow_staging_[next_bank].clear();
            overflow_slab_cursor_[next_bank] = 0;
        }
    }
    void CompleteDrain(u32 bank) {
        if (bank >= 2u) return;
        staging_bank_in_use_[bank] = false;
        if (bank != active_staging_bank_) {
            overflow_staging_[bank].clear();
            overflow_slab_cursor_[bank] = 0;
            upload_staging_cursor_[bank] = 0;
            if (staging_bank_in_use_[active_staging_bank_]) {
                active_staging_bank_ = bank;
            }
        }
    }

    // Configure an upload staging ring buffer in host linear memory (WASM64 compatible)
    void EnableUploadStaging(size_t bytes);
    // Optional guest virtual memory scratch arena for glGetString / eglQueryString / glMapBufferRange
    void SetGuestScratchArena(VAddr base_va, size_t size);

    // Synthetic guest PC <-> canonical hook ID conversion (matches NvnDispatcher)
    static constexpr VAddr HookIdToGuestPc(u32 hook_id) {
        return abi::kInterposeRegionBase + static_cast<VAddr>(hook_id) * 4ULL;
    }

    static constexpr u32 GuestPcToHookId(VAddr pc) {
        if (pc < abi::kInterposeRegionBase ||
            pc >= abi::kInterposeRegionBase + abi::kInterposeRegionSize) {
            return 0;
        }
        return static_cast<u32>((pc - abi::kInterposeRegionBase) >> 2);
    }

    // Lookup canonical EGL/GL hook ID & trampoline PC (supports EXT/OES/ARB/KHR aliases)
    static u32 GetHookId(std::string_view name);
    static VAddr GetProcAddress(std::string_view name);

    // AAPCS64 Guest Call Dispatcher
    bool Dispatch(abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32 hook_id);

    // Direct C++ inspection helpers (for diagnostics & tests)
    std::string_view GetStringView(u32 name) const;
    std::string_view GetEglStringView(u32 name) const;
    const GlslLinkResult* GetLinkedProgram(u32 program_id) const;
    u32 ActiveDefaultColorTexId() const;

    // ---- EGL 1.5 API ----
    u64  EglGetDisplay(u64 native_display);
    u32  EglInitialize(const GuestMemCallbacks& mem, u64 dpy, VAddr major_ptr, VAddr minor_ptr);
    u32  EglTerminate(u64 dpy);
    u32  EglBindAPI(u32 api);
    u32  EglChooseConfig(const GuestMemCallbacks& mem, u64 dpy, VAddr attrib_list,
                         VAddr configs, i32 config_size, VAddr num_config);
    u32  EglGetConfigs(const GuestMemCallbacks& mem, u64 dpy, VAddr configs,
                       i32 config_size, VAddr num_config);
    u32  EglGetConfigAttrib(const GuestMemCallbacks& mem, u64 dpy, u64 config,
                            i32 attribute, VAddr value_ptr);
    u64  EglCreateWindowSurface(const GuestMemCallbacks& mem, u64 dpy, u64 config,
                                u64 native_window, VAddr attrib_list);
    u64  EglCreatePbufferSurface(const GuestMemCallbacks& mem, u64 dpy, u64 config,
                                 VAddr attrib_list);
    u32  EglDestroySurface(u64 dpy, u64 surface);
    u32  EglQuerySurface(const GuestMemCallbacks& mem, u64 dpy, u64 surface,
                         i32 attribute, VAddr value_ptr);
    u64  EglCreateContext(const GuestMemCallbacks& mem, u64 dpy, u64 config,
                          u64 share_ctx, VAddr attrib_list);
    u32  EglDestroyContext(u64 dpy, u64 ctx);
    u32  EglQueryContext(const GuestMemCallbacks& mem, u64 dpy, u64 ctx,
                         i32 attribute, VAddr value_ptr);
    u32  EglMakeCurrent(u64 dpy, u64 draw_surf, u64 read_surf, u64 ctx);
    u64  EglGetCurrentContext() const { return current_context_; }
    u64  EglGetCurrentDisplay() const { return current_display_; }
    u64  EglGetCurrentSurface(i32 readdraw) const;
    u32  EglSwapInterval(u64 dpy, i32 interval);
    u32  EglSwapBuffers(u64 dpy, u64 surface);
    VAddr EglQueryString(const GuestMemCallbacks& mem, u64 dpy, i32 name);
    u32  EglGetError();
    VAddr EglGetProcAddress(const GuestMemCallbacks& mem, VAddr procname_va);

    // ---- GL Queries & Errors ----
    VAddr GlGetString(const GuestMemCallbacks& mem, u32 name);
    VAddr GlGetStringi(const GuestMemCallbacks& mem, u32 name, u32 index);
    void  GlGetIntegerv(const GuestMemCallbacks& mem, u32 pname, VAddr data);
    void  GlGetBooleanv(const GuestMemCallbacks& mem, u32 pname, VAddr data);
    void  GlGetFloatv(const GuestMemCallbacks& mem, u32 pname, VAddr data);
    u32   GlGetError();
    void  GlPixelStorei(u32 pname, i32 param);

    // ---- GL Viewport / Scissor / Clear / State ----
    void GlViewport(i32 x, i32 y, i32 w, i32 h);
    void GlScissor(i32 x, i32 y, i32 w, i32 h);
    void GlDepthRangef(f32 n, f32 f);
    void GlClearColor(f32 r, f32 g, f32 b, f32 a);
    void GlClearDepthf(f32 d);
    void GlClearStencil(i32 s);
    void GlClear(u32 mask);
    void GlClearBufferfv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va);
    void GlClearBufferiv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va);
    void GlClearBufferuiv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va);
    void GlClearBufferfi(u32 buffer, i32 drawbuffer, f32 depth, i32 stencil);

    void GlEnable(u32 cap);
    void GlDisable(u32 cap);
    u32  GlIsEnabled(u32 cap) const;
    void GlBlendFunc(u32 sfactor, u32 dfactor);
    void GlBlendFuncSeparate(u32 src_rgb, u32 dst_rgb, u32 src_a, u32 dst_a);
    void GlBlendEquation(u32 mode);
    void GlBlendEquationSeparate(u32 mode_rgb, u32 mode_a);
    void GlBlendColor(f32 r, f32 g, f32 b, f32 a);
    void GlDepthFunc(u32 func);
    void GlDepthMask(u32 flag);
    void GlStencilFunc(u32 func, i32 ref, u32 mask);
    void GlStencilFuncSeparate(u32 face, u32 func, i32 ref, u32 mask);
    void GlStencilMask(u32 mask);
    void GlStencilMaskSeparate(u32 face, u32 mask);
    void GlStencilOp(u32 sfail, u32 dpfail, u32 dppass);
    void GlStencilOpSeparate(u32 face, u32 sfail, u32 dpfail, u32 dppass);
    void GlCullFace(u32 mode);
    void GlFrontFace(u32 mode);
    void GlColorMask(u32 r, u32 g, u32 b, u32 a);

    // ---- GL Buffers ----
    void  GlGenBuffers(const GuestMemCallbacks& mem, i32 n, VAddr buffers_va);
    void  GlDeleteBuffers(const GuestMemCallbacks& mem, i32 n, VAddr buffers_va);
    u32   GlIsBuffer(u32 buffer) const;
    void  GlBindBuffer(u32 target, u32 buffer);
    void  GlBufferData(const GuestMemCallbacks& mem, u32 target, i64 size, VAddr data_va, u32 usage);
    void  GlBufferSubData(const GuestMemCallbacks& mem, u32 target, i64 offset, i64 size, VAddr data_va);
    void  GlBindBufferBase(u32 target, u32 index, u32 buffer);
    void  GlBindBufferRange(u32 target, u32 index, u32 buffer, i64 offset, i64 size);
    void  GlCopyBufferSubData(u32 read_target, u32 write_target, i64 read_off, i64 write_off, i64 size);
    VAddr GlMapBufferRange(const GuestMemCallbacks& mem, u32 target, i64 offset, i64 length, u32 access);
    VAddr GlMapBuffer(const GuestMemCallbacks& mem, u32 target, u32 access);
    void  GlFlushMappedBufferRange(const GuestMemCallbacks& mem, u32 target, i64 offset, i64 length);
    u32   GlUnmapBuffer(const GuestMemCallbacks& mem, u32 target);

    // ---- GL Vertex Arrays & Attributes ----
    void GlGenVertexArrays(const GuestMemCallbacks& mem, i32 n, VAddr arrays_va);
    void GlDeleteVertexArrays(const GuestMemCallbacks& mem, i32 n, VAddr arrays_va);
    u32  GlIsVertexArray(u32 array) const;
    void GlBindVertexArray(u32 array);
    void GlEnableVertexAttribArray(u32 index);
    void GlDisableVertexAttribArray(u32 index);
    void GlVertexAttribPointer(u32 index, i32 size, u32 type, u32 normalized, i32 stride, VAddr pointer);
    void GlVertexAttribIPointer(u32 index, i32 size, u32 type, i32 stride, VAddr pointer);
    void GlVertexAttribDivisor(u32 index, u32 divisor);

    // ---- GL Textures, Compressed Textures, Mipmaps, Samplers ----
    void GlGenTextures(const GuestMemCallbacks& mem, i32 n, VAddr textures_va);
    void GlDeleteTextures(const GuestMemCallbacks& mem, i32 n, VAddr textures_va);
    u32  GlIsTexture(u32 texture) const;
    void GlActiveTexture(u32 texture_unit);
    void GlBindTexture(u32 target, u32 texture);
    void GlTexStorage2D(u32 target, i32 levels, u32 internalformat, i32 width, i32 height);
    void GlTexStorage3D(u32 target, i32 levels, u32 internalformat, i32 width, i32 height, i32 depth);
    void GlTexImage2D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 internalformat,
                      i32 width, i32 height, i32 border, u32 format, u32 type, VAddr pixels_va);
    void GlTexSubImage2D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 xoffset, i32 yoffset,
                         i32 width, i32 height, u32 format, u32 type, VAddr pixels_va);
    void GlTexImage3D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 internalformat,
                      i32 width, i32 height, i32 depth, i32 border, u32 format, u32 type, VAddr pixels_va);
    void GlTexSubImage3D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 xoff, i32 yoff, i32 zoff,
                         i32 width, i32 height, i32 depth, u32 format, u32 type, VAddr pixels_va);
    void GlCompressedTexImage2D(const GuestMemCallbacks& mem, u32 target, i32 level, u32 internalformat,
                                i32 width, i32 height, i32 border, i32 image_size, VAddr data_va);
    void GlCompressedTexSubImage2D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 xoff, i32 yoff,
                                   i32 width, i32 height, u32 format, i32 image_size, VAddr data_va);
    void GlTexParameteri(u32 target, u32 pname, i32 param);
    void GlTexParameterf(u32 target, u32 pname, f32 param);
    void GlGenerateMipmap(const GuestMemCallbacks& mem, u32 target);

    void GlGenSamplers(const GuestMemCallbacks& mem, i32 n, VAddr samplers_va);
    void GlDeleteSamplers(const GuestMemCallbacks& mem, i32 n, VAddr samplers_va);
    u32  GlIsSampler(u32 sampler) const;
    void GlBindSampler(u32 unit, u32 sampler);
    void GlSamplerParameteri(u32 sampler, u32 pname, i32 param);
    void GlSamplerParameterf(u32 sampler, u32 pname, f32 param);

    // ---- GL Framebuffers & Renderbuffers ----
    void GlGenRenderbuffers(const GuestMemCallbacks& mem, i32 n, VAddr rbs_va);
    void GlDeleteRenderbuffers(const GuestMemCallbacks& mem, i32 n, VAddr rbs_va);
    u32  GlIsRenderbuffer(u32 rb) const;
    void GlBindRenderbuffer(u32 target, u32 rb);
    void GlRenderbufferStorage(u32 target, u32 internalformat, i32 width, i32 height);
    void GlGenFramebuffers(const GuestMemCallbacks& mem, i32 n, VAddr fbs_va);
    void GlDeleteFramebuffers(const GuestMemCallbacks& mem, i32 n, VAddr fbs_va);
    u32  GlIsFramebuffer(u32 fb) const;
    void GlBindFramebuffer(u32 target, u32 fb);
    void GlFramebufferTexture2D(u32 target, u32 attachment, u32 textarget, u32 texture, i32 level);
    void GlFramebufferTextureLayer(u32 target, u32 attachment, u32 texture, i32 level, i32 layer);
    void GlFramebufferRenderbuffer(u32 target, u32 attachment, u32 rbtarget, u32 renderbuffer);
    void GlDrawBuffers(const GuestMemCallbacks& mem, i32 n, VAddr bufs_va);
    void GlReadBuffer(u32 mode);
    u32  GlCheckFramebufferStatus(u32 target) const;
    void GlBlitFramebuffer(i32 sx0, i32 sy0, i32 sx1, i32 sy1,
                           i32 dx0, i32 dy0, i32 dx1, i32 dy1, u32 mask, u32 filter);

    // ---- GL Shaders, Programs, Uniforms ----
    u32  GlCreateShader(u32 type);
    void GlShaderSource(const GuestMemCallbacks& mem, u32 shader, i32 count,
                        VAddr strings_va, VAddr lengths_va);
    void GlCompileShader(u32 shader);
    void GlGetShaderiv(const GuestMemCallbacks& mem, u32 shader, u32 pname, VAddr params_va);
    void GlGetShaderInfoLog(const GuestMemCallbacks& mem, u32 shader, i32 max_len,
                            VAddr length_va, VAddr info_log_va);
    void GlDeleteShader(u32 shader);
    u32  GlIsShader(u32 shader) const;

    u32  GlCreateProgram();
    void GlAttachShader(u32 program, u32 shader);
    void GlDetachShader(u32 program, u32 shader);
    void GlBindAttribLocation(const GuestMemCallbacks& mem, u32 program, u32 index, VAddr name_va);
    void GlLinkProgram(u32 program);
    void GlValidateProgram(u32 program);
    void GlGetProgramiv(const GuestMemCallbacks& mem, u32 program, u32 pname, VAddr params_va);
    void GlGetProgramInfoLog(const GuestMemCallbacks& mem, u32 program, i32 max_len,
                             VAddr length_va, VAddr info_log_va);
    void GlUseProgram(u32 program);
    void GlDeleteProgram(u32 program);
    u32  GlIsProgram(u32 program) const;
    i32  GlGetAttribLocation(const GuestMemCallbacks& mem, u32 program, VAddr name_va);
    i32  GlGetUniformLocation(const GuestMemCallbacks& mem, u32 program, VAddr name_va);
    u32  GlGetUniformBlockIndex(const GuestMemCallbacks& mem, u32 program, VAddr name_va);
    void GlUniformBlockBinding(u32 program, u32 block_index, u32 binding_point);

    void GlUniform1i(i32 loc, i32 v0);
    void GlUniform2i(i32 loc, i32 v0, i32 v1);
    void GlUniform3i(i32 loc, i32 v0, i32 v1, i32 v2);
    void GlUniform4i(i32 loc, i32 v0, i32 v1, i32 v2, i32 v3);
    void GlUniform1iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform2iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform3iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform4iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform1ui(i32 loc, u32 v0);
    void GlUniform1f(i32 loc, f32 v0);
    void GlUniform2f(i32 loc, f32 v0, f32 v1);
    void GlUniform3f(i32 loc, f32 v0, f32 v1, f32 v2);
    void GlUniform4f(i32 loc, f32 v0, f32 v1, f32 v2, f32 v3);
    void GlUniform1fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform2fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform3fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniform4fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va);
    void GlUniformMatrix2fv(const GuestMemCallbacks& mem, i32 loc, i32 count, u32 transpose, VAddr value_va);
    void GlUniformMatrix3fv(const GuestMemCallbacks& mem, i32 loc, i32 count, u32 transpose, VAddr value_va);
    void GlUniformMatrix4fv(const GuestMemCallbacks& mem, i32 loc, i32 count, u32 transpose, VAddr value_va);

    // ---- GL Draw Calls & Sync ----
    void GlDrawArrays(const GuestMemCallbacks& mem, u32 mode, i32 first, i32 count);
    void GlDrawArraysInstanced(const GuestMemCallbacks& mem, u32 mode, i32 first, i32 count, i32 instance_count);
    void GlDrawElements(const GuestMemCallbacks& mem, u32 mode, i32 count, u32 type, VAddr indices);
    void GlDrawElementsInstanced(const GuestMemCallbacks& mem, u32 mode, i32 count, u32 type,
                                 VAddr indices, i32 instance_count);
    void GlDrawRangeElements(const GuestMemCallbacks& mem, u32 mode, u32 start, u32 end,
                             i32 count, u32 type, VAddr indices);
    void GlDrawElementsBaseVertex(const GuestMemCallbacks& mem, u32 mode, i32 count, u32 type,
                                  VAddr indices, i32 base_vertex);
    u64  GlFenceSync(u32 condition, u32 flags);
    u32  GlClientWaitSync(u64 sync, u32 flags, u64 timeout);
    void GlWaitSync(u64 sync, u32 flags, u64 timeout);
    void GlDeleteSync(u64 sync);

private:
    struct EglSurface {
        u64 handle = 0;
        u32 width = 1280;
        u32 height = 720;
        u32 color_tex_id = 0;
        u32 depth_tex_id = 0;
        i32 swap_interval = 1;
        bool is_pbuffer = false;
    };

    struct GlBuffer {
        u32 gl_id = 0;
        u32 pool_id = 0;
        u64 size = 0;
        u64 allocated_size = 0;
        u32 usage = 0;
        std::vector<u8> cpu_data;
        bool mapped = false;
        VAddr map_va = 0;
        u64 map_offset = 0;
        u64 map_length = 0;
        u32 map_access = 0;
    };

    struct GlVertexAttrib {
        bool enabled = false;
        i32 size = 4;
        u32 type = gl::kGlFloat;
        bool normalized = false;
        bool integer = false;
        i32 stride = 0;
        u64 offset = 0;
        u32 buffer_id = 0;
        u32 divisor = 0;
    };

    struct GlVao {
        u32 gl_id = 0;
        u32 element_array_buffer = 0;
        std::array<GlVertexAttrib, 16> attribs{};
    };

    struct GlSamplerParams {
        u32 min_filter = gl::kGlNearestMipmapLinear;
        u32 mag_filter = gl::kGlLinear;
        u32 wrap_s = gl::kGlRepeat;
        u32 wrap_t = gl::kGlRepeat;
        u32 wrap_r = gl::kGlRepeat;
        f32 lod_min = -1000.0f;
        f32 lod_max = 1000.0f;
        f32 max_aniso = 1.0f;
        u32 compare_mode = 0;
        u32 compare_func = gl::kGlLequal;
        u32 host_sampler_id = 0;
        bool dirty = true;
    };

    struct GlTexture {
        u32 gl_id = 0;
        u32 host_tex_id = 0;
        u32 gl_target = gl::kGlTexture2D;
        u32 gpu_target = 1;
        u32 width = 0;
        u32 height = 0;
        u32 depth = 1;
        u32 levels = 1;
        u32 layers = 1;
        u32 internal_format = gl::kGlRgba8;
        GpuFormat gpu_format = GpuFormat::RGBA8Unorm;
        bool is_compressed = false;
        bool immutable = false;
        bool created = false;
        GlSamplerParams sampler{};
        std::vector<u8> mip0_rgba;  // CPU shadow for RGBA8 software mipmap generation
    };

    struct GlSamplerObj {
        u32 gl_id = 0;
        GlSamplerParams params{};
    };

    struct GlRenderbuffer {
        u32 gl_id = 0;
        u32 host_tex_id = 0;
        u32 width = 0;
        u32 height = 0;
        u32 internal_format = gl::kGlRgba8;
        GpuFormat gpu_format = GpuFormat::RGBA8Unorm;
    };

    struct GlFboAttachment {
        u32 host_tex_id = 0;
        u32 gl_obj_id = 0;
        u32 width = 0;
        u32 height = 0;
        i32 level = 0;
        i32 layer = 0;
        bool is_rbo = false;
    };

    struct GlFramebuffer {
        u32 gl_id = 0;
        std::array<GlFboAttachment, 8> color{};
        GlFboAttachment depth{};
        GlFboAttachment stencil{};
        std::array<u32, 8> draw_buffers{gl::kGlColorAttachment0, 0, 0, 0, 0, 0, 0, 0};
        u32 draw_buffer_count = 1;
        u32 read_buffer = gl::kGlColorAttachment0;
    };

    struct GlShader {
        u32 gl_id = 0;
        u32 gl_type = gl::kGlVertexShader;
        std::string source;
        bool compiled = false;
        std::string info_log;
        GlslCompileResult compile_result;
    };

    struct UniformLocEntry {
        std::string base_name;
        u32 byte_offset = 0;
        u32 element_stride = 0;
        u32 array_remaining = 1;
        GlslDataType type = GlslDataType::Unknown;
        bool is_sampler = false;
        u32 sampler_slot = 0;
    };

    struct GlProgram {
        u32 gl_id = 0;
        u32 vs_shader_id = 0;
        u32 fs_shader_id = 0;
        u32 host_vs_id = 0;
        u32 host_fs_id = 0;
        bool linked = false;
        std::string info_log;
        std::unordered_map<std::string, u32> attrib_bindings;
        GlslLinkResult link_result;
        std::unordered_map<std::string, i32> uniform_name_to_loc;
        std::vector<UniformLocEntry> uniform_locs;
        std::vector<std::string> ubo_block_names;
        std::unordered_map<u32, u32> ubo_block_index_to_gl_binding;  // block_index -> GL UBO binding point
        u32 default_ubo_pool_id = 0;
        u64 default_ubo_pool_size = 0;
        std::vector<u8> default_ubo_data;
        bool default_ubo_dirty = false;
        // sampler_slot -> GL texture unit (set by glUniform1i on sampler uniform)
        std::unordered_map<u32, u32> sampler_slot_to_tex_unit;
    };

    struct IndexedBufferBinding {
        u32 buffer_id = 0;
        u64 offset = 0;
        u64 size = 0;
    };

    // Internal helpers
    u32 AllocHostPoolId() { return next_host_pool_id_++; }
    u32 AllocHostTexId() { return next_host_tex_id_++; }
    u32 AllocHostSamplerId() { return next_host_sampler_id_++; }
    u32 AllocHostShaderId() { return next_host_shader_id_++; }

    u32& BoundBufferSlot(u32 target);
    GlBuffer* GetBoundBuffer(u32 target);
    GlVao& CurrentVao();
    GlTexture* GetBoundTexture(u32 target);
    u32 EnsureSamplerEmitted(GlSamplerParams& params);

    PAddr StageOrResolveGuestRange(const GuestMemCallbacks& mem, VAddr cpu_va, u64 size);
    PAddr StageHostBytes(const GuestMemCallbacks& mem, const void* data, size_t size);
    VAddr InternGuestString(const GuestMemCallbacks& mem, std::string_view str);
    VAddr AllocGuestScratch(size_t size, size_t align = 16);

    void FlushRenderTargets();
    void FlushViewportAndScissor();
    void FlushPipelineState(GpuTopology topo);
    void FlushVertexState(const GuestMemCallbacks& mem, u32 vertex_count_hint);
    void FlushUniformsAndTextures(const GuestMemCallbacks& mem);
    void PrepareForDraw(const GuestMemCallbacks& mem, u32 gl_mode, u32 vertex_count_hint);

    void WriteUniformFloats(i32 loc, i32 count, u32 vec_components, const f32* data);
    void WriteUniformInts(i32 loc, i32 count, u32 vec_components, const i32* data);
    void WriteUniformMatrix(i32 loc, i32 count, u32 dim, bool transpose, const f32* data);

    GpuCmdWriter owned_writer_;
    GpuCmdWriter* writer_ = nullptr;

    u8* AllocUploadStaging(size_t size);

    // Staging & scratch arenas (double-buffered for concurrent multi-core recording + GPU drain)
    u32 active_staging_bank_ = 0;
    std::array<bool, 2> staging_bank_in_use_{false, false};
    size_t staging_bank_bytes_ = 0;
    std::array<std::vector<u8>, 2> upload_staging_;  // Allocated on first use
    std::array<size_t, 2> upload_staging_cursor_{0, 0};
    std::array<std::vector<std::vector<u8>>, 2> overflow_staging_;
    std::array<size_t, 2> overflow_slab_cursor_{0, 0};
    VAddr guest_scratch_base_ = 0;
    size_t guest_scratch_size_ = 0;
    size_t guest_scratch_cursor_ = 0;
    std::unordered_map<std::string, VAddr> interned_strings_;

    // Host GPU resource ID counters
    u32 next_host_pool_id_ = 1;
    u32 next_host_tex_id_ = 1;
    u32 next_host_sampler_id_ = 1;
    u32 next_host_shader_id_ = 1;
    u32 next_sync_id_ = 1;

    // EGL state
    bool egl_initialized_ = false;
    u32 egl_error_ = gl::kEglSuccess;
    u32 egl_bound_api_ = gl::kEglOpenglEsApi;
    u64 current_display_ = 0;
    u64 current_draw_surface_ = 0;
    u64 current_read_surface_ = 0;
    u64 current_context_ = 0;
    u64 next_egl_surface_ = 0x100;
    u64 next_egl_context_ = 0x200;
    std::unordered_map<u64, EglSurface> surfaces_;
    std::unordered_map<u64, u32> contexts_;

    // GL error & pixel store
    u32 gl_error_ = gl::kGlNoError;
    i32 unpack_alignment_ = 4;
    i32 unpack_row_length_ = 0;
    i32 unpack_skip_rows_ = 0;
    i32 unpack_skip_pixels_ = 0;
    i32 unpack_image_height_ = 0;
    i32 pack_alignment_ = 4;

    // GL object tables & counters
    u32 next_gl_buffer_ = 1;
    u32 next_gl_vao_ = 1;
    u32 next_gl_tex_ = 1;
    u32 next_gl_sampler_ = 1;
    u32 next_gl_rbo_ = 1;
    u32 next_gl_fbo_ = 1;
    u32 next_gl_shader_ = 1;
    u32 next_gl_program_ = 1;
    u64 next_gl_sync_ = 1;

    std::unordered_map<u32, GlBuffer> buffers_;
    std::unordered_map<u32, GlVao> vaos_;
    std::unordered_map<u32, GlTexture> textures_;
    std::unordered_map<u32, GlSamplerObj> samplers_;
    std::unordered_map<u32, GlRenderbuffer> renderbuffers_;
    std::unordered_map<u32, GlFramebuffer> framebuffers_;
    std::unordered_map<u32, GlShader> shaders_;
    std::unordered_map<u32, GlProgram> programs_;

    // Current GL bindings
    u32 bound_array_buffer_ = 0;
    u32 bound_uniform_buffer_ = 0;
    u32 bound_storage_buffer_ = 0;
    u32 bound_copy_read_buffer_ = 0;
    u32 bound_copy_write_buffer_ = 0;
    u32 bound_pixel_pack_buffer_ = 0;
    u32 bound_pixel_unpack_buffer_ = 0;
    u32 dummy_buffer_binding_ = 0;

    std::array<IndexedBufferBinding, 16> ubo_bindings_{};
    std::array<IndexedBufferBinding, 16> ssbo_bindings_{};

    u32 bound_vao_ = 0;
    u32 active_tex_unit_ = 0;
    std::array<u32, 32> bound_tex_2d_{};
    std::array<u32, 32> bound_tex_cube_{};
    std::array<u32, 32> bound_tex_2d_array_{};
    std::array<u32, 32> bound_tex_3d_{};
    std::array<u32, 32> bound_samplers_{};

    u32 bound_rbo_ = 0;
    u32 bound_draw_fbo_ = 0;
    u32 bound_read_fbo_ = 0;
    u32 current_program_ = 0;

    // Transient client-side vertex/index array staging pool (bump-allocated per command stream
    // so multiple client-side streams within one draw or across draws never overwrite each other)
    u32 client_array_pool_id_ = 0;
    u64 client_array_pool_size_ = 0;
    u64 client_array_cursor_ = 0;
    std::pair<u32, u64> StageClientArraySlice(const GuestMemCallbacks& mem, VAddr src_va, u64 bytes);

    // Pipeline & Rasterizer state
    i32 vp_x_ = 0, vp_y_ = 0, vp_w_ = 1280, vp_h_ = 720;
    f32 depth_near_ = 0.0f, depth_far_ = 1.0f;
    i32 sc_x_ = 0, sc_y_ = 0, sc_w_ = 1280, sc_h_ = 720;
    f32 clear_r_ = 0.0f, clear_g_ = 0.0f, clear_b_ = 0.0f, clear_a_ = 0.0f;
    f32 clear_depth_ = 1.0f;
    i32 clear_stencil_ = 0;

    bool blend_enabled_ = false;
    bool depth_test_enabled_ = false;
    bool depth_write_enabled_ = true;
    bool cull_face_enabled_ = false;
    bool scissor_test_enabled_ = false;
    bool stencil_test_enabled_ = false;

    u32 blend_src_rgb_ = gl::kGlOne;
    u32 blend_dst_rgb_ = gl::kGlZero;
    u32 blend_op_rgb_ = gl::kGlFuncAdd;
    u32 blend_src_a_ = gl::kGlOne;
    u32 blend_dst_a_ = gl::kGlZero;
    u32 blend_op_a_ = gl::kGlFuncAdd;
    f32 blend_color_[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    u32 depth_func_ = gl::kGlLess;
    u32 cull_mode_ = gl::kGlBack;
    u32 front_face_ = gl::kGlCcw;
    u32 color_write_mask_ = 0xFu;

    u32 stencil_func_front_ = gl::kGlAlways;
    i32 stencil_ref_front_ = 0;
    u32 stencil_mask_front_ = 0xFFFFFFFFu;
    u32 stencil_write_mask_front_ = 0xFFFFFFFFu;
    u32 stencil_sfail_front_ = 0x1E00;  // GL_KEEP
    u32 stencil_dpfail_front_ = 0x1E00;
    u32 stencil_dppass_front_ = 0x1E00;

    // Dirty flags
    bool rt_dirty_ = true;
    bool viewport_dirty_ = true;
    bool scissor_dirty_ = true;
    bool pipeline_dirty_ = true;
    bool vertex_format_dirty_ = true;
    u32 last_topology_ = static_cast<u32>(GpuTopology::TriangleList);
    u32 active_rt_w_ = 1280;
    u32 active_rt_h_ = 720;
};

}  // namespace wasmnx::gpu
