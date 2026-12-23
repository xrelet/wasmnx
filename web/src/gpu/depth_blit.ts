// WebGPU only copies whole depth subresources, so smaller regions are drawn instead.
// The source offset travels in the instance index, which needs no uniform buffer.
const DEPTH_BLIT_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) offset: vec2i,
}

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) offsets: u32) -> VsOut {
  var out: VsOut;
  out.pos = vec4f(f32((v << 1u) & 2u) * 2.0 - 1.0, f32(v & 2u) * 2.0 - 1.0, 0.0, 1.0);
  out.offset = vec2i(i32(offsets >> 16u), i32(offsets & 0xffffu)) - vec2i(32768);
  return out;
}

@fragment
fn fs(in: VsOut) -> @builtin(frag_depth) f32 {
  return textureLoad(src, vec2i(in.pos.xy) + in.offset, 0);
}
`;

export interface DepthRegion {
  texture: GPUTexture;
  mip: number;
  layer: number;
  x: number;
  y: number;
}

const mipSize = (size: number, mip: number): number => Math.max(1, size >> mip);

export function coversWholeSubresource(region: DepthRegion, width: number, height: number): boolean {
  const { texture, mip, x, y } = region;
  return (
    x === 0 &&
    y === 0 &&
    width === mipSize(texture.width, mip) &&
    height === mipSize(texture.height, mip)
  );
}

export class DepthBlitter {
  #device: GPUDevice;
  #module: GPUShaderModule | null = null;
  #pipelines = new Map<GPUTextureFormat, GPURenderPipeline>();

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** Copies one layer of depth. Stencil in the destination keeps its contents. */
  copy(
    encoder: GPUCommandEncoder,
    src: DepthRegion,
    dst: DepthRegion,
    width: number,
    height: number,
  ): boolean {
    const w = Math.min(
      width,
      mipSize(src.texture.width, src.mip) - src.x,
      mipSize(dst.texture.width, dst.mip) - dst.x,
    );
    const h = Math.min(
      height,
      mipSize(src.texture.height, src.mip) - src.y,
      mipSize(dst.texture.height, dst.mip) - dst.y,
    );
    if (w <= 0 || h <= 0) return false;

    const { format } = dst.texture;
    const hasStencil = format.endsWith('stencil8');
    const pipeline = this.#pipeline(format);
    const pass = encoder.beginRenderPass({
      label: 'depth-blit',
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.#view(dst, 'all'),
        depthLoadOp: 'load',
        depthStoreOp: 'store',
        ...(hasStencil ? { stencilLoadOp: 'load', stencilStoreOp: 'store' } : {}),
      },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.#device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: this.#view(src, 'depth-only') }],
      }),
    );
    pass.setScissorRect(dst.x, dst.y, w, h);
    pass.draw(3, 1, 0, (((src.x - dst.x + 32768) << 16) | (src.y - dst.y + 32768)) >>> 0);
    pass.end();
    return true;
  }

  #view(region: DepthRegion, aspect: GPUTextureAspect): GPUTextureView {
    return region.texture.createView({
      dimension: '2d',
      aspect,
      baseMipLevel: region.mip,
      mipLevelCount: 1,
      baseArrayLayer: region.layer,
      arrayLayerCount: 1,
    });
  }

  #pipeline(format: GPUTextureFormat): GPURenderPipeline {
    let pipeline = this.#pipelines.get(format);
    if (!pipeline) {
      this.#module ??= this.#device.createShaderModule({
        label: 'depth-blit',
        code: DEPTH_BLIT_WGSL,
      });
      pipeline = this.#device.createRenderPipeline({
        label: `depth-blit-${format}`,
        layout: 'auto',
        vertex: { module: this.#module, entryPoint: 'vs' },
        fragment: { module: this.#module, entryPoint: 'fs', targets: [] },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format, depthWriteEnabled: true, depthCompare: 'always' },
      });
      this.#pipelines.set(format, pipeline);
    }
    return pipeline;
  }
}
