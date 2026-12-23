const FULLSCREEN_VS = /* wgsl */ `
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const SCALED_BLIT_WGSL = /* wgsl */ `
struct Params {
  dstOrigin: vec2f,
  scale: vec2f,
  srcOrigin: vec2f,
  srcEnd: vec2f,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: Params;
${FULLSCREEN_VS}
@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let texel = params.srcOrigin + (pos.xy - params.dstOrigin) * params.scale;
  let inside = clamp(texel, params.srcOrigin + 0.5, params.srcEnd - 0.5);
  return textureSampleLevel(src, samp, inside / vec2f(textureDimensions(src)), 0.0);
}
`;

export interface TextureRect {
  texture: GPUTexture;
  mip: number;
  layer: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

const mipSize = (size: number, mip: number): number => Math.max(1, size >> mip);

const isIntegerFormat = (format: GPUTextureFormat): boolean => /[us]int$/.test(format);

function layerView({ texture, mip, layer }: Pick<TextureRect, 'texture' | 'mip' | 'layer'>): GPUTextureView {
  return texture.createView({
    dimension: '2d',
    baseMipLevel: mip,
    mipLevelCount: 1,
    baseArrayLayer: layer,
    arrayLayerCount: 1,
  });
}

const MAX_CACHED_PARAMS = 64;

/** Copies between rectangles of different sizes, which copyTextureToTexture cannot do. */
export class ScaledBlitter {
  #device: GPUDevice;
  #module: GPUShaderModule;
  #pipelines = new Map<string, GPURenderPipeline>();
  #samplers = new Map<GPUFilterMode, GPUSampler>();
  #params = new Map<string, GPUBuffer>();

  constructor(device: GPUDevice) {
    this.#device = device;
    this.#module = device.createShaderModule({ label: 'scaled-blit', code: SCALED_BLIT_WGSL });
  }

  static supports(src: GPUTexture, dst: GPUTexture): boolean {
    if (src.dimension !== '2d' || dst.dimension !== '2d') return false;
    if (src.sampleCount !== 1 || dst.sampleCount !== 1) return false;
    if ((dst.usage & GPUTextureUsage.RENDER_ATTACHMENT) === 0) return false;
    return ![src.format, dst.format].some(
      (format) => isIntegerFormat(format) || /^(depth|stencil)|32float$/.test(format),
    );
  }

  blit(encoder: GPUCommandEncoder, src: TextureRect, dst: TextureRect, linear: boolean): void {
    const width = Math.min(dst.width, mipSize(dst.texture.width, dst.mip) - dst.x);
    const height = Math.min(dst.height, mipSize(dst.texture.height, dst.mip) - dst.y);
    if (width <= 0 || height <= 0 || src.width <= 0 || src.height <= 0) return;

    const pipeline = this.#pipeline(dst.texture.format);
    const pass = encoder.beginRenderPass({
      label: 'scaled-blit',
      colorAttachments: [{ view: layerView(dst), loadOp: 'load', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.#device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: layerView(src) },
          { binding: 1, resource: this.#sampler(linear ? 'linear' : 'nearest') },
          { binding: 2, resource: { buffer: this.#paramBuffer(src, dst) } },
        ],
      }),
    );
    pass.setScissorRect(dst.x, dst.y, width, height);
    pass.draw(3);
    pass.end();
  }

  #paramBuffer(src: TextureRect, dst: TextureRect): GPUBuffer {
    const values = [
      dst.x,
      dst.y,
      src.width / dst.width,
      src.height / dst.height,
      src.x,
      src.y,
      src.x + src.width,
      src.y + src.height,
    ];
    const key = values.join();
    let buffer = this.#params.get(key);
    if (!buffer) {
      // Dropped buffers may still be in use by the current encoder, so they are not destroyed.
      if (this.#params.size >= MAX_CACHED_PARAMS) this.#params.clear();
      buffer = this.#device.createBuffer({
        label: 'scaled-blit-params',
        size: values.length * 4,
        usage: GPUBufferUsage.UNIFORM,
        mappedAtCreation: true,
      });
      new Float32Array(buffer.getMappedRange()).set(values);
      buffer.unmap();
      this.#params.set(key, buffer);
    }
    return buffer;
  }

  #sampler(filter: GPUFilterMode): GPUSampler {
    let sampler = this.#samplers.get(filter);
    if (!sampler) {
      sampler = this.#device.createSampler({ magFilter: filter, minFilter: filter });
      this.#samplers.set(filter, sampler);
    }
    return sampler;
  }

  #pipeline(format: GPUTextureFormat): GPURenderPipeline {
    let pipeline = this.#pipelines.get(format);
    if (!pipeline) {
      pipeline = this.#device.createRenderPipeline({
        label: `scaled-blit-${format}`,
        layout: 'auto',
        vertex: { module: this.#module, entryPoint: 'vs' },
        fragment: { module: this.#module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      this.#pipelines.set(format, pipeline);
    }
    return pipeline;
  }
}

const integerAsFloatWgsl = (scalar: 'u32' | 'i32'): string => /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<${scalar}>;
${FULLSCREEN_VS}
@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return bitcast<vec4f>(textureLoad(src, vec2i(pos.xy), 0));
}
`;

function floatFormatFor(format: GPUTextureFormat): GPUTextureFormat {
  if (format.startsWith('rgb')) return 'rgba32float';
  if (format.startsWith('rg')) return 'rg32float';
  return 'r32float';
}

/**
 * Maxwell shaders do not declare whether a texture holds integers, so ours always read floats.
 * This keeps the integer bits of a texture in a float copy such a shader can bind.
 */
export class IntegerTextureResolver {
  #device: GPUDevice;
  #pipelines = new Map<string, GPURenderPipeline>();

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  static handles(texture: GPUTexture): boolean {
    return isIntegerFormat(texture.format) && texture.dimension === '2d' && texture.sampleCount === 1;
  }

  createTarget(texture: GPUTexture): GPUTexture {
    return this.#device.createTexture({
      label: `${texture.label}-as-float`,
      size: {
        width: texture.width,
        height: texture.height,
        depthOrArrayLayers: texture.depthOrArrayLayers,
      },
      format: floatFormatFor(texture.format),
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  }

  resolve(encoder: GPUCommandEncoder, src: GPUTexture, dst: GPUTexture): void {
    const pipeline = this.#pipeline(src.format.endsWith('uint') ? 'u32' : 'i32', dst.format);
    for (let layer = 0; layer < src.depthOrArrayLayers; layer += 1) {
      const pass = encoder.beginRenderPass({
        label: 'integer-as-float',
        colorAttachments: [
          { view: layerView({ texture: dst, mip: 0, layer }), loadOp: 'clear', storeOp: 'store' },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(
        0,
        this.#device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: layerView({ texture: src, mip: 0, layer }) }],
        }),
      );
      pass.draw(3);
      pass.end();
    }
  }

  #pipeline(scalar: 'u32' | 'i32', format: GPUTextureFormat): GPURenderPipeline {
    const key = `${scalar}:${format}`;
    let pipeline = this.#pipelines.get(key);
    if (!pipeline) {
      const module = this.#device.createShaderModule({
        label: `integer-as-float-${scalar}`,
        code: integerAsFloatWgsl(scalar),
      });
      pipeline = this.#device.createRenderPipeline({
        label: `integer-as-float-${key}`,
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      this.#pipelines.set(key, pipeline);
    }
    return pipeline;
  }
}
