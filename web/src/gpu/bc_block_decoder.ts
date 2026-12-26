import { GpuFormat } from './gpu_cmd_types.ts';

const BLOCK_KINDS: Partial<Record<GpuFormat, 1 | 2 | 3 | 4 | 5>> = {
  [GpuFormat.BC1RgbaUnorm]: 1,
  [GpuFormat.BC1RgbaSrgb]: 1,
  [GpuFormat.BC2RgbaUnorm]: 2,
  [GpuFormat.BC2RgbaSrgb]: 2,
  [GpuFormat.BC3RgbaUnorm]: 3,
  [GpuFormat.BC3RgbaSrgb]: 3,
  [GpuFormat.BC4RUnorm]: 4,
  [GpuFormat.BC5RGUnorm]: 5,
};

const BLOCK_DECODE_WGSL = /* wgsl */ `
override KIND: u32 = 1u;
override SRGB: bool = false;
override SR: u32 = 2u;
override SG: u32 = 3u;
override SB: u32 = 4u;
override SA: u32 = 5u;

@group(0) @binding(0) var<storage, read> blocks: array<u32>;
@group(0) @binding(1) var<uniform> rowWords: vec4u;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn rgb565(c: u32) -> vec3f {
  return vec3f(f32(c >> 11u) / 31.0, f32((c >> 5u) & 63u) / 63.0, f32(c & 31u) / 31.0);
}

fn color(at: u32, texel: u32, opaque: bool) -> vec4f {
  let c0 = blocks[at] & 0xffffu;
  let c1 = blocks[at] >> 16u;
  let a = rgb565(c0);
  let b = rgb565(c1);
  let index = (blocks[at + 1u] >> (texel * 2u)) & 3u;
  if (index == 0u) { return vec4f(a, 1.0); }
  if (index == 1u) { return vec4f(b, 1.0); }
  if (opaque || c0 > c1) {
    return vec4f(mix(a, b, f32(index - 1u) / 3.0), 1.0);
  }
  if (index == 2u) { return vec4f((a + b) * 0.5, 1.0); }
  return vec4f(0.0);
}

fn channel(at: u32, texel: u32) -> f32 {
  let r0 = blocks[at] & 0xffu;
  let r1 = (blocks[at] >> 8u) & 0xffu;
  let bit = 16u + texel * 3u;
  var index = blocks[at + bit / 32u] >> (bit % 32u);
  if (bit % 32u == 31u || bit % 32u == 30u) {
    index |= blocks[at + 1u] << (32u - bit % 32u);
  }
  index &= 7u;
  let a = f32(r0) / 255.0;
  let b = f32(r1) / 255.0;
  if (index == 0u) { return a; }
  if (index == 1u) { return b; }
  if (r0 > r1) { return mix(a, b, f32(index - 1u) / 7.0); }
  if (index == 6u) { return 0.0; }
  if (index == 7u) { return 1.0; }
  return mix(a, b, f32(index - 1u) / 5.0);
}

fn toLinear(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2u(pos.xy);
  let texel = (p.y & 3u) * 4u + (p.x & 3u);
  let at = (p.y / 4u) * rowWords.x + (p.x / 4u) * select(4u, 2u, KIND == 1u || KIND == 4u);
  var c = vec4f(0.0, 0.0, 0.0, 1.0);
  if (KIND == 1u) {
    c = color(at, texel, false);
  } else if (KIND == 2u) {
    let bits = (blocks[at + texel / 8u] >> ((texel % 8u) * 4u)) & 15u;
    c = vec4f(color(at + 2u, texel, true).rgb, f32(bits) / 15.0);
  } else if (KIND == 3u) {
    c = vec4f(color(at + 2u, texel, true).rgb, channel(at, texel));
  } else {
    c.r = channel(at, texel);
    if (KIND == 5u) { c.g = channel(at + 2u, texel); }
  }
  if (SRGB) { c = vec4f(toLinear(c.rgb), c.a); }
  var codes = array<f32, 6>(0.0, 1.0, c.r, c.g, c.b, c.a);
  return vec4f(codes[SR], codes[SG], codes[SB], codes[SA]);
}
`;

export interface BlockDecodeTarget {
  texture: GPUTexture;
  mip: number;
  layer: number;
}

/** Decodes BC1 to BC5 blocks that a game rendered, for GPUs that can't read BC. */
export class BcBlockDecoder {
  #device: GPUDevice;
  #module: GPUShaderModule;
  #pipelines = new Map<string, GPURenderPipeline>();
  #params = new Map<number, GPUBuffer>();

  constructor(device: GPUDevice) {
    this.#device = device;
    this.#module = device.createShaderModule({ label: 'bc-block-decode', code: BLOCK_DECODE_WGSL });
  }

  static supports(format: GpuFormat): boolean {
    return BLOCK_KINDS[format] !== undefined;
  }

  decode(
    encoder: GPUCommandEncoder,
    blocks: GPUBuffer,
    bytesPerRow: number,
    source: GpuFormat,
    target: BlockDecodeTarget,
    swizzle: readonly [number, number, number, number] | null,
  ): void {
    const { texture, mip, layer } = target;
    const pipeline = this.#pipeline(source, texture.format, swizzle ?? [2, 3, 4, 5]);
    const pass = encoder.beginRenderPass({
      label: 'bc-block-decode',
      colorAttachments: [
        {
          view: texture.createView({
            dimension: '2d',
            baseMipLevel: mip,
            mipLevelCount: 1,
            baseArrayLayer: layer,
            arrayLayerCount: 1,
          }),
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.#device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blocks } },
          { binding: 1, resource: { buffer: this.#rowParams(bytesPerRow / 4) } },
        ],
      }),
    );
    pass.draw(3);
    pass.end();
  }

  #rowParams(rowWords: number): GPUBuffer {
    let buffer = this.#params.get(rowWords);
    if (!buffer) {
      buffer = this.#device.createBuffer({
        label: 'bc-block-decode-params',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.#device.queue.writeBuffer(buffer, 0, new Uint32Array([rowWords, 0, 0, 0]));
      this.#params.set(rowWords, buffer);
    }
    return buffer;
  }

  #pipeline(
    source: GpuFormat,
    format: GPUTextureFormat,
    [r, g, b, a]: readonly [number, number, number, number],
  ): GPURenderPipeline {
    const key = `${source}:${format}:${r}${g}${b}${a}`;
    let pipeline = this.#pipelines.get(key);
    if (!pipeline) {
      const constants: Record<string, number> = {
        KIND: BLOCK_KINDS[source] ?? 1,
        SRGB: format.endsWith('-srgb') ? 1 : 0,
        SR: r,
        SG: g,
        SB: b,
        SA: a,
      };
      pipeline = this.#device.createRenderPipeline({
        label: `bc-block-decode-${key}`,
        layout: 'auto',
        vertex: { module: this.#module, entryPoint: 'vs' },
        fragment: { module: this.#module, entryPoint: 'fs', constants, targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      this.#pipelines.set(key, pipeline);
    }
    return pipeline;
  }
}
