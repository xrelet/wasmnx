/** Dev server only: what one frame draws, what is skipped, and what its textures hold afterwards. */

export const TRACE_THUMB_WIDTH = 96;
export const TRACE_THUMB_HEIGHT = 54;
const BYTES_PER_ROW = TRACE_THUMB_WIDTH * 8;
const THUMB_BYTES = BYTES_PER_ROW * TRACE_THUMB_HEIGHT;
const MAX_EVENTS = 20_000;
const MAX_TEXTURES = 160;

export interface TracedTexture {
  id: number;
  texture: GPUTexture;
  info: string;
}

export interface FrameTraceResult {
  events: string[];
  textures: { id: number; info: string; error: string | null }[];
  /** One RGBA16F picture of 96x54 per texture, in the same order. */
  pictures: Uint8Array;
}

type SampleKind = 'f32' | 'u32' | 'i32' | 'depth';

function sampleKind(format: GPUTextureFormat): SampleKind {
  if (format.startsWith('depth') || format === 'stencil8') return 'depth';
  if (format.endsWith('uint')) return 'u32';
  if (format.endsWith('sint')) return 'i32';
  return 'f32';
}

function pictureShader(kind: SampleKind): string {
  const type = kind === 'depth' ? 'texture_depth_2d' : `texture_2d<${kind}>`;
  const load = 'textureLoad(source, vec2<i32>(position.xy / size * vec2<f32>(textureDimensions(source))), 0)';
  return `
@group(0) @binding(0) var source: ${type};
const size = vec2<f32>(${TRACE_THUMB_WIDTH}.0, ${TRACE_THUMB_HEIGHT}.0);

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(${load});
}
`;
}

export class FrameTrace {
  /** The first present starts the frame, the second ends it. */
  recording = false;
  finished = false;
  readonly #events: string[] = [];
  readonly #textures = new Map<GPUTexture, TracedTexture>();
  readonly #done: (result: FrameTraceResult) => void;

  constructor(done: (result: FrameTraceResult) => void) {
    this.#done = done;
  }

  event(text: string): void {
    if (this.#events.length < MAX_EVENTS) this.#events.push(text);
  }

  touch(entry: TracedTexture): void {
    if (this.#textures.size < MAX_TEXTURES) this.#textures.set(entry.texture, entry);
  }

  /** Call once the frame's commands are submitted. */
  async collect(device: GPUDevice): Promise<void> {
    const entries = [...this.#textures.values()];
    const pictures = new Uint8Array(entries.length * THUMB_BYTES);
    const pipelines = new Map<SampleKind, GPURenderPipeline>();
    const reads = entries.map((entry, index) => this.#read(device, entry, pipelines, pictures.subarray(index * THUMB_BYTES, (index + 1) * THUMB_BYTES)));
    const errors = await Promise.all(reads);
    this.#done({
      events: this.#events,
      textures: entries.map(({ id, info }, index) => ({ id, info, error: errors[index] ?? null })),
      pictures,
    });
  }

  async #read(
    device: GPUDevice,
    entry: TracedTexture,
    pipelines: Map<SampleKind, GPURenderPipeline>,
    out: Uint8Array,
  ): Promise<string | null> {
    if (entry.texture.dimension !== '2d') return 'not a 2D texture';
    device.pushErrorScope('validation');
    const kind = sampleKind(entry.texture.format);
    let pipeline = pipelines.get(kind);
    if (!pipeline) {
      const module = device.createShaderModule({ label: 'wasmnx-trace', code: pictureShader(kind) });
      pipeline = device.createRenderPipeline({
        label: 'wasmnx-trace',
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
      });
      pipelines.set(kind, pipeline);
    }
    const target = device.createTexture({
      label: 'wasmnx-trace',
      size: [TRACE_THUMB_WIDTH, TRACE_THUMB_HEIGHT],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const buffer = device.createBuffer({
      label: 'wasmnx-trace',
      size: THUMB_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const source = entry.texture.createView({
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
      aspect: kind === 'depth' ? 'depth-only' : 'all',
    });
    const encoder = device.createCommandEncoder({ label: 'wasmnx-trace' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: source }] }),
    );
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: BYTES_PER_ROW }, [
      TRACE_THUMB_WIDTH,
      TRACE_THUMB_HEIGHT,
    ]);
    device.queue.submit([encoder.finish()]);
    const scope = device.popErrorScope();
    try {
      const error = await scope;
      if (error) return error.message;
      await buffer.mapAsync(GPUMapMode.READ);
      out.set(new Uint8Array(buffer.getMappedRange()));
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : String(err);
    } finally {
      target.destroy();
      buffer.destroy();
    }
  }
}
