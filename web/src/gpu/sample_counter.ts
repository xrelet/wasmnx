/** The number of samples that passed since the last reset, on its way to guest memory. */
export interface SampleReport {
  /** Guest GPU address. */
  address: bigint;
  samples: bigint;
  seq: number;
}

export type SampleReportCallback = (slotId: string, reports: SampleReport[]) => void;

interface QueuedReport {
  address: bigint;
  estimate: bigint;
  seq: number;
}

// What happened to the count, in order. Values from 0 up are queries to add.
const RESET = -1;
const UNCOUNTED_DRAW = -2;
type CounterEvent = number | QueuedReport;

const QUERY_COUNT = 4096;
const QUERY_BYTES = 8;
// Enough for every pass that can start before the next chance to flush
const SPARE_QUERIES = 256;

/** Counts the samples guest draws pass, with occlusion queries that are read back after each submit. */
export class SampleCounter {
  readonly querySet: GPUQuerySet;
  #device: GPUDevice;
  #exact: Promise<boolean>;
  #deliver: (reports: SampleReport[]) => void;
  #resolved: GPUBuffer;
  #freeReadbacks: GPUBuffer[] = [];
  #readback: GPUBuffer | null = null;
  #events: CounterEvent[] = [];
  #used = 0;
  #queryOpen = false;
  #counting = false;
  #keepsCounting = false;
  #total = 0n;
  #uncounted = false;
  #settled: Promise<void> = Promise.resolve();
  #destroyed = false;

  constructor(device: GPUDevice, exact: Promise<boolean>, deliver: (reports: SampleReport[]) => void) {
    this.#device = device;
    this.#exact = exact;
    this.#deliver = deliver;
    this.querySet = device.createQuerySet({ type: 'occlusion', count: QUERY_COUNT });
    this.#resolved = device.createBuffer({
      label: 'sample-counts',
      size: QUERY_COUNT * QUERY_BYTES,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
  }

  get counting(): boolean {
    return this.#counting;
  }

  get nearlyFull(): boolean {
    return this.#used > QUERY_COUNT - SPARE_QUERIES;
  }

  reset(pass: GPURenderPassEncoder | null): void {
    this.pause(pass);
    this.#events.push(RESET);
    this.#counting = true;
  }

  report(pass: GPURenderPassEncoder | null, address: bigint, estimate: bigint, seq: number): void {
    this.pause(pass);
    // Without a reset in between, the next report includes what this one counted
    if (!this.#counting) this.#keepsCounting = true;
    this.#events.push({ address, estimate, seq });
    this.#counting = this.#keepsCounting;
  }

  /** Call right before a guest draw. */
  countDraw(pass: GPURenderPassEncoder): void {
    if (!this.#counting || this.#queryOpen) return;
    if (this.#used >= QUERY_COUNT) {
      this.skipDraw();
      return;
    }
    pass.beginOcclusionQuery(this.#used);
    this.#events.push(this.#used);
    this.#used += 1;
    this.#queryOpen = true;
  }

  /** A guest draw that belongs to the count but could not be drawn. */
  skipDraw(): void {
    if (this.#counting) this.#events.push(UNCOUNTED_DRAW);
  }

  /** Leaves out what is drawn until the next `countDraw`. Also has to run before the pass ends. */
  pause(pass: GPURenderPassEncoder | null): void {
    if (this.#queryOpen) pass?.endOcclusionQuery();
    this.#queryOpen = false;
  }

  /** Records the copy of the finished queries. Returns whether the encoder got any commands. */
  resolve(encoder: GPUCommandEncoder): boolean {
    if (this.#used === 0) return false;
    const bytes = this.#used * QUERY_BYTES;
    this.#readback =
      this.#freeReadbacks.pop() ??
      this.#device.createBuffer({
        label: 'sample-counts-readback',
        size: QUERY_COUNT * QUERY_BYTES,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    encoder.resolveQuerySet(this.querySet, 0, this.#used, this.#resolved, 0);
    encoder.copyBufferToBuffer(this.#resolved, 0, this.#readback, 0, bytes);
    return true;
  }

  /** Starts reading the queries back once the encoder is submitted, or was dropped. */
  submitted(): void {
    const events = this.#events;
    const readback = this.#readback;
    const bytes = this.#used * QUERY_BYTES;
    this.#queryOpen = false;
    this.#used = 0;
    this.#readback = null;
    if (events.length === 0) return;
    this.#events = [];
    const mapped = readback
      ? readback.mapAsync(GPUMapMode.READ, 0, bytes).then(
          () => true,
          () => false,
        )
      : Promise.resolve(false);
    this.#settled = this.#settled.then(async () => {
      const [exact, ok] = await Promise.all([this.#exact, mapped]);
      const counts = readback && ok ? new BigUint64Array(readback.getMappedRange(0, bytes)) : null;
      const reports = this.#evaluate(events, counts, exact);
      if (readback && ok) {
        readback.unmap();
        if (this.#destroyed) readback.destroy();
        else this.#freeReadbacks.push(readback);
      }
      if (!this.#destroyed && reports.length > 0) this.#deliver(reports);
    });
  }

  /** Resolves once every report so far has been delivered. */
  settled(): Promise<void> {
    return this.#settled;
  }

  destroy(): void {
    this.#destroyed = true;
    this.querySet.destroy();
    this.#resolved.destroy();
    for (const buffer of this.#freeReadbacks) buffer.destroy();
    this.#freeReadbacks = [];
  }

  #evaluate(events: CounterEvent[], counts: BigUint64Array | null, exact: boolean): SampleReport[] {
    const reports: SampleReport[] = [];
    for (const event of events) {
      if (typeof event !== 'number') {
        reports.push({ address: event.address, samples: this.#samplesFor(event, exact), seq: event.seq });
      } else if (event === RESET) {
        this.#total = 0n;
        this.#uncounted = false;
      } else if (event === UNCOUNTED_DRAW || !counts) {
        this.#uncounted = true;
      } else {
        this.#total += counts[event] ?? 0n;
      }
    }
    return reports;
  }

  #samplesFor(report: QueuedReport, exact: boolean): bigint {
    // Games take zero for an object that is hidden
    if (this.#uncounted) return report.estimate;
    if (exact || this.#total === 0n) return this.#total;
    return report.estimate;
  }
}

/** Whether occlusion queries give a count here. Some systems only tell zero from more than zero. */
export async function countsSamplesExactly(device: GPUDevice): Promise<boolean> {
  const width = 37;
  const height = 29;
  const module = device.createShaderModule({
    label: 'sample-count-probe',
    code: `@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`,
  });
  const texture = device.createTexture({
    size: [64, 64],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const querySet = device.createQuerySet({ type: 'occlusion', count: 1 });
  const resolved = device.createBuffer({
    size: QUERY_BYTES,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: QUERY_BYTES,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'sample-count-probe' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: texture.createView(), loadOp: 'clear', storeOp: 'discard' }],
      occlusionQuerySet: querySet,
    });
    pass.setPipeline(
      device.createRenderPipeline({
        layout: 'auto',
        vertex: { module },
        fragment: { module, targets: [{ format: 'rgba8unorm' }] },
      }),
    );
    pass.setScissorRect(0, 0, width, height);
    pass.beginOcclusionQuery(0);
    pass.draw(3);
    pass.endOcclusionQuery();
    pass.end();
    encoder.resolveQuerySet(querySet, 0, 1, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, readback, 0, QUERY_BYTES);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new BigUint64Array(readback.getMappedRange())[0] === BigInt(width * height);
  } catch {
    return false;
  } finally {
    texture.destroy();
    querySet.destroy();
    resolved.destroy();
    readback.destroy();
  }
}
