/** What a game drew into a texture that it reads with the CPU. */
export interface TargetPixels {
  seq: number;
  /** Rows without padding, or null if the texture could not be read. */
  pixels: Uint8Array | null;
}

export type TargetPixelsCallback = (slotId: string, target: TargetPixels) => void;

export interface TargetReadSource {
  texture: GPUTexture;
  width: number;
  height: number;
  bytesPerPixel: number;
}

interface PendingRead {
  seq: number;
  buffer: GPUBuffer;
  rowBytes: number;
  height: number;
}

const ROW_ALIGNMENT = 256;
const alignRow = (bytes: number): number => Math.ceil(bytes / ROW_ALIGNMENT) * ROW_ALIGNMENT;

/** Copies small render targets to the CPU without holding up the frame, and hands them over in order. */
export class TargetReader {
  #device: GPUDevice;
  #deliver: (target: TargetPixels) => void;
  #recorded: PendingRead[] = [];
  #freeBuffers: GPUBuffer[] = [];
  #settled: Promise<void> = Promise.resolve();
  #destroyed = false;

  constructor(device: GPUDevice, deliver: (target: TargetPixels) => void) {
    this.#device = device;
    this.#deliver = deliver;
  }

  /** Records the copy. No render pass may be open on the encoder. */
  read(encoder: GPUCommandEncoder, source: TargetReadSource, seq: number): void {
    const { texture, width, height, bytesPerPixel } = source;
    const rowBytes = width * bytesPerPixel;
    const buffer = this.#takeBuffer(alignRow(rowBytes) * height);
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: alignRow(rowBytes) }, [width, height]);
    this.#recorded.push({ seq, buffer, rowBytes, height });
  }

  /** Answers a read that is not possible, so that nothing waits for it. */
  skip(seq: number): void {
    this.#settled = this.#settled.then(() => this.#handOver({ seq, pixels: null }));
  }

  /** Starts mapping the copies once the encoder is submitted. */
  submitted(): void {
    if (this.#recorded.length === 0) return;
    const reads = this.#recorded.map((read) => ({
      read,
      mapped: read.buffer.mapAsync(GPUMapMode.READ).then(
        () => true,
        () => false,
      ),
    }));
    this.#recorded = [];
    this.#settled = this.#settled.then(async () => {
      for (const { read, mapped } of reads) {
        const pixels = (await mapped) ? this.#unpack(read) : null;
        this.#recycle(read.buffer, pixels !== null);
        this.#handOver({ seq: read.seq, pixels });
      }
    });
  }

  /** Answers the reads of an encoder that was thrown away. */
  dropped(): void {
    for (const { seq, buffer } of this.#recorded) {
      buffer.destroy();
      this.skip(seq);
    }
    this.#recorded = [];
  }

  /** Resolves once every read so far has been handed over. */
  settled(): Promise<void> {
    return this.#settled;
  }

  destroy(): void {
    this.#destroyed = true;
    for (const buffer of this.#freeBuffers) buffer.destroy();
    for (const { buffer } of this.#recorded) buffer.destroy();
    this.#freeBuffers = [];
    this.#recorded = [];
  }

  #takeBuffer(size: number): GPUBuffer {
    const index = this.#freeBuffers.findIndex((buffer) => buffer.size === size);
    if (index >= 0) return this.#freeBuffers.splice(index, 1)[0]!;
    return this.#device.createBuffer({
      label: 'target-read',
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  #unpack({ buffer, rowBytes, height }: PendingRead): Uint8Array {
    const stride = alignRow(rowBytes);
    const source = new Uint8Array(buffer.getMappedRange());
    const pixels = new Uint8Array(rowBytes * height);
    for (let row = 0; row < height; row += 1) {
      pixels.set(source.subarray(row * stride, row * stride + rowBytes), row * rowBytes);
    }
    buffer.unmap();
    return pixels;
  }

  #recycle(buffer: GPUBuffer, reusable: boolean): void {
    if (reusable && !this.#destroyed) this.#freeBuffers.push(buffer);
    else buffer.destroy();
  }

  #handOver(target: TargetPixels): void {
    if (!this.#destroyed) this.#deliver(target);
  }
}
