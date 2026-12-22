// Results of converting guest vertex streams into WebGPU-legal layouts, kept while their source
// bytes are unchanged. Static meshes would otherwise pay a compute dispatch, and a split of the
// active render pass, on every draw.

export interface VertexRepackSource {
  poolUid: number;
  start: number;
  end: number;
}

interface VertexRepackEntry {
  key: string;
  buffer: GPUBuffer | null;
  bytes: number;
  valid: boolean;
  sources: readonly VertexRepackSource[];
}

export class VertexRepackCache {
  #entries = new Map<string, VertexRepackEntry>();
  #byPool = new Map<number, VertexRepackEntry[]>();
  #maxBytes: number;
  #maxEntries: number;
  #bytes = 0;
  #retire: (buffer: GPUBuffer) => void;

  /** Evicted buffers go to `retire`, which must keep them alive until recorded work is submitted. */
  constructor(retire: (buffer: GPUBuffer) => void, maxBytes = 128 * 1024 * 1024, maxEntries = 4096) {
    this.#retire = retire;
    this.#maxBytes = maxBytes;
    this.#maxEntries = maxEntries;
  }

  get byteSize(): number {
    return this.#bytes;
  }

  get size(): number {
    return this.#entries.size;
  }

  /** The converted buffer for `key`, or null when it has to be (re)generated. */
  lookup(key: string): GPUBuffer | null {
    const entry = this.#entries.get(key);
    if (!entry || !entry.valid) return null;
    // Re-insertion keeps the map in least-recently-used order.
    this.#entries.delete(key);
    this.#entries.set(key, entry);
    return entry.buffer;
  }

  /**
   * Buffer the caller must fill now for `key`, or null when the key is new. Streams that move every
   * frame never repeat a key, so a buffer is only spent from the second request on.
   */
  prepare(
    key: string,
    bytes: number,
    sources: readonly VertexRepackSource[],
    allocate: (bytes: number) => GPUBuffer,
  ): GPUBuffer | null {
    const entry = this.#entries.get(key);
    if (!entry) {
      this.#insert({ key, buffer: null, bytes: 0, valid: false, sources });
      return null;
    }
    if (!entry.buffer) {
      if (bytes > this.#maxBytes) return null;
      this.#entries.delete(key);
      while (this.#bytes + bytes > this.#maxBytes && this.#evictOldest()) {
        // Evicting until the new buffer fits.
      }
      this.#entries.set(key, entry);
      entry.buffer = allocate(bytes);
      entry.bytes = bytes;
      this.#bytes += bytes;
    }
    entry.valid = true;
    return entry.buffer;
  }

  /** Marks every result read from [start, end) of the pool as stale. */
  invalidateRange(poolUid: number, start: number, end: number): void {
    const list = this.#byPool.get(poolUid);
    if (!list) return;
    for (let i = 0; i < list.length; i += 1) {
      const entry = list[i]!;
      if (!entry.valid) continue;
      const sources = entry.sources;
      for (let s = 0; s < sources.length; s += 1) {
        const src = sources[s]!;
        if (src.poolUid === poolUid && start < src.end && src.start < end) {
          entry.valid = false;
          break;
        }
      }
    }
  }

  markStale(key: string): void {
    const entry = this.#entries.get(key);
    if (entry) entry.valid = false;
  }

  dropPool(poolUid: number): void {
    const list = this.#byPool.get(poolUid);
    if (!list) return;
    for (const entry of list.slice()) this.#remove(entry);
  }

  clear(): void {
    for (const entry of this.#entries.values()) {
      if (entry.buffer) this.#retire(entry.buffer);
    }
    this.#entries.clear();
    this.#byPool.clear();
    this.#bytes = 0;
  }

  #insert(entry: VertexRepackEntry): void {
    if (this.#entries.size >= this.#maxEntries) this.#evictOldest();
    this.#entries.set(entry.key, entry);
    for (const src of entry.sources) {
      const list = this.#byPool.get(src.poolUid);
      if (!list) this.#byPool.set(src.poolUid, [entry]);
      else if (!list.includes(entry)) list.push(entry);
    }
  }

  #evictOldest(): boolean {
    for (const entry of this.#entries.values()) {
      this.#remove(entry);
      return true;
    }
    return false;
  }

  #remove(entry: VertexRepackEntry): void {
    this.#entries.delete(entry.key);
    for (const src of entry.sources) {
      const list = this.#byPool.get(src.poolUid);
      const at = list ? list.indexOf(entry) : -1;
      if (at >= 0) list!.splice(at, 1);
      if (list && list.length === 0) this.#byPool.delete(src.poolUid);
    }
    if (entry.buffer) {
      this.#bytes -= entry.bytes;
      this.#retire(entry.buffer);
    }
  }
}
