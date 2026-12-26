// Per-game files that grow while the game runs. Each is a list of gzip chunks, and the first chunk
// names the version that wrote it.

const OPFS_DIR_NAME = 'wasmnx-shaders-v1';

export type ShaderCacheKind = 'wgsl' | 'pipelines';

async function pipe(bytes: Uint8Array, transform: GenericTransformStream): Promise<Uint8Array> {
  const stream = new Blob([bytes as Uint8Array<ArrayBuffer>]).stream().pipeThrough(transform);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export async function packChunk(bytes: Uint8Array): Promise<Uint8Array> {
  const packed = await pipe(bytes, new CompressionStream('gzip'));
  const out = new Uint8Array(4 + packed.byteLength);
  new DataView(out.buffer).setUint32(0, packed.byteLength, true);
  out.set(packed, 4);
  return out;
}

/** The compressed chunks of a file. */
export function splitChunks(file: Uint8Array): Uint8Array[] {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  const packed: Uint8Array[] = [];
  for (let pos = 0; pos < file.byteLength; ) {
    const size = view.getUint32(pos, true);
    if (pos + 4 + size > file.byteLength) throw new Error('Truncated shader cache');
    packed.push(file.subarray(pos + 4, pos + 4 + size));
    pos += 4 + size;
  }
  return packed;
}

export const unpackChunk = (chunk: Uint8Array): Promise<Uint8Array> =>
  pipe(chunk, new DecompressionStream('gzip'));

export function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0));
  let pos = 0;
  for (const part of parts) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  return out;
}

export class ShaderCacheStore {
  #dir: Promise<FileSystemDirectoryHandle | null> | null = null;
  #queue: Promise<unknown> = Promise.resolve();

  /**
   * Passes the stored parts on one by one, since all of them together can take a lot of memory.
   * There are none when another version wrote the file.
   */
  async read(
    titleId: string,
    kind: ShaderCacheKind,
    version: string,
    onPart: (part: Uint8Array) => void,
  ): Promise<void> {
    await this.#enqueue(async (dir) => {
      const name = `${titleId}.${kind}`;
      try {
        const file = await (await dir.getFileHandle(name)).getFile();
        const [header, ...parts] = splitChunks(new Uint8Array(await file.arrayBuffer()));
        if (header && new TextDecoder().decode(await unpackChunk(header)) === version) {
          for (const part of parts) onPart(await unpackChunk(part));
          return null;
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'NotFoundError') return null;
      }
      await dir.removeEntry(name).catch(() => undefined);
      return null;
    });
  }

  /** Adds to a file that `read` has already checked. */
  async append(
    titleId: string,
    kind: ShaderCacheKind,
    version: string,
    parts: readonly Uint8Array[],
  ): Promise<void> {
    await this.#enqueue(async (dir) => {
      const handle = await dir.getFileHandle(`${titleId}.${kind}`, { create: true });
      const { size } = await handle.getFile();
      const chunks: Uint8Array[] = [];
      if (size === 0) chunks.push(await packChunk(new TextEncoder().encode(version)));
      for (const part of parts) chunks.push(await packChunk(part));
      const stream = await handle.createWritable({ keepExistingData: true });
      await stream.write({
        type: 'write',
        position: size,
        data: concatBytes(chunks) as Uint8Array<ArrayBuffer>,
      });
      await stream.close();
      return null;
    });
  }

  async clear(): Promise<void> {
    await this.#enqueue(async () => {
      this.#dir = null;
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(OPFS_DIR_NAME, { recursive: true }).catch(() => undefined);
      return null;
    });
  }

  /** Runs one file operation at a time. Without private storage there is no cache. */
  #enqueue<T>(work: (dir: FileSystemDirectoryHandle) => Promise<T | null>): Promise<T | null> {
    const run = this.#queue.then(async () => {
      this.#dir ??= this.#open();
      const dir = await this.#dir;
      return dir ? work(dir) : null;
    });
    this.#queue = run.catch(() => undefined);
    return run;
  }

  async #open(): Promise<FileSystemDirectoryHandle | null> {
    try {
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(OPFS_DIR_NAME, { create: true });
    } catch {
      return null;
    }
  }
}
