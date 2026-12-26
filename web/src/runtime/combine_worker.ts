/// <reference lib="webworker" />
// Combines a game with its update off the main thread, straight from and to the disk.

export interface CombineRequest {
  readonly base: File;
  readonly update: File | null;
  readonly prodKeys: string;
  readonly titleKeys: string;
  /** The file the user picked. Without one, the result goes to private browser storage first. */
  readonly target: FileSystemFileHandle | null;
  readonly fallbackName: string;
}

export type CombineReply =
  | { readonly type: 'progress'; readonly done: number; readonly total: number }
  | { readonly type: 'done'; readonly size: number; readonly file: File | null }
  | { readonly type: 'cancelled' }
  | { readonly type: 'error'; readonly message: string; readonly outOfSpace: boolean };

type ReadRange = (start: number, end: number) => Uint8Array;

interface PackageJob {
  addProdKeys(text: string): void;
  addTitleKeys(text: string): void;
  begin(readBase: ReadRange, baseSize: number, readUpdate: ReadRange | null, updateSize: number): boolean;
  step(): boolean;
  error(): string;
  processedBytes(): number;
  totalBytes(): number;
  outputBytes(): number;
  delete(): void;
}

interface PackageModule {
  PackageJob: new (write: (offset: number, bytes: Uint8Array) => void) => PackageJob;
}

interface Output {
  write(offset: number, bytes: Uint8Array): void;
  /** Resolves once everything written so far is stored. */
  flush(): Promise<void>;
  finish(): Promise<File | null>;
  discard(): Promise<void>;
}

const scope = self as unknown as DedicatedWorkerGlobalScope;
let cancelled = false;

function reply(message: CombineReply): void {
  scope.postMessage(message);
}

async function openPickedFile(handle: FileSystemFileHandle): Promise<Output> {
  const stream = await handle.createWritable();
  let pending: Promise<void>[] = [];
  return {
    write(position, bytes) {
      // The bytes live in WASM memory that is reused right after this call
      pending.push(stream.write({ type: 'write', position, data: bytes.slice() }));
    },
    async flush() {
      const writes = pending;
      pending = [];
      await Promise.all(writes);
    },
    async finish() {
      await stream.close();
      return null;
    },
    discard: () => stream.abort(),
  };
}

async function openPrivateFile(name: string): Promise<Output> {
  const root = await navigator.storage.getDirectory();
  const handle = await root.getFileHandle(name, { create: true });
  const access = await handle.createSyncAccessHandle();
  access.truncate(0);
  return {
    write(at, bytes) {
      if (access.write(bytes, { at }) !== bytes.byteLength) {
        throw new DOMException('Not enough space', 'QuotaExceededError');
      }
    },
    // Lets a cancel message in between two steps
    flush: () => new Promise((resolve) => setTimeout(resolve)),
    async finish() {
      access.flush();
      access.close();
      return handle.getFile();
    },
    async discard() {
      access.close();
      await root.removeEntry(name);
    },
  };
}

function rangeReader(file: File): ReadRange {
  const reader = new FileReaderSync();
  return (start, end) => new Uint8Array(reader.readAsArrayBuffer(file.slice(start, end)));
}

async function loadModule(): Promise<PackageModule> {
  const url = new URL('/wasm/wasmnx_package.mjs', scope.location.origin).href;
  const { default: create } = (await import(/* @vite-ignore */ url)) as {
    default: () => Promise<PackageModule>;
  };
  return create();
}

async function combine(request: CombineRequest): Promise<void> {
  const { base, update } = request;
  const module = await loadModule();
  const output = request.target
    ? await openPickedFile(request.target)
    : await openPrivateFile(request.fallbackName);

  let job: PackageJob | null = null;
  try {
    job = new module.PackageJob((offset, bytes) => output.write(offset, bytes));
    job.addProdKeys(request.prodKeys);
    job.addTitleKeys(request.titleKeys);
    let more = job.begin(rangeReader(base), base.size, update && rangeReader(update), update?.size ?? 0);
    while (more && !cancelled) {
      more = job.step();
      await output.flush();
      reply({ type: 'progress', done: job.processedBytes(), total: job.totalBytes() });
    }
    if (cancelled) {
      await output.discard();
      reply({ type: 'cancelled' });
      return;
    }
    if (job.error()) throw new Error(job.error());
    const size = job.outputBytes();
    reply({ type: 'done', size, file: await output.finish() });
  } catch (error) {
    await output.discard().catch(() => undefined);
    throw error;
  } finally {
    job?.delete();
  }
}

scope.onmessage = ({ data }: MessageEvent<CombineRequest | 'cancel'>) => {
  if (data === 'cancel') {
    cancelled = true;
    return;
  }
  combine(data).catch((error: unknown) => {
    reply({
      type: 'error',
      message: error instanceof Error ? error.message : String(error),
      outOfSpace: error instanceof DOMException && error.name === 'QuotaExceededError',
    });
  });
};
