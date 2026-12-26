import type { AotCache } from './aot_cache';
import type { BuildCodeRequest, BuildCodeResponse } from './code_builder_worker';
import type { TableSlots } from './code_parts.ts';
import type { CoreCode, CoreCodeModule } from './core_part_loader';
import type { StoredCode } from './stored_code';

const SAVE_INTERVAL_MS = 4000;
/** Parts are merged into a new main module once they take this much, or as much as the main module. */
const MIN_MERGE_BYTES = 8 * 1024 * 1024;

interface LoadedModule {
  stored: StoredCode;
  slots: TableSlots;
  inMain: Uint8Array;
  mainBytes: number;
  partBytes: number;
}

/**
 * The translated code of a running game that stays in storage. Builds the modules with the functions the
 * game uses, and remembers new ones for the next start.
 */
export class GameCode {
  #cache: AotCache;
  #modules: LoadedModule[] = [];
  #useCount = new Int32Array(new SharedArrayBuffer(4));
  #savedUseCount = 0;
  #saving: Promise<void> = Promise.resolve();
  #saveTimer = 0;
  #worker: Worker | null = null;
  #nextRequestId = 1;
  #merging = false;
  #install: ((moduleIndex: number, module: WebAssembly.Module) => Promise<void>) | null = null;

  constructor(cache: AotCache) {
    this.#cache = cache;
  }

  /** Builds the main module for `stored`. */
  async add(stored: StoredCode, slots: TableSlots): Promise<WebAssembly.Module> {
    const inMain = stored.used.slice();
    const { module, byteLength } = await this.#build(stored, slots, inMain);
    this.#modules.push({ stored, slots, inMain, mainBytes: byteLength, partBytes: 0 });
    return module;
  }

  /** What the CPU cores need to load the rest. */
  forCores(loaderUrl: string): CoreCode {
    const modules = this.#modules.map(
      ({ stored, slots, inMain }): CoreCodeModule => ({
        file: stored.file,
        layout: stored.layout,
        addresses: stored.addresses,
        used: stored.used,
        inMain,
        slots,
        tailCall: stored.tailCall,
      }),
    );
    return { loaderUrl, modules, useCount: this.#useCount };
  }

  start(install: (moduleIndex: number, module: WebAssembly.Module) => Promise<void>): void {
    this.#stopWorker();
    this.#install = install;
    this.#saveTimer = setInterval(() => this.#save(), SAVE_INTERVAL_MS) as unknown as number;
  }

  /** A core has loaded a part of `byteLength` bytes. */
  partLoaded(moduleIndex: number, byteLength: number): void {
    const loaded = this.#modules[moduleIndex];
    if (!loaded) return;
    loaded.partBytes += byteLength;
    if (loaded.partBytes >= Math.max(MIN_MERGE_BYTES, loaded.mainBytes)) void this.#merge(moduleIndex, loaded);
  }

  async #merge(moduleIndex: number, loaded: LoadedModule): Promise<void> {
    if (this.#merging || !this.#install) return;
    this.#merging = true;
    try {
      const { module, byteLength } = await this.#build(loaded.stored, loaded.slots, loaded.stored.used.slice());
      loaded.partBytes = 0;
      loaded.mainBytes = byteLength;
      await this.#install?.(moduleIndex, module);
    } catch {
      // The parts keep working. Try again after as many new ones.
      loaded.partBytes = 0;
    } finally {
      this.#merging = false;
      this.#stopWorker();
    }
  }

  #build(
    stored: StoredCode,
    slots: TableSlots,
    used: Uint8Array,
  ): Promise<{ module: WebAssembly.Module; byteLength: number }> {
    this.#worker ??= new Worker(new URL('./code_builder_worker.ts', import.meta.url), { type: 'module' });
    const worker = this.#worker;
    const id = this.#nextRequestId;
    this.#nextRequestId += 1;
    return new Promise((resolve, reject) => {
      const finish = (settle: () => void): void => {
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
        settle();
      };
      const onMessage = ({ data }: MessageEvent<BuildCodeResponse>): void => {
        if (data.id !== id) return;
        const { module, byteLength = 0, error } = data;
        finish(() => (module ? resolve({ module, byteLength }) : reject(new Error(error))));
      };
      const onError = (event: ErrorEvent): void => {
        finish(() => reject(new Error(event.message || 'The code builder failed.')));
      };
      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
      const { file, layout, addresses, tailCall } = stored;
      const request: BuildCodeRequest = { id, code: { file, layout, addresses, tailCall }, used, slots };
      worker.postMessage(request);
    });
  }

  #stopWorker(): void {
    this.#worker?.terminate();
    this.#worker = null;
  }

  #save(): void {
    const count = Atomics.load(this.#useCount, 0);
    if (count === this.#savedUseCount) return;
    this.#savedUseCount = count;
    const files = this.#modules.map(({ stored }) => ({ stored, used: stored.used.slice() as Uint8Array<ArrayBuffer> }));
    this.#saving = this.#saving.then(async () => {
      for (const { stored, used } of files) {
        await this.#cache.writeExtra(stored.moduleId, stored.cacheVersion, 'used', used).catch(() => {});
      }
    });
  }

  stop(): void {
    clearInterval(this.#saveTimer);
    this.#save();
    this.#install = null;
    this.#stopWorker();
  }
}
