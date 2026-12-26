import { canSuspendAcrossTailCalls } from './wasm_feature_probes.ts';

const RECOMPILER_CACHE_VERSION = 'wasmnx-aot-v20';

/** How games are compiled for this browser. Code for another target has its own cache version. */
export interface CodegenTarget {
  tailCallOtherModules: boolean;
  cacheVersion: string;
}

const DEFAULT_TARGET: CodegenTarget = {
  tailCallOtherModules: true,
  cacheVersion: RECOMPILER_CACHE_VERSION,
};

const PLAIN_CALLS_TARGET: CodegenTarget = {
  tailCallOtherModules: false,
  cacheVersion: `${RECOMPILER_CACHE_VERSION}-plain-calls`,
};

let codegenTarget: Promise<CodegenTarget> | null = null;

export function getCodegenTarget(): Promise<CodegenTarget> {
  codegenTarget ??= canSuspendAcrossTailCalls().then((ok) => (ok ? DEFAULT_TARGET : PLAIN_CALLS_TARGET));
  return codegenTarget;
}

export interface AotCacheEntryMeta {
  cacheKey: string;
  buildIdHex: string;
  moduleName: string;
  recompilerVersion: string;
  byteLength: number;
  savedAtIso: string;
  metadataJson?: string;
}

export interface AotCacheLookup {
  wasmBytes: Uint8Array;
  meta: AotCacheEntryMeta;
}

/** `layout` maps the code inside a module, `used` marks the functions that games have called. */
export type AotExtraKind = 'layout' | 'used';

export type AotStorageBackend = 'opfs' | 'indexeddb' | 'memory';

const OPFS_DIR_NAME = 'wasmnx-aot-v2';
const IDB_NAME = 'wasmnx-aot-cache';
const IDB_STORE = 'modules';

function sanitizeHex(hex: string): string {
  return hex.toLowerCase().replace(/[^0-9a-f]/g, '');
}

/** Names one compiled part of a program. The code depends on its load address and on how it was split. */
export function aotModuleId(buildIdHex: string, baseVaddr: string, shardIndex = 0, shardCount = 1): string {
  const base = baseVaddr.replace(/^0x/i, '').toLowerCase();
  const shard = shardCount > 1 ? `s${shardIndex}of${shardCount}` : '';
  return `${buildIdHex}${base}${shard}`;
}

function makeAotCacheKey(buildIdHex: string, recompilerVersion: string): string {
  const safeVersion = recompilerVersion.replace(/[^a-zA-Z0-9_-]/g, '_');
  return `${safeVersion}_${sanitizeHex(buildIdHex)}`;
}

export class AotCache {
  #backend: AotStorageBackend = 'memory';
  #opfsDir: FileSystemDirectoryHandle | null = null;
  #db: IDBDatabase | null = null;
  #memoryStore = new Map<string, AotCacheLookup>();
  #initPromise: Promise<AotStorageBackend> | null = null;

  async init(): Promise<AotStorageBackend> {
    this.#initPromise ??= this.#initInternal();
    return this.#initPromise;
  }

  async #initInternal(): Promise<AotStorageBackend> {
    if (typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.getDirectory === 'function') {
      try {
        const root = await navigator.storage.getDirectory();
        this.#opfsDir = await root.getDirectoryHandle(OPFS_DIR_NAME, { create: true });
        this.#backend = 'opfs';
        return this.#backend;
      } catch {
        // Fall through to IndexedDB when OPFS is blocked (e.g. private browsing).
      }
    }

    if (typeof indexedDB !== 'undefined') {
      try {
        this.#db = await this.#openIdb();
        this.#backend = 'indexeddb';
        return this.#backend;
      } catch {
        // Fall through to in-memory cache.
      }
    }

    this.#backend = 'memory';
    return this.#backend;
  }

  #openIdb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE, { keyPath: 'cacheKey' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB AOT cache'));
    });
  }

  getStorageBackend(): AotStorageBackend {
    return this.#backend;
  }

  async get(buildIdHex: string, recompilerVersion: string): Promise<AotCacheLookup | null> {
    await this.init();
    const cacheKey = makeAotCacheKey(buildIdHex, recompilerVersion);

    if (this.#backend === 'opfs' && this.#opfsDir) {
      try {
        const wasmHandle = await this.#opfsDir.getFileHandle(`${cacheKey}.wasm`);
        const wasmFile = await wasmHandle.getFile();
        const wasmBytes = new Uint8Array(await wasmFile.arrayBuffer());

        let meta: AotCacheEntryMeta = {
          cacheKey,
          buildIdHex: sanitizeHex(buildIdHex),
          moduleName: 'unknown.nso',
          recompilerVersion,
          byteLength: wasmBytes.byteLength,
          savedAtIso: new Date(wasmFile.lastModified).toISOString(),
        };
        try {
          const metaHandle = await this.#opfsDir.getFileHandle(`${cacheKey}.json`);
          const metaText = await (await metaHandle.getFile()).text();
          meta = JSON.parse(metaText) as AotCacheEntryMeta;
        } catch {
          // Metadata sidecar missing; keep synthesized metadata.
        }
        return { wasmBytes, meta };
      } catch {
        return null;
      }
    }

    if (this.#backend === 'indexeddb' && this.#db) {
      return new Promise((resolve, reject) => {
        const tx = this.#db!.transaction(IDB_STORE, 'readonly');
        const req = tx.objectStore(IDB_STORE).get(cacheKey);
        req.onsuccess = () => {
          const rec = req.result as { wasmBytes: ArrayBuffer; meta: AotCacheEntryMeta } | undefined;
          if (!rec) {
            resolve(null);
            return;
          }
          resolve({ wasmBytes: new Uint8Array(rec.wasmBytes), meta: rec.meta });
        };
        req.onerror = () => reject(req.error);
      });
    }

    return this.#memoryStore.get(cacheKey) ?? null;
  }

  async put(
    buildIdHex: string,
    wasmBytes: Uint8Array,
    moduleName: string,
    recompilerVersion: string,
    metadataJson?: string,
  ): Promise<AotCacheEntryMeta> {
    await this.init();
    const cacheKey = makeAotCacheKey(buildIdHex, recompilerVersion);
    const meta: AotCacheEntryMeta = {
      cacheKey,
      buildIdHex: sanitizeHex(buildIdHex),
      moduleName,
      recompilerVersion,
      byteLength: wasmBytes.byteLength,
      savedAtIso: new Date().toISOString(),
      ...(metadataJson ? { metadataJson } : {}),
    };

    if (this.#backend === 'opfs' && this.#opfsDir) {
      const wasmHandle = await this.#opfsDir.getFileHandle(`${cacheKey}.wasm`, { create: true });
      const wasmStream = await wasmHandle.createWritable();
      const writableView =
        wasmBytes.buffer instanceof ArrayBuffer
          ? new Uint8Array(wasmBytes.buffer, wasmBytes.byteOffset, wasmBytes.byteLength)
          : wasmBytes.slice();
      await wasmStream.write(writableView);
      await wasmStream.close();

      const metaHandle = await this.#opfsDir.getFileHandle(`${cacheKey}.json`, { create: true });
      const metaStream = await metaHandle.createWritable();
      await metaStream.write(JSON.stringify(meta));
      await metaStream.close();
      return meta;
    }

    if (this.#backend === 'indexeddb' && this.#db) {
      const bufCopy = new ArrayBuffer(wasmBytes.byteLength);
      new Uint8Array(bufCopy).set(wasmBytes);
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).put({ cacheKey, wasmBytes: bufCopy, meta });
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return meta;
    }

    const memCopy = new Uint8Array(wasmBytes.byteLength);
    memCopy.set(wasmBytes);
    this.#memoryStore.set(cacheKey, { wasmBytes: memCopy, meta });
    return meta;
  }

  /** The compiled code as a file that can be read in pieces, where the browser's storage allows that. */
  async openModule(
    moduleId: string,
    recompilerVersion: string,
  ): Promise<{ file: File; metadataJson: string } | null> {
    await this.init();
    if (!this.#opfsDir) return null;
    const cacheKey = makeAotCacheKey(moduleId, recompilerVersion);
    try {
      const metaHandle = await this.#opfsDir.getFileHandle(`${cacheKey}.json`);
      const meta = JSON.parse(await (await metaHandle.getFile()).text()) as AotCacheEntryMeta;
      const file = await (await this.#opfsDir.getFileHandle(`${cacheKey}.wasm`)).getFile();
      if (!meta.metadataJson || file.size !== meta.byteLength) return null;
      return { file, metadataJson: meta.metadataJson };
    } catch {
      return null;
    }
  }

  /** Reads a small file kept next to a compiled module. */
  async readExtra(moduleId: string, recompilerVersion: string, kind: AotExtraKind): Promise<ArrayBuffer | null> {
    await this.init();
    if (!this.#opfsDir) return null;
    try {
      const name = `${makeAotCacheKey(moduleId, recompilerVersion)}.${kind}`;
      const handle = await this.#opfsDir.getFileHandle(name);
      return await (await handle.getFile()).arrayBuffer();
    } catch {
      return null;
    }
  }

  async writeExtra(
    moduleId: string,
    recompilerVersion: string,
    kind: AotExtraKind,
    bytes: Uint8Array<ArrayBuffer>,
  ): Promise<void> {
    await this.init();
    if (!this.#opfsDir) return;
    const name = `${makeAotCacheKey(moduleId, recompilerVersion)}.${kind}`;
    const handle = await this.#opfsDir.getFileHandle(name, { create: true });
    const stream = await handle.createWritable();
    await stream.write(bytes);
    await stream.close();
  }

  async listEntries(): Promise<AotCacheEntryMeta[]> {
    await this.init();

    const stripMeta = (m: AotCacheEntryMeta): AotCacheEntryMeta => ({
      cacheKey: m.cacheKey,
      buildIdHex: m.buildIdHex,
      moduleName: m.moduleName,
      recompilerVersion: m.recompilerVersion,
      byteLength: m.byteLength,
      savedAtIso: m.savedAtIso,
    });

    if (this.#backend === 'opfs' && this.#opfsDir) {
      const entries: AotCacheEntryMeta[] = [];
      const dir = this.#opfsDir as FileSystemDirectoryHandle & {
        entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
      };
      for await (const [name, handle] of dir.entries()) {
        if (!name.endsWith('.json') || handle.kind !== 'file') {
          continue;
        }
        try {
          const file = await (handle as FileSystemFileHandle).getFile();
          entries.push(stripMeta(JSON.parse(await file.text()) as AotCacheEntryMeta));
        } catch {
          // Skip unreadable sidecar entries.
        }
      }
      return entries;
    }

    if (this.#backend === 'indexeddb' && this.#db) {
      return new Promise((resolve, reject) => {
        const tx = this.#db!.transaction(IDB_STORE, 'readonly');
        const req = tx.objectStore(IDB_STORE).getAll();
        req.onsuccess = () => {
          const rows = req.result as Array<{ meta: AotCacheEntryMeta }>;
          resolve(rows.map((r) => stripMeta(r.meta)));
        };
        req.onerror = () => reject(req.error);
      });
    }

    return Array.from(this.#memoryStore.values(), (entry) => stripMeta(entry.meta));
  }

  async clear(): Promise<void> {
    await this.init();

    if (this.#backend === 'opfs' && this.#opfsDir) {
      const dir = this.#opfsDir as FileSystemDirectoryHandle & {
        keys(): AsyncIterableIterator<string>;
      };
      const names: string[] = [];
      for await (const name of dir.keys()) {
        names.push(name);
      }
      for (const name of names) {
        await this.#opfsDir.removeEntry(name, { recursive: true });
      }
      return;
    }

    if (this.#backend === 'indexeddb' && this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }

    this.#memoryStore.clear();
  }
}
