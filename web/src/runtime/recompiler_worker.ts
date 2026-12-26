import { AotCache, aotModuleId, getCodegenTarget, type CodegenTarget } from './aot_cache';
import { openStoredCode, storeCodeLayout, type StoredCode } from './stored_code';
import { NRO_MAGIC, parseNsoHeader, type ParsedNsoHeader } from './memory_layout';

export type RecompileStage = 'cache-check' | 'loading-compiler' | 'compiling' | 'caching';

export interface RecompileNsoProgress {
  type: 'recompile-progress';
  id: number;
  fileName: string;
  stage: RecompileStage;
}

export interface RecompileNsoRequest {
  type: 'recompile-nso';
  id: number;
  fileName: string;
  nsoBytes: ArrayBuffer;
  baseVaddr: string;
  shardIndex: number;
  shardCount: number;
  /** Answer with `stored` instead of the code itself when the browser can read it from storage in pieces. */
  keepInStorage: boolean;
}

export interface RecompileNsoResponse {
  type: 'recompile-result';
  id: number;
  ok: boolean;
  fileName: string;
  buildIdHex: string;
  cacheHit: boolean;
  elapsedMs: number;
  storageBackend: string;
  header: ParsedNsoHeader | null;
  wasmBytes?: ArrayBuffer;
  stored?: StoredCode;
  metadataJson?: string;
  oversizedShardsNeeded?: number;
  error?: string;
}

export type RecompileWorkerMessage = RecompileNsoProgress | RecompileNsoResponse;

interface EmbindRecompileResult {
  ok: boolean;
  error: string;
  metadataJson: string;
  wasm: Uint8Array;
  image: Uint8Array;
}

interface EmscriptenRecompilerModule {
  getExceptionMessage?: (ex: unknown) => [string, string];
  recompile_nso?: (
    bytes: Uint8Array,
    opts?: {
      baseVaddr?: string;
      memoryMode?: string;
      interposeNvn?: boolean;
      interposeLibc?: boolean;
      runOptimizations?: boolean;
      tailCallOtherModules?: boolean;
      exportSymbolNames?: boolean;
      emitThinEntryWrappers?: boolean;
      embedMetadataSection?: boolean;
      compactMetadata?: boolean;
      shardIndex?: number;
      shardCount?: number;
      extraEntryOffsets?: number[];
      includeImage?: boolean;
    },
  ) => EmbindRecompileResult;
}

function formatWorkerError(err: unknown, mod: EmscriptenRecompilerModule | null): string {
  if (err instanceof Error) {
    return err.message;
  }
  const wasmExceptionCtor =
    typeof WebAssembly !== 'undefined'
      ? (WebAssembly as unknown as { Exception?: new (...args: never[]) => object }).Exception
      : undefined;
  if (wasmExceptionCtor && err instanceof wasmExceptionCtor) {
    if (mod && typeof mod.getExceptionMessage === 'function') {
      try {
        const [type, message] = mod.getExceptionMessage(err);
        return `WASM C++ exception (${type || 'unknown'}): ${message || 'no message'}`;
      } catch {
        // Fall through to generic message
      }
    }
    return 'Unhandled WebAssembly.Exception inside AOT recompiler (likely out-of-memory or invalid NSO).';
  }
  return String(err);
}

function toTransferable(bytes: Uint8Array): ArrayBuffer {
  const { buffer } = bytes;
  if (buffer instanceof ArrayBuffer && buffer.byteLength === bytes.byteLength) return buffer;
  return bytes.slice().buffer;
}

type RecompilerFactory = () => Promise<EmscriptenRecompilerModule>;

const cache = new AotCache();
let cachedRecompilerModule: EmscriptenRecompilerModule | null = null;

async function loadWasmRecompiler(): Promise<EmscriptenRecompilerModule> {
  if (cachedRecompilerModule) {
    return cachedRecompilerModule;
  }

  const moduleUrl = new URL('/wasm/wasmnx_recomp_wasm.mjs', self.location.origin).href;
  let imported: { default?: RecompilerFactory; createWasmnxRecompiler?: RecompilerFactory };
  try {
    imported = (await import(/* @vite-ignore */ moduleUrl)) as {
      default?: RecompilerFactory;
      createWasmnxRecompiler?: RecompilerFactory;
    };
  } catch {
    throw new Error(
      'WASM64 recompiler artifact (/wasm/wasmnx_recomp_wasm.mjs) is not built yet. Run "pnpm run build:wasm" to compile the C++ AOT recompiler.',
    );
  }

  const factory = imported.default ?? imported.createWasmnxRecompiler;
  if (typeof factory !== 'function') {
    throw new Error('wasmnx_recomp_wasm.mjs does not export a valid module factory.');
  }

  cachedRecompilerModule = await factory();
  return cachedRecompilerModule;
}

// Keep emitted WASM binaries safely below V8/Chromium's 1 GiB (1,073,741,824 B) module cap.
const MAX_SAFE_WASM_MODULE_BYTES = 960 * 1024 * 1024;

function invokeRecompiler(
  mod: EmscriptenRecompilerModule,
  nsoBytes: Uint8Array,
  baseVaddr: string,
  shardIndex: number,
  shardCount: number,
  isNro: boolean,
  target: CodegenTarget,
): { wasm: Uint8Array; metadataJson: string } {
  if (typeof mod.recompile_nso === 'function') {
    const res = mod.recompile_nso(nsoBytes, {
      baseVaddr,
      memoryMode: 'pagetable',
      interposeNvn: true,
      interposeLibc: false,
      runOptimizations: true,
      tailCallOtherModules: target.tailCallOtherModules,
      exportSymbolNames: false,
      emitThinEntryWrappers: false,
      embedMetadataSection: false,
      compactMetadata: true,
      shardIndex,
      shardCount,
      extraEntryOffsets: isNro ? [] : [0],
      includeImage: false,
    });
    if (!res.ok) {
      throw new Error(res.error || 'WASM64 NSO/NRO recompilation failed.');
    }
    return { wasm: res.wasm, metadataJson: res.metadataJson };
  }

  throw new Error('WASM64 recompiler module is missing recompile_nso export.');
}

function postProgress(id: number, fileName: string, stage: RecompileStage): void {
  const msg: RecompileNsoProgress = {
    type: 'recompile-progress',
    id,
    fileName,
    stage,
  };
  self.postMessage(msg);
}

function postStored(
  req: RecompileNsoRequest,
  header: ParsedNsoHeader,
  stored: StoredCode,
  cacheHit: boolean,
  start: number,
): void {
  const resp: RecompileNsoResponse = {
    type: 'recompile-result',
    id: req.id,
    ok: true,
    fileName: req.fileName,
    buildIdHex: header.buildIdHex,
    cacheHit,
    elapsedMs: performance.now() - start,
    storageBackend: cache.getStorageBackend(),
    header,
    stored,
  };
  self.postMessage(resp);
}

async function handleRequest(req: RecompileNsoRequest): Promise<void> {
  const start = performance.now();
  const bytes = new Uint8Array(req.nsoBytes);
  const header = parseNsoHeader(bytes);
  const { baseVaddr, shardIndex, shardCount } = req;
  const target = await getCodegenTarget();

  if (!header) {
    const resp: RecompileNsoResponse = {
      type: 'recompile-result',
      id: req.id,
      ok: false,
      fileName: req.fileName,
      buildIdHex: '',
      cacheHit: false,
      elapsedMs: performance.now() - start,
      storageBackend: cache.getStorageBackend(),
      header: null,
      error: 'Input file does not start with a valid NSO0 or NRO0 header.',
    };
    self.postMessage(resp);
    return;
  }

  postProgress(req.id, req.fileName, 'cache-check');
  const moduleId = aotModuleId(header.buildIdHex, baseVaddr, shardIndex, shardCount);
  const backend = await cache.init();
  if (req.keepInStorage) {
    const stored = await openStoredCode(cache, moduleId, target);
    if (stored) {
      postStored(req, header, stored, true, start);
      return;
    }
  }
  const cached = await cache.get(moduleId, target.cacheVersion);
  if (cached && cached.meta.metadataJson) {
    if (cached.wasmBytes.byteLength > MAX_SAFE_WASM_MODULE_BYTES && shardCount === 1) {
      const needed = Math.min(12, Math.max(2, Math.ceil(cached.wasmBytes.byteLength / (400 * 1024 * 1024))));
      const resp: RecompileNsoResponse = {
        type: 'recompile-result',
        id: req.id,
        ok: false,
        fileName: req.fileName,
        buildIdHex: header.buildIdHex,
        cacheHit: false,
        elapsedMs: performance.now() - start,
        storageBackend: backend,
        header,
        oversizedShardsNeeded: needed,
        error: `Cached WASM module (${(cached.wasmBytes.byteLength / (1024 * 1024)).toFixed(0)} MiB) exceeds V8 1 GiB limit; splitting into ${needed} shards.`,
      };
      self.postMessage(resp);
      return;
    }
    if (req.keepInStorage && (await storeCodeLayout(cache, moduleId, target, cached.wasmBytes, cached.meta.metadataJson))) {
      const stored = await openStoredCode(cache, moduleId, target);
      if (stored) {
        postStored(req, header, stored, true, start);
        return;
      }
    }
    const transferable = toTransferable(cached.wasmBytes);
    const resp: RecompileNsoResponse = {
      type: 'recompile-result',
      id: req.id,
      ok: true,
      fileName: req.fileName,
      buildIdHex: header.buildIdHex,
      cacheHit: true,
      elapsedMs: performance.now() - start,
      storageBackend: backend,
      header,
      wasmBytes: transferable,
      metadataJson: cached.meta.metadataJson,
    };
    self.postMessage(resp, { transfer: [transferable] });
    return;
  }

  try {
    postProgress(req.id, req.fileName, 'loading-compiler');
    const recompMod = await loadWasmRecompiler();
    postProgress(req.id, req.fileName, 'compiling');
    const { wasm: emitted, metadataJson } = invokeRecompiler(
      recompMod,
      bytes,
      baseVaddr,
      shardIndex,
      shardCount,
      header.magic === NRO_MAGIC,
      target,
    );
    if (emitted.byteLength > MAX_SAFE_WASM_MODULE_BYTES) {
      const needed = Math.min(
        16,
        Math.max(shardCount * 2, Math.ceil((emitted.byteLength * shardCount) / (400 * 1024 * 1024))),
      );
      const resp: RecompileNsoResponse = {
        type: 'recompile-result',
        id: req.id,
        ok: false,
        fileName: req.fileName,
        buildIdHex: header.buildIdHex,
        cacheHit: false,
        elapsedMs: performance.now() - start,
        storageBackend: backend,
        header,
        oversizedShardsNeeded: needed,
        error: `Compiled WASM module (${(emitted.byteLength / (1024 * 1024)).toFixed(0)} MiB) exceeds V8 1 GiB limit; splitting into ${needed} shards.`,
      };
      self.postMessage(resp);
      return;
    }
    postProgress(req.id, req.fileName, 'caching');
    try {
      await cache.put(moduleId, emitted, req.fileName, target.cacheVersion, metadataJson);
      if (req.keepInStorage && (await storeCodeLayout(cache, moduleId, target, emitted, metadataJson))) {
        const stored = await openStoredCode(cache, moduleId, target);
        if (stored) {
          postStored(req, header, stored, false, start);
          return;
        }
      }
    } catch {
      // Cache persistence is best-effort and should not abort an otherwise valid build.
    }

    const transferable = toTransferable(emitted);
    const resp: RecompileNsoResponse = {
      type: 'recompile-result',
      id: req.id,
      ok: true,
      fileName: req.fileName,
      buildIdHex: header.buildIdHex,
      cacheHit: false,
      elapsedMs: performance.now() - start,
      storageBackend: backend,
      header,
      wasmBytes: transferable,
      metadataJson,
    };
    self.postMessage(resp, { transfer: [transferable] });
  } catch (err) {
    const resp: RecompileNsoResponse = {
      type: 'recompile-result',
      id: req.id,
      ok: false,
      fileName: req.fileName,
      buildIdHex: header.buildIdHex,
      cacheHit: false,
      elapsedMs: performance.now() - start,
      storageBackend: backend,
      header,
      error: formatWorkerError(err, cachedRecompilerModule),
    };
    self.postMessage(resp);
  }
}

self.addEventListener('message', (event: MessageEvent<RecompileNsoRequest>) => {
  if (event.data && event.data.type === 'recompile-nso') {
    void handleRequest(event.data);
  }
});
