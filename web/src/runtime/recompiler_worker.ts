import { AotCache, RECOMPILER_CACHE_VERSION } from './aot_cache';
import { parseNsoHeader, type ParsedNsoHeader } from './memory_layout';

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
  baseVaddr?: string;
  interposeLibc?: boolean;
  recompilerVersion?: string;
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
  metadataJson?: string;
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
      exportSymbolNames?: boolean;
      emitThinEntryWrappers?: boolean;
      embedMetadataSection?: boolean;
      compactMetadata?: boolean;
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

function invokeRecompiler(
  mod: EmscriptenRecompilerModule,
  nsoBytes: Uint8Array,
  baseVaddr: string,
  interposeLibc: boolean,
): { wasm: Uint8Array; metadataJson: string } {
  if (typeof mod.recompile_nso === 'function') {
    const res = mod.recompile_nso(nsoBytes, {
      baseVaddr,
      memoryMode: 'pagetable',
      interposeNvn: true,
      interposeLibc,
      runOptimizations: true,
      exportSymbolNames: false,
      emitThinEntryWrappers: false,
      embedMetadataSection: false,
      compactMetadata: true,
      extraEntryOffsets: [0],
      includeImage: false,
    });
    if (!res.ok) {
      throw new Error(res.error || 'WASM64 NSO recompilation failed.');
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

async function handleRequest(req: RecompileNsoRequest): Promise<void> {
  const start = performance.now();
  const bytes = new Uint8Array(req.nsoBytes);
  const header = parseNsoHeader(bytes);
  const baseVaddr = req.baseVaddr ?? '0x8000000';
  const version = req.recompilerVersion ?? RECOMPILER_CACHE_VERSION;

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
      error: 'Input file does not start with a valid NSO0 header.',
    };
    self.postMessage(resp);
    return;
  }

  postProgress(req.id, req.fileName, 'cache-check');
  const cacheKeyHex = `${header.buildIdHex}${baseVaddr.replace(/^0x/i, '').toLowerCase()}`;
  const backend = await cache.init();
  const cached = await cache.get(cacheKeyHex, version);
  if (cached && cached.meta.metadataJson) {
    const transferable =
      cached.wasmBytes.buffer instanceof ArrayBuffer &&
      cached.wasmBytes.byteOffset === 0 &&
      cached.wasmBytes.byteLength === cached.wasmBytes.buffer.byteLength
        ? cached.wasmBytes.buffer
        : cached.wasmBytes.slice().buffer;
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
      Boolean(req.interposeLibc),
    );
    postProgress(req.id, req.fileName, 'caching');
    try {
      await cache.put(cacheKeyHex, emitted, req.fileName, version, metadataJson);
    } catch {
      // Cache persistence is best-effort and should not abort an otherwise valid build.
    }

    const transferable =
      emitted.buffer instanceof ArrayBuffer &&
      emitted.byteOffset === 0 &&
      emitted.byteLength === emitted.buffer.byteLength
        ? emitted.buffer
        : emitted.slice().buffer;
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
