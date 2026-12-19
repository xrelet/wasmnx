import { AotCache, RECOMPILER_CACHE_VERSION } from './aot_cache';
import { parseNsoHeader, type ParsedNsoHeader } from './memory_layout';

export interface RecompileNsoRequest {
  type: 'recompile-nso';
  id: number;
  fileName: string;
  nsoBytes: ArrayBuffer;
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
  error?: string;
}

interface EmscriptenRecompilerModule {
  recompileNso?: (bytes: Uint8Array) => Uint8Array;
  _malloc?: (size: number) => number;
  _free?: (ptr: number) => void;
  _wasmnx_recompile_nso?: (
    inPtr: number,
    inSize: number,
    outPtrPtr: number,
    outSizePtr: number,
  ) => number;
  HEAPU8?: Uint8Array;
  HEAPU32?: Uint32Array;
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

function invokeRecompiler(mod: EmscriptenRecompilerModule, nsoBytes: Uint8Array): Uint8Array {
  if (typeof mod.recompileNso === 'function') {
    return mod.recompileNso(nsoBytes);
  }

  if (
    typeof mod._malloc === 'function' &&
    typeof mod._free === 'function' &&
    typeof mod._wasmnx_recompile_nso === 'function' &&
    mod.HEAPU8 &&
    mod.HEAPU32
  ) {
    const inPtr = mod._malloc(nsoBytes.byteLength);
    const outPtrPtr = mod._malloc(8);
    const outSizePtr = mod._malloc(8);
    try {
      mod.HEAPU8.set(nsoBytes, inPtr);
      const rc = mod._wasmnx_recompile_nso(inPtr, nsoBytes.byteLength, outPtrPtr, outSizePtr);
      if (rc !== 0) {
        throw new Error(`Recompiler returned non-zero status (${rc}).`);
      }
      const outPtr = mod.HEAPU32[outPtrPtr >> 2]!;
      const outSize = mod.HEAPU32[outSizePtr >> 2]!;
      const result = new Uint8Array(outSize);
      result.set(mod.HEAPU8.subarray(outPtr, outPtr + outSize));
      mod._free(outPtr);
      return result;
    } finally {
      mod._free(inPtr);
      mod._free(outPtrPtr);
      mod._free(outSizePtr);
    }
  }

  throw new Error('WASM64 recompiler module is missing recompileNso / _wasmnx_recompile_nso export.');
}

async function handleRequest(req: RecompileNsoRequest): Promise<void> {
  const start = performance.now();
  const bytes = new Uint8Array(req.nsoBytes);
  const header = parseNsoHeader(bytes);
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

  const backend = await cache.init();
  const cached = await cache.get(header.buildIdHex, version);
  if (cached) {
    const copy = new ArrayBuffer(cached.wasmBytes.byteLength);
    new Uint8Array(copy).set(cached.wasmBytes);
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
      wasmBytes: copy,
    };
    self.postMessage(resp, { transfer: [copy] });
    return;
  }

  try {
    const recompMod = await loadWasmRecompiler();
    const emitted = invokeRecompiler(recompMod, bytes);
    await cache.put(header.buildIdHex, emitted, req.fileName, version);

    const copy = new ArrayBuffer(emitted.byteLength);
    new Uint8Array(copy).set(emitted);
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
      wasmBytes: copy,
    };
    self.postMessage(resp, { transfer: [copy] });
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
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(resp);
  }
}

self.addEventListener('message', (event: MessageEvent<RecompileNsoRequest>) => {
  if (event.data && event.data.type === 'recompile-nso') {
    void handleRequest(event.data);
  }
});
