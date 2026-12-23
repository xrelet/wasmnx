// Minimal hand-assembled WebAssembly modules, one per engine feature that the
// shipped binaries depend on. wasmnx_emulator.wasm and wasmnx_recomp_wasm.wasm
// are built with -sMEMORY64 -msimd128 -mrelaxed-simd -fwasm-exceptions and
// pthreads; the AOT modules emitted at runtime by src/recompiler add tail calls
// and a second memory for the guest page table. Each probe is a few dozen bytes,
// is checked once and cached.

export type WasmFeatureId =
  | 'memory64'
  | 'threads'
  | 'simd128'
  | 'relaxedSimd'
  | 'exceptions'
  | 'tailCall'
  | 'multiMemory'
  | 'bulkMemory'
  | 'signExt'
  | 'satFloatToInt'
  | 'bigInt'
  | 'jspi';

/** core: the Emscripten-built emulator and recompiler binaries; aot: modules generated at runtime. */
export type WasmFeatureConsumer = 'core' | 'aot';

export interface WasmFeatureSpec {
  id: WasmFeatureId;
  label: string;
  /** Missing a required feature prevents the emulator from compiling or running. */
  required: boolean;
  usedBy: readonly WasmFeatureConsumer[];
  purpose: string;
}

export interface WasmFeatureResult extends WasmFeatureSpec {
  supported: boolean;
}

function uleb(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) {
      byte |= 0x80;
    }
    out.push(byte);
  } while (v !== 0);
  return out;
}

function section(id: number, payload: readonly number[]): number[] {
  return [id, ...uleb(payload.length), ...payload];
}

type WasmBytes = Uint8Array<ArrayBuffer>;

function wasmModule(...sections: readonly number[][]): WasmBytes {
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...sections.flat()]);
}

/** Code section with one function body per argument, no locals, implicit end. */
function code(...bodies: readonly number[][]): number[] {
  const payload = [...uleb(bodies.length)];
  for (const body of bodies) {
    const fn = [0x00, ...body, 0x0b];
    payload.push(...uleb(fn.length), ...fn);
  }
  return section(10, payload);
}

const TYPE_VOID = section(1, [0x01, 0x60, 0x00, 0x00]); // type 0: () -> ()
const FUNC_ONE = section(3, [0x01, 0x00]); // one function of type 0
const I32_ZERO = [0x41, 0x00];
const SPLAT_ZERO = [...I32_ZERO, 0xfd, 0x11]; // i32x4.splat(0)

/** Modules that only need WebAssembly.validate(). */
export const WASM_VALIDATE_PROBES: Readonly<Partial<Record<WasmFeatureId, WasmBytes>>> = {
  // 64-bit table and memory, i64 addressed load and call_indirect.
  memory64: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    section(4, [0x01, 0x70, 0x04, 0x01]),
    section(5, [0x01, 0x04, 0x01]),
    code([0x42, 0x00, 0x28, 0x02, 0x00, 0x1a, 0x42, 0x00, 0x11, 0x00, 0x00]),
  ),
  // Shared memory with rmw.add, wait32, notify and fence.
  threads: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    section(5, [0x01, 0x03, 0x01, 0x01]),
    code([
      ...I32_ZERO, 0x41, 0x01, 0xfe, 0x1e, 0x02, 0x00, 0x1a,
      ...I32_ZERO, ...I32_ZERO, 0x42, 0x00, 0xfe, 0x01, 0x02, 0x00, 0x1a,
      ...I32_ZERO, 0x41, 0x01, 0xfe, 0x00, 0x02, 0x00, 0x1a,
      0xfe, 0x03, 0x00,
    ]),
  ),
  // f32x4.relaxed_madd and i32x4.relaxed_trunc_f32x4_s.
  relaxedSimd: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    code([
      ...SPLAT_ZERO, ...SPLAT_ZERO, ...SPLAT_ZERO, 0xfd, 0x85, 0x02, 0x1a,
      ...SPLAT_ZERO, 0xfd, 0x81, 0x02, 0x1a,
    ]),
  ),
  // Legacy exception handling as emitted by -fwasm-exceptions:
  // try, throw, delegate, catch, catch_all, rethrow.
  exceptions: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    section(13, [0x01, 0x00, 0x00]),
    code([0x06, 0x40, 0x06, 0x40, 0x08, 0x00, 0x18, 0x00, 0x07, 0x00, 0x19, 0x09, 0x00, 0x0b]),
  ),
  // return_call and return_call_indirect.
  tailCall: wasmModule(
    TYPE_VOID,
    section(3, [0x02, 0x00, 0x00]),
    section(4, [0x01, 0x70, 0x00, 0x01]),
    code([0x12, 0x01], [...I32_ZERO, 0x13, 0x00, 0x00]),
  ),
  // Two memories, load from memory index 1.
  multiMemory: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    section(5, [0x02, 0x00, 0x01, 0x00, 0x01]),
    code([...I32_ZERO, 0x28, 0x42, 0x01, 0x00, 0x1a]),
  ),
  // Passive data segment with memory.init, data.drop, memory.copy and memory.fill.
  bulkMemory: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    section(5, [0x01, 0x00, 0x01]),
    section(12, [0x01]),
    code([
      ...I32_ZERO, ...I32_ZERO, ...I32_ZERO, 0xfc, 0x08, 0x00, 0x00,
      0xfc, 0x09, 0x00,
      ...I32_ZERO, ...I32_ZERO, ...I32_ZERO, 0xfc, 0x0a, 0x00, 0x00,
      ...I32_ZERO, ...I32_ZERO, ...I32_ZERO, 0xfc, 0x0b, 0x00,
    ]),
    section(11, [0x01, 0x01, 0x00]),
  ),
  // i32.extend8_s and i64.extend32_s.
  signExt: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    code([...I32_ZERO, 0xc0, 0x1a, 0x42, 0x00, 0xc4, 0x1a]),
  ),
  // i32.trunc_sat_f32_s and i64.trunc_sat_f64_u.
  satFloatToInt: wasmModule(
    TYPE_VOID,
    FUNC_ONE,
    code([
      0x43, 0x00, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x1a,
      0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfc, 0x07, 0x1a,
    ]),
  ),
};

// Imports a 64-bit shared memory (flags 0x07) and loads through an i64 address.
// Instantiating it proves the engine really hands out shared 64-bit memories.
export const WASM64_SHARED_PROBE_BYTES = wasmModule(
  section(1, [0x01, 0x60, 0x00, 0x01, 0x7f]),
  section(2, [0x01, 0x01, 0x65, 0x01, 0x6d, 0x02, 0x07, 0x01, 0x02]),
  FUNC_ONE,
  section(7, [0x01, 0x01, 0x70, 0x00, 0x00]),
  code([0x42, 0x00, 0x28, 0x02, 0x00]),
);

// Returns lane 0 (42) of a v128.const through i32x4.extract_lane.
export const WASM_SIMD_PROBE_BYTES = wasmModule(
  section(1, [0x01, 0x60, 0x00, 0x01, 0x7f]),
  FUNC_ONE,
  section(7, [0x01, 0x01, 0x70, 0x00, 0x00]),
  code([0xfd, 0x0c, 42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xfd, 0x1b, 0x00]),
);

// Exports p: (i64) -> i64 returning its argument, called with a BigInt.
export const WASM_BIGINT_PROBE_BYTES = wasmModule(
  section(1, [0x01, 0x60, 0x01, 0x7e, 0x01, 0x7e]),
  FUNC_ONE,
  section(7, [0x01, 0x01, 0x70, 0x00, 0x00]),
  code([0x20, 0x00]),
);

// Imports e.f: () -> i32 and forwards it from export g.
export const WASM_JSPI_PROBE_BYTES = wasmModule(
  section(1, [0x01, 0x60, 0x00, 0x01, 0x7f]),
  section(2, [0x01, 0x01, 0x65, 0x01, 0x66, 0x00, 0x00]),
  FUNC_ONE,
  section(7, [0x01, 0x01, 0x67, 0x00, 0x01]),
  code([0x10, 0x00]),
);

// The same with a tail call to e.f.
export const WASM_JSPI_TAIL_CALL_PROBE_BYTES = wasmModule(
  section(1, [0x01, 0x60, 0x00, 0x01, 0x7f]),
  section(2, [0x01, 0x01, 0x65, 0x01, 0x66, 0x00, 0x00]),
  FUNC_ONE,
  section(7, [0x01, 0x01, 0x67, 0x00, 0x01]),
  code([0x12, 0x00]),
);

export const WASM_FEATURE_SPECS: readonly WasmFeatureSpec[] = [
  {
    id: 'memory64',
    label: 'Memory64',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: '64-bit shared memories and tables for the Switch address space.',
  },
  {
    id: 'threads',
    label: 'Threads and atomics',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'Shared guest RAM, atomic wait and notify for multi-core workers.',
  },
  {
    id: 'simd128',
    label: 'SIMD128',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'AArch64 NEON vector instructions.',
  },
  {
    id: 'relaxedSimd',
    label: 'Relaxed SIMD',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'Fused multiply-add for NEON and guest floating point.',
  },
  {
    id: 'exceptions',
    label: 'Exception handling',
    required: true,
    usedBy: ['core'],
    purpose: 'C++ exceptions in the emulator core (try, catch, delegate, rethrow).',
  },
  {
    id: 'tailCall',
    label: 'Tail calls',
    required: true,
    usedBy: ['aot'],
    purpose: 'Direct branches between recompiled guest blocks.',
  },
  {
    id: 'multiMemory',
    label: 'Multiple memories',
    required: true,
    usedBy: ['aot'],
    purpose: 'Guest RAM and the software page table as separate memories.',
  },
  {
    id: 'bulkMemory',
    label: 'Bulk memory',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'memory.copy, memory.fill and passive data segments.',
  },
  {
    id: 'signExt',
    label: 'Sign extension',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'Sign-extending integer operators.',
  },
  {
    id: 'satFloatToInt',
    label: 'Saturating float to int',
    required: true,
    usedBy: ['core', 'aot'],
    purpose: 'Non-trapping float to integer conversion.',
  },
  {
    id: 'bigInt',
    label: 'BigInt integration',
    required: true,
    usedBy: ['core'],
    purpose: 'Passing 64-bit integers between JavaScript and WebAssembly.',
  },
  {
    id: 'jspi',
    label: 'JS Promise Integration',
    required: false,
    usedBy: ['core'],
    purpose: 'Suspends guest fibers on async host calls instead of falling back to sync mode.',
  },
];

interface Wasm64MemoryDescriptor {
  initial: bigint;
  maximum: bigint;
  shared: boolean;
  address: 'i64';
}

interface WasmJspiNamespace {
  Suspending?: new (fn: (...args: unknown[]) => unknown) => unknown;
  promising?: <T extends (...args: unknown[]) => unknown>(
    fn: T,
  ) => (...args: Parameters<T>) => Promise<ReturnType<T>>;
}

const cache = new Map<string, boolean>();

function cached(key: string, run: () => boolean): boolean {
  const hit = cache.get(key);
  if (hit !== undefined) {
    return hit;
  }
  let ok = false;
  try {
    ok = run();
  } catch {
    ok = false;
  }
  cache.set(key, ok);
  return ok;
}

function hasWebAssembly(): boolean {
  return typeof WebAssembly !== 'undefined' && typeof WebAssembly.validate === 'function';
}

export function validateWasmProbe(id: WasmFeatureId): boolean {
  const bytes = WASM_VALIDATE_PROBES[id];
  if (!bytes) {
    return false;
  }
  return cached(`validate:${id}`, () => hasWebAssembly() && WebAssembly.validate(bytes));
}

export function probeWasm64SharedMemory(): boolean {
  return cached('wasm64-shared', () => {
    if (!hasWebAssembly() || typeof SharedArrayBuffer === 'undefined') {
      return false;
    }
    const desc: Wasm64MemoryDescriptor = { initial: 1n, maximum: 2n, shared: true, address: 'i64' };
    const mem = new WebAssembly.Memory(desc as unknown as WebAssembly.MemoryDescriptor);
    if (!(mem.buffer instanceof SharedArrayBuffer)) {
      return false;
    }
    // Engines that ignore address: 'i64' hand out a 32-bit memory, which the
    // import (flags 0x07) rejects at instantiation.
    const inst = new WebAssembly.Instance(new WebAssembly.Module(WASM64_SHARED_PROBE_BYTES), {
      e: { m: mem },
    });
    const probe = inst.exports.p as (() => number) | undefined;
    return typeof probe === 'function' && probe() === 0;
  });
}

export function probeWasmSimd(): boolean {
  return cached('simd128', () => {
    if (!hasWebAssembly()) {
      return false;
    }
    const inst = new WebAssembly.Instance(new WebAssembly.Module(WASM_SIMD_PROBE_BYTES));
    const probe = inst.exports.p as (() => number) | undefined;
    return typeof probe === 'function' && probe() === 42;
  });
}

export function probeWasmBigInt(): boolean {
  return cached('bigint', () => {
    if (!hasWebAssembly() || typeof BigInt === 'undefined') {
      return false;
    }
    const inst = new WebAssembly.Instance(new WebAssembly.Module(WASM_BIGINT_PROBE_BYTES));
    const probe = inst.exports.p as ((value: bigint) => bigint) | undefined;
    return typeof probe === 'function' && probe(5n) === 5n;
  });
}

export function probeWasmJspi(): boolean {
  return cached('jspi', () => {
    if (!hasWebAssembly()) {
      return false;
    }
    const wa = WebAssembly as unknown as WasmJspiNamespace;
    if (typeof wa.Suspending !== 'function' || typeof wa.promising !== 'function') {
      return false;
    }
    const suspending = new wa.Suspending(() => Promise.resolve(42));
    const inst = new WebAssembly.Instance(new WebAssembly.Module(WASM_JSPI_PROBE_BYTES), {
      e: { f: suspending as WebAssembly.ImportValue },
    });
    const fn = inst.exports.g as (() => number) | undefined;
    if (typeof fn !== 'function') {
      return false;
    }
    const result = wa.promising(fn)();
    const isPromiseLike =
      result !== null &&
      (typeof result === 'object' || typeof result === 'function') &&
      typeof (result as Promise<unknown>).then === 'function';
    if (isPromiseLike) {
      void (result as Promise<unknown>).catch(() => {});
    }
    return isPromiseLike;
  });
}

/** False in WebKit before 325568@main, which can't suspend after a tail call to another module. */
export async function canSuspendAcrossTailCalls(): Promise<boolean> {
  const wa = WebAssembly as unknown as WasmJspiNamespace;
  if (typeof wa.Suspending !== 'function' || typeof wa.promising !== 'function') {
    return true;
  }
  try {
    const inner = new WebAssembly.Instance(new WebAssembly.Module(WASM_JSPI_PROBE_BYTES), {
      e: { f: new wa.Suspending(() => Promise.resolve(42)) as WebAssembly.ImportValue },
    });
    const outer = new WebAssembly.Instance(new WebAssembly.Module(WASM_JSPI_TAIL_CALL_PROBE_BYTES), {
      e: { f: inner.exports.g as WebAssembly.ImportValue },
    });
    return (await wa.promising(outer.exports.g as () => number)()) === 42;
  } catch {
    return false;
  }
}

function probeFeature(id: WasmFeatureId): boolean {
  switch (id) {
    case 'memory64':
      return validateWasmProbe('memory64') && probeWasm64SharedMemory();
    case 'simd128':
      return probeWasmSimd();
    case 'bigInt':
      return probeWasmBigInt();
    case 'jspi':
      return probeWasmJspi();
    default:
      return validateWasmProbe(id);
  }
}

export function probeWasmFeatures(): WasmFeatureResult[] {
  return WASM_FEATURE_SPECS.map((spec) => ({ ...spec, supported: probeFeature(spec.id) }));
}

export function missingRequiredWasmFeatures(results: readonly WasmFeatureResult[]): WasmFeatureResult[] {
  return results.filter((r) => r.required && !r.supported);
}
