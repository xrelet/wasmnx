// Exact TypeScript mirror of src/common/abi.hpp and src/common/nso_format.hpp.

export const VA_BITS = 35;
export const VA_SIZE = 1n << 35n; // 32 GiB
export const PAGE_SHIFT = 12;
export const PAGE_SIZE = 1n << 12n; // 4 KiB
export const PAGE_MASK = PAGE_SIZE - 1n; // 0xFFF
export const PAGE_TABLE_ENTRIES = VA_SIZE >> 12n; // 8,388,608 entries
export const PAGE_TABLE_BYTES = PAGE_TABLE_ENTRIES * 8n; // 64 MiB

export const CODE_REGION_BASE = 0x0000_0000_0800_0000n;
export const CODE_REGION_SIZE = 0x0000_0000_f800_0000n;
export const ALIAS_REGION_BASE = 0x0000_0002_0000_0000n;
export const ALIAS_REGION_SIZE = 0x0000_0002_0000_0000n;
export const HEAP_REGION_BASE = 0x0000_0004_0000_0000n;
export const HEAP_REGION_SIZE = 0x0000_0002_0000_0000n;
export const STACK_REGION_BASE = 0x0000_0006_0000_0000n;
export const STACK_REGION_SIZE = 0x0000_0001_0000_0000n;
export const TLS_REGION_BASE = 0x0000_0007_0000_0000n;
export const TLS_REGION_SIZE = 0x0000_0000_8000_0000n;
export const INTERPOSE_REGION_BASE = 0x0000_0007_ff00_0000n;
export const INTERPOSE_REGION_SIZE = 0x0000_0000_00ff_0000n;

export const CPU_CONTEXT_POOL_BASE = 0x0000_0000_0001_0000n;
export const CPU_CONTEXT_STRIDE = 0x0000_0000_0000_0400n;
export const MAX_THREADS = 256;
// Reserved runtime metadata slice between CpuContext pool end (0x50000) and guest RAM (0x100000).
export const HID_SHMEM_OFFSET = 0x0005_0000;
export const HID_SHMEM_SIZE = 0x0004_0000;
export const GPU_CMD_RING_OFFSET = 0x0009_0000;
export const GPU_CMD_RING_SIZE = 0x0007_0000;
export const GUEST_PHYS_ALLOC_BASE = 0x0000_0000_0010_0000n;

export const PTE_READ = 1n << 0n;
export const PTE_WRITE = 1n << 1n;
export const PTE_EXEC = 1n << 2n;
export const PTE_VALID = 1n << 3n;
export const PTE_ADDR_MASK = ~PAGE_MASK;

export const CPU_CTX_OFFSETS = {
  X: 0x000,
  SP: 0x0f8,
  PC: 0x100,
  NZCV: 0x108,
  FPCR: 0x10c,
  FPSR: 0x110,
  HALT_REASON: 0x114,
  TPIDR: 0x118,
  TPIDRRO: 0x120,
  EXCL_ADDR: 0x128,
  EXCL_VAL_LO: 0x130,
  EXCL_VAL_HI: 0x138,
  EXCL_STATE: 0x140,
  THREAD_ID: 0x144,
  DCZID: 0x148,
  V: 0x150,
  SIZE: 0x350,
} as const;

export const HaltReason = {
  None: 0,
  Exit: 1,
  Break: 2,
  Yield: 3,
  MemFault: 4,
  Unimpl: 5,
} as const;
export type HaltReason = (typeof HaltReason)[keyof typeof HaltReason];

export const MemoryMode = {
  PageTable: 0,
  Direct: 1,
} as const;
export type MemoryMode = (typeof MemoryMode)[keyof typeof MemoryMode];

export const WASM_IMPORTS = {
  MODULE: 'env',
  RAM: 'ram',
  PT: 'pt',
  TABLE: 'dispatch',
} as const;

export const HostImport = {
  Svc: 0,
  ResolvePc: 1,
  Interpose: 2,
  MemReadSlow: 3,
  MemWriteSlow: 4,
  MemRead128: 5,
  MemWrite128: 6,
  ExclRead: 7,
  ExclWrite: 8,
  ExclRead128: 9,
  ExclWrite128: 10,
  ExclClear: 11,
  GetCntpct: 12,
  DataCacheOp: 13,
  Exception: 14,
  FallbackBlock: 15,
  FpHelper: 16,
  VecHelper: 17,
  Count: 18,
} as const;
export type HostImport = (typeof HostImport)[keyof typeof HostImport];

export const HOST_IMPORT_NAMES: readonly string[] = [
  'svc',
  'resolve_pc',
  'interpose',
  'mem_read_slow',
  'mem_write_slow',
  'mem_read_128',
  'mem_write_128',
  'excl_read',
  'excl_write',
  'excl_read_128',
  'excl_write_128',
  'excl_clear',
  'get_cntpct',
  'data_cache_op',
  'exception',
  'fallback_block',
  'fp_helper',
  'vec_helper',
];

export const FpHelperOp = {
  Crc32B: 1,
  Crc32H: 2,
  Crc32W: 3,
  Crc32X: 4,
  Crc32CB: 5,
  Crc32CH: 6,
  Crc32CW: 7,
  Crc32CX: 8,
  F32RecipEstimate: 10,
  F64RecipEstimate: 11,
  F32RecipStepFused: 12,
  F64RecipStepFused: 13,
  F32RSqrtEstimate: 14,
  F64RSqrtEstimate: 15,
  F32RSqrtStepFused: 16,
  F64RSqrtStepFused: 17,
  F32RecipExponent: 18,
  F64RecipExponent: 19,
  F16ToF32: 20,
  F32ToF16: 21,
  F16ToF64: 22,
  F64ToF16: 23,
  F32MulAdd: 24,
  F64MulAdd: 25,
  F32RoundInt: 26,
  F64RoundInt: 27,
  F32ToFixedS32: 28,
  F32ToFixedU32: 29,
  F32ToFixedS64: 30,
  F32ToFixedU64: 31,
  F64ToFixedS32: 32,
  F64ToFixedU32: 33,
  F64ToFixedS64: 34,
  F64ToFixedU64: 35,
  F32Compare: 36,
  F64Compare: 37,
  F32Max: 38,
  F32Min: 39,
  F64Max: 40,
  F64Min: 41,
  F32MaxNumeric: 42,
  F32MinNumeric: 43,
  F64MaxNumeric: 44,
  F64MinNumeric: 45,
} as const;
export type FpHelperOp = (typeof FpHelperOp)[keyof typeof FpHelperOp];

export const HOOK_IDS = {
  NVN_BOOTSTRAP_LOADER: 1,
  NVN_BASE: 0x1000,
  LIBC_BASE: 0x2000,
} as const;

export const NSO_MAGIC = 0x304f534e; // "NSO0"
export const NRO_MAGIC = 0x304f524e; // "NRO0"
export const MOD0_MAGIC = 0x30444f4d; // "MOD0"
export const PFS0_MAGIC = 0x30534650; // "PFS0"
export const NSO_HEADER_SIZE = 0x100;
export const NRO_HEADER_SIZE = 0x80;
export const MOD0_HEADER_SIZE = 0x1c;

export interface NsoSegmentInfo {
  fileOffset: number;
  memoryOffset: number;
  decompressedSize: number;
  compressedSize: number;
  compressed: boolean;
}

export interface ParsedNsoHeader {
  magic: number;
  version: number;
  flags: number;
  buildIdHex: string;
  bssSize: number;
  text: NsoSegmentInfo;
  ro: NsoSegmentInfo;
  data: NsoSegmentInfo;
}

export interface ParsedPfs0Entry {
  name: string;
  offset: number;
  size: number;
}

export function parseNroHeader(bytes: Uint8Array): ParsedNsoHeader | null {
  if (bytes.byteLength < NRO_HEADER_SIZE) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0x10, true);
  if (magic !== NRO_MAGIC) {
    return null;
  }

  const version = view.getUint32(0x14, true);
  const flags = view.getUint32(0x1c, true);
  const alignedHeader = (flags & 1) !== 0;
  const textOff = view.getUint32(0x20, true);
  const textSize = view.getUint32(0x24, true);
  const roOff = view.getUint32(0x28, true);
  const roSize = view.getUint32(0x2c, true);
  const dataOff = view.getUint32(0x30, true);
  const dataSize = view.getUint32(0x34, true);
  const bssSize = view.getUint32(0x38, true);

  let buildIdHex = '';
  for (let i = 0; i < 0x20; i += 1) {
    buildIdHex += bytes[0x40 + i]!.toString(16).padStart(2, '0');
  }

  const effectiveTextOff = alignedHeader ? 0x1000 : textOff;
  const effectiveTextSize = alignedHeader ? Math.max(0, textSize - 0x1000) : textSize;

  return {
    magic,
    version,
    flags,
    buildIdHex,
    bssSize,
    text: {
      fileOffset: effectiveTextOff,
      memoryOffset: effectiveTextOff,
      decompressedSize: effectiveTextSize,
      compressedSize: effectiveTextSize,
      compressed: false,
    },
    ro: {
      fileOffset: roOff,
      memoryOffset: roOff,
      decompressedSize: roSize,
      compressedSize: roSize,
      compressed: false,
    },
    data: {
      fileOffset: dataOff,
      memoryOffset: dataOff,
      decompressedSize: dataSize,
      compressedSize: dataSize,
      compressed: false,
    },
  };
}

export function parseNsoHeader(bytes: Uint8Array): ParsedNsoHeader | null {
  if (bytes.byteLength >= NRO_HEADER_SIZE) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0x10, true) === NRO_MAGIC) {
      return parseNroHeader(bytes);
    }
  }
  if (bytes.byteLength < NSO_HEADER_SIZE) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0x00, true);
  if (magic !== NSO_MAGIC) {
    return null;
  }

  const version = view.getUint32(0x04, true);
  const flags = view.getUint32(0x0c, true);

  let buildIdHex = '';
  for (let i = 0; i < 0x20; i += 1) {
    buildIdHex += bytes[0x40 + i]!.toString(16).padStart(2, '0');
  }

  return {
    magic,
    version,
    flags,
    buildIdHex,
    bssSize: view.getUint32(0x3c, true),
    text: {
      fileOffset: view.getUint32(0x10, true),
      memoryOffset: view.getUint32(0x14, true),
      decompressedSize: view.getUint32(0x18, true),
      compressedSize: view.getUint32(0x60, true),
      compressed: (flags & 1) !== 0,
    },
    ro: {
      fileOffset: view.getUint32(0x20, true),
      memoryOffset: view.getUint32(0x24, true),
      decompressedSize: view.getUint32(0x28, true),
      compressedSize: view.getUint32(0x64, true),
      compressed: (flags & 2) !== 0,
    },
    data: {
      fileOffset: view.getUint32(0x30, true),
      memoryOffset: view.getUint32(0x34, true),
      decompressedSize: view.getUint32(0x38, true),
      compressedSize: view.getUint32(0x68, true),
      compressed: (flags & 4) !== 0,
    },
  };
}

export function parsePfs0Header(bytes: Uint8Array): ParsedPfs0Entry[] | null {
  if (bytes.byteLength < 16) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== PFS0_MAGIC) {
    return null;
  }
  const fileCount = view.getUint32(4, true);
  const stringTableSize = view.getUint32(8, true);
  const entryTableOffset = 16;
  const stringTableOffset = entryTableOffset + fileCount * 24;
  const dataOffset = stringTableOffset + stringTableSize;
  if (dataOffset > bytes.byteLength) {
    return null;
  }

  const decoder = new TextDecoder('utf-8');
  const entries: ParsedPfs0Entry[] = [];
  for (let i = 0; i < fileCount; i += 1) {
    const base = entryTableOffset + i * 24;
    const relOffset = Number(view.getBigUint64(base, true));
    const size = Number(view.getBigUint64(base + 8, true));
    const nameOffset = view.getUint32(base + 16, true);
    let nameEnd = stringTableOffset + nameOffset;
    while (nameEnd < dataOffset && bytes[nameEnd] !== 0) {
      nameEnd += 1;
    }
    const name = decoder.decode(bytes.subarray(stringTableOffset + nameOffset, nameEnd));
    entries.push({ name, offset: dataOffset + relOffset, size });
  }
  return entries;
}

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
  ) => (...args: Parameters<T>) => Promise<Awaited<ReturnType<T>>>;
}

// Minimal module importing a 64-bit shared memory ("e"."m", limits flags=0x07, min=1, max=2)
// and executing `i64.const 0; i32.load` in exported function "p".
const WASM64_SHARED_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type 0: () -> i32
  0x02, 0x09, 0x01, 0x01, 0x65, 0x01, 0x6d, 0x02, 0x07, 0x01, 0x02, // import e.m: memory64 shared 1..2
  0x03, 0x02, 0x01, 0x00, // func 0: type 0
  0x07, 0x05, 0x01, 0x01, 0x70, 0x00, 0x00, // export "p": func 0
  0x0a, 0x09, 0x01, 0x07, 0x00, 0x42, 0x00, 0x28, 0x02, 0x00, 0x0b, // i64.const 0; i32.load; end
]);

// Minimal SIMD128 module returning lane 0 (42) of a v128.const via i32x4.extract_lane.
const WASM_SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type 0: () -> i32
  0x03, 0x02, 0x01, 0x00, // func 0: type 0
  0x07, 0x05, 0x01, 0x01, 0x70, 0x00, 0x00, // export "p": func 0
  0x0a, 0x19, 0x01, 0x17, 0x00,
  0xfd, 0x0c,
  0x2a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0xfd, 0x1b, 0x00,
  0x0b,
]);

// Minimal JSPI module importing "e"."f": () -> i32 and forwarding from export "g": () -> i32.
const WASM_JSPI_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type 0: () -> i32
  0x02, 0x07, 0x01, 0x01, 0x65, 0x01, 0x66, 0x00, 0x00, // import func e.f: type 0
  0x03, 0x02, 0x01, 0x00, // func 1: type 0
  0x07, 0x05, 0x01, 0x01, 0x67, 0x00, 0x01, // export "g": func 1
  0x0a, 0x06, 0x01, 0x04, 0x00, 0x10, 0x00, 0x0b, // call 0; end
]);

let cachedWasm64SharedSupport: boolean | null = null;
let cachedWasmSimdSupport: boolean | null = null;
let cachedWasmJspiSupport: boolean | null = null;

export function probeWasm64SharedMemory(): boolean {
  if (cachedWasm64SharedSupport !== null) {
    return cachedWasm64SharedSupport;
  }
  if (typeof WebAssembly === 'undefined' || typeof SharedArrayBuffer === 'undefined') {
    cachedWasm64SharedSupport = false;
    return false;
  }
  try {
    const desc: Wasm64MemoryDescriptor = {
      initial: 1n,
      maximum: 2n,
      shared: true,
      address: 'i64',
    };
    const mem = new WebAssembly.Memory(desc as unknown as WebAssembly.MemoryDescriptor);
    if (!(mem.buffer instanceof SharedArrayBuffer)) {
      cachedWasm64SharedSupport = false;
      return false;
    }
    // Compiling and instantiating a module that imports 64-bit shared memory (flags=0x07)
    // rejects engines that ignore `address: 'i64'` and silently allocate a 32-bit memory.
    const mod = new WebAssembly.Module(WASM64_SHARED_PROBE_BYTES);
    const inst = new WebAssembly.Instance(mod, { e: { m: mem } });
    const probe = inst.exports.p as (() => number) | undefined;
    cachedWasm64SharedSupport = typeof probe === 'function' && probe() === 0;
    return cachedWasm64SharedSupport;
  } catch {
    cachedWasm64SharedSupport = false;
    return false;
  }
}

export function probeWasmSimd(): boolean {
  if (cachedWasmSimdSupport !== null) {
    return cachedWasmSimdSupport;
  }
  if (typeof WebAssembly === 'undefined') {
    cachedWasmSimdSupport = false;
    return false;
  }
  try {
    const mod = new WebAssembly.Module(WASM_SIMD_PROBE_BYTES);
    const inst = new WebAssembly.Instance(mod);
    const probe = inst.exports.p as (() => number) | undefined;
    cachedWasmSimdSupport = typeof probe === 'function' && probe() === 42;
    return cachedWasmSimdSupport;
  } catch {
    cachedWasmSimdSupport = false;
    return false;
  }
}

export function probeWasmJspi(): boolean {
  if (cachedWasmJspiSupport !== null) {
    return cachedWasmJspiSupport;
  }
  if (typeof WebAssembly === 'undefined') {
    cachedWasmJspiSupport = false;
    return false;
  }
  const wa = WebAssembly as unknown as WasmJspiNamespace;
  if (typeof wa.Suspending !== 'function' || typeof wa.promising !== 'function') {
    cachedWasmJspiSupport = false;
    return false;
  }
  try {
    const mod = new WebAssembly.Module(WASM_JSPI_PROBE_BYTES);
    const suspending = new wa.Suspending(() => Promise.resolve(42));
    const inst = new WebAssembly.Instance(mod, {
      e: { f: suspending as WebAssembly.ImportValue },
    });
    const fn = inst.exports.g as (() => number) | undefined;
    if (typeof fn !== 'function') {
      cachedWasmJspiSupport = false;
      return false;
    }
    const promisingFn = wa.promising(fn);
    const result = promisingFn();
    const isPromiseLike =
      result !== null &&
      (typeof result === 'object' || typeof result === 'function') &&
      typeof (result as Promise<unknown>).then === 'function';
    if (isPromiseLike) {
      void (result as Promise<unknown>).catch(() => {});
    }
    cachedWasmJspiSupport = isPromiseLike;
    return cachedWasmJspiSupport;
  } catch {
    cachedWasmJspiSupport = false;
    return false;
  }
}

const WASM_PAGE_BYTES = 65536n;

export class GuestMemorySpace {
  #ramMemory: WebAssembly.Memory;
  #ptMemory: WebAssembly.Memory;
  #ramBytes: Uint8Array;
  #ramView: DataView;
  #ptTable: BigUint64Array;
  #isWasm64: boolean;
  #isShared: boolean;
  #nextPhysOffset = Number(GUEST_PHYS_ALLOC_BASE);

  constructor(initialRamMiB = 64, maxRamMiB = 1024) {
    const initialRamPages = (BigInt(initialRamMiB) * 1024n * 1024n) / WASM_PAGE_BYTES;
    const maxRamPages = (BigInt(maxRamMiB) * 1024n * 1024n) / WASM_PAGE_BYTES;
    const ptPages = PAGE_TABLE_BYTES / WASM_PAGE_BYTES; // 1024 pages = 64 MiB

    if (probeWasm64SharedMemory()) {
      const ramDesc: Wasm64MemoryDescriptor = {
        initial: initialRamPages,
        maximum: maxRamPages,
        shared: true,
        address: 'i64',
      };
      const ptDesc: Wasm64MemoryDescriptor = {
        initial: ptPages,
        maximum: ptPages,
        shared: true,
        address: 'i64',
      };
      this.#ramMemory = new WebAssembly.Memory(ramDesc as unknown as WebAssembly.MemoryDescriptor);
      this.#ptMemory = new WebAssembly.Memory(ptDesc as unknown as WebAssembly.MemoryDescriptor);
      this.#isWasm64 = true;
      this.#isShared = true;
    } else if (typeof SharedArrayBuffer !== 'undefined') {
      this.#ramMemory = new WebAssembly.Memory({
        initial: Number(initialRamPages),
        maximum: Number(maxRamPages),
        shared: true,
      });
      this.#ptMemory = new WebAssembly.Memory({
        initial: Number(ptPages),
        maximum: Number(ptPages),
        shared: true,
      });
      this.#isWasm64 = false;
      this.#isShared = true;
    } else {
      this.#ramMemory = new WebAssembly.Memory({
        initial: Number(initialRamPages),
        maximum: Number(maxRamPages),
      });
      this.#ptMemory = new WebAssembly.Memory({
        initial: Number(ptPages),
        maximum: Number(ptPages),
      });
      this.#isWasm64 = false;
      this.#isShared = false;
    }

    this.#ramBytes = new Uint8Array(this.#ramMemory.buffer);
    this.#ramView = new DataView(this.#ramMemory.buffer);
    this.#ptTable = new BigUint64Array(this.#ptMemory.buffer);
  }

  get ramMemory(): WebAssembly.Memory {
    return this.#ramMemory;
  }

  get ptMemory(): WebAssembly.Memory {
    return this.#ptMemory;
  }

  get ramBytes(): Uint8Array {
    return this.#ramBytes;
  }

  get isWasm64(): boolean {
    return this.#isWasm64;
  }

  get isShared(): boolean {
    return this.#isShared;
  }

  get ramByteLength(): number {
    return this.#ramMemory.buffer.byteLength;
  }

  getThreadContextOffset(threadSlot: number): bigint {
    if (threadSlot < 0 || threadSlot >= MAX_THREADS) {
      throw new RangeError(`Thread slot out of range: ${threadSlot}`);
    }
    return CPU_CONTEXT_POOL_BASE + BigInt(threadSlot) * CPU_CONTEXT_STRIDE;
  }

  initThreadContext(threadSlot: number, entryPc: bigint, stackTop: bigint, tlsBase: bigint): bigint {
    const ctxOffset = this.getThreadContextOffset(threadSlot);
    const base = Number(ctxOffset);
    this.#ramBytes.fill(0, base, base + CPU_CTX_OFFSETS.SIZE);
    this.#ramView.setBigUint64(base + CPU_CTX_OFFSETS.SP, stackTop, true);
    this.#ramView.setBigUint64(base + CPU_CTX_OFFSETS.PC, entryPc, true);
    this.#ramView.setBigUint64(base + CPU_CTX_OFFSETS.TPIDRRO, tlsBase, true);
    this.#ramView.setUint32(base + CPU_CTX_OFFSETS.THREAD_ID, threadSlot, true);
    this.#ramView.setBigUint64(base + CPU_CTX_OFFSETS.DCZID, 4n, true);
    return ctxOffset;
  }

  allocPhysicalPages(byteSize: number): bigint {
    const aligned = (byteSize + 0xfff) & ~0xfff;
    const offset = this.#nextPhysOffset;
    if (offset + aligned > this.#ramBytes.byteLength) {
      throw new Error(`Guest RAM exhausted allocating ${aligned} bytes`);
    }
    this.#nextPhysOffset += aligned;
    return BigInt(offset);
  }

  mapRange(va: bigint, physAddr: bigint, byteSize: bigint, flags: bigint): void {
    const pages = (byteSize + PAGE_MASK) >> 12n;
    const baseIndex = Number(va >> 12n);
    for (let i = 0n; i < pages; i += 1n) {
      const pte = ((physAddr + (i << 12n)) & PTE_ADDR_MASK) | flags | PTE_VALID;
      this.#ptTable[baseIndex + Number(i)] = pte;
    }
  }

  translate(va: bigint): { physAddr: bigint; flags: bigint } | null {
    if (va >= VA_SIZE) {
      return null;
    }
    const pte = this.#ptTable[Number(va >> 12n)]!;
    if ((pte & PTE_VALID) === 0n) {
      return null;
    }
    return {
      physAddr: (pte & PTE_ADDR_MASK) | (va & PAGE_MASK),
      flags: pte & PAGE_MASK,
    };
  }
}
