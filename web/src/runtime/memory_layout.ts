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
  PAUSED: 0x388,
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

/** Address of the module loaded after this one, with an unmapped page in between. Matches ProcessLoader::LoadNsos. */
export function nextModuleBase(baseVa: bigint, { text, ro, data, bssSize }: ParsedNsoHeader): bigint {
  const size = Math.max(
    text.memoryOffset + text.decompressedSize,
    ro.memoryOffset + ro.decompressedSize,
    data.memoryOffset + data.decompressedSize + bssSize,
  );
  if (size === 0) return baseVa;
  return ((baseVa + BigInt(size) + PAGE_MASK) & ~PAGE_MASK) + PAGE_SIZE;
}
