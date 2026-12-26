import type { AotCache, CodegenTarget } from './aot_cache';
import { packCodeLayout, readCodeLayout, unpackCodeLayout, type CodeLayout } from './code_parts.ts';

/** Compiled code of one module that stays in browser storage, with what is needed to load pieces of it. */
export interface StoredCode {
  moduleId: string;
  cacheVersion: string;
  tailCall: boolean;
  file: File;
  layout: CodeLayout;
  /** Guest address of each function, in the order of the code. */
  addresses: BigUint64Array;
  /** Non-zero for every function that games have called. All CPU cores write to it. */
  used: Uint8Array;
}

function readAddresses(metadataJson: string): BigUint64Array {
  const { functions } = JSON.parse(metadataJson) as { functions: Array<{ vaddr: string }> };
  const addresses = new BigUint64Array(new SharedArrayBuffer(functions.length * 8));
  for (let i = 0; i < functions.length; i += 1) addresses[i] = BigInt(functions[i]!.vaddr);
  return addresses;
}

/** The loader looks functions up by address, so they have to be in order. */
function isAscending(addresses: BigUint64Array): boolean {
  for (let i = 1; i < addresses.length; i += 1) {
    if (addresses[i]! <= addresses[i - 1]!) return false;
  }
  return true;
}

/** Saves the map of a compiled module. Returns false when the module can't be loaded in pieces. */
export async function storeCodeLayout(
  cache: AotCache,
  moduleId: string,
  target: CodegenTarget,
  code: Uint8Array,
  metadataJson: string,
): Promise<boolean> {
  try {
    const addresses = readAddresses(metadataJson);
    if (!isAscending(addresses)) return false;
    const layout = readCodeLayout(code, addresses.length);
    await cache.writeExtra(moduleId, target.cacheVersion, 'layout', packCodeLayout(layout));
    return true;
  } catch {
    return false;
  }
}

export async function openStoredCode(
  cache: AotCache,
  moduleId: string,
  target: CodegenTarget,
): Promise<StoredCode | null> {
  const [module, packedLayout, usedBytes] = await Promise.all([
    cache.openModule(moduleId, target.cacheVersion),
    cache.readExtra(moduleId, target.cacheVersion, 'layout'),
    cache.readExtra(moduleId, target.cacheVersion, 'used'),
  ]);
  if (!module || !packedLayout) return null;
  const layout = unpackCodeLayout(packedLayout);
  const addresses = readAddresses(module.metadataJson);
  if (!layout || layout.guestCount !== addresses.length) return null;
  if (layout.offsets[layout.types.length]! > module.file.size) return null;

  const used = new Uint8Array(new SharedArrayBuffer(layout.guestCount));
  if (usedBytes?.byteLength === used.length) used.set(new Uint8Array(usedBytes));
  return {
    moduleId,
    cacheVersion: target.cacheVersion,
    tailCall: target.tailCallOtherModules,
    file: module.file,
    layout,
    addresses,
    used,
  };
}
