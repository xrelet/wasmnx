// Minimal LibHac key compaction + local browser persistence for Switch keys and Firmware ZIPs.
// SECURITY: Never prints, logs, or exposes raw key hex bytes in summaries or errors.

export const LIBHAC_DERIVATION_SOURCES = [
  'aes_kek_generation_source',
  'aes_key_generation_source',
  'header_kek_source',
  'header_key_source',
  'titlekek_source',
  'key_area_key_application_source',
  'key_area_key_ocean_source',
  'key_area_key_system_source',
] as const;

export const MAX_BUILT_IN_MASTER_KEY_GEN = 0x16;
export const MAX_SUPPORTED_MASTER_KEY_GEN = 0x1f;

export interface ProdKeysCompactionResult {
  compactedText: string;
  rootKeyNames: string[];
  rootKeyCount: number;
  inputKeyCount: number;
  highestMasterKeyGen: number | null;
  derivedGenerationsEstimate: number;
  compacted: boolean;
}

export interface TitleKeysSaveResult {
  addedCount: number;
  totalCount: number;
  mergedText: string;
}

export type KeyVaultStorageBackend = 'indexeddb' | 'memory';
export type FirmwareVaultStorageBackend = 'opfs' | 'indexeddb' | 'memory';

export interface VaultSummary {
  storageBackend: KeyVaultStorageBackend;
  firmwareBackend: FirmwareVaultStorageBackend;
  keysPersisted: boolean;
  prodKeysFileName: string | null;
  rootKeyCount: number;
  rootKeyNames: readonly string[];
  inputKeyCount: number;
  highestMasterKeyGen: number | null;
  derivedGenerationsEstimate: number;
  titleKeyCount: number;
  titleKeysFileName: string | null;
  firmwarePersisted: boolean;
  firmwareFileName: string | null;
  firmwareByteLength: number;
}

export interface HydratedVaultData {
  prodKeysText: string;
  titleKeysText: string;
  firmwareBytes: Uint8Array | null;
  summary: VaultSummary;
}

interface StoredProdKeysRecord {
  key: 'prod-keys';
  fileName: string;
  compactedText: string;
  rootKeyNames: string[];
  rootKeyCount: number;
  inputKeyCount: number;
  highestMasterKeyGen: number | null;
  derivedGenerationsEstimate: number;
  savedAtIso: string;
}

interface StoredTitleKeysRecord {
  key: 'title-keys';
  fileName: string;
  mergedText: string;
  count: number;
  savedAtIso: string;
}

interface StoredFirmwareMeta {
  fileName: string;
  byteLength: number;
  savedAtIso: string;
}

interface StoredFirmwareMetaRecord extends StoredFirmwareMeta {
  key: 'firmware-meta';
}

interface StoredFirmwareBlobRecord {
  key: 'firmware-blob';
  bytes: ArrayBuffer;
}

const VAULT_IDB_NAME = 'wasmnx-vault-v1';
const VAULT_IDB_STORE = 'kv';
const VAULT_OPFS_DIR = 'wasmnx-vault-v1';
const OPFS_FW_FILE = 'firmware.zip';
const OPFS_FW_META = 'firmware.meta.json';

function hex2(n: number): string {
  return n.toString(16).padStart(2, '0');
}

function stripInlineComment(raw: string): string {
  const hashIdx = raw.indexOf('#');
  const semiIdx = raw.indexOf(';');
  let cut = raw.length;
  if (hashIdx >= 0 && hashIdx < cut) cut = hashIdx;
  if (semiIdx >= 0 && semiIdx < cut) cut = semiIdx;
  return raw.slice(0, cut).trim();
}

function isNonZeroHex(hex: string): boolean {
  return /[^0]/.test(hex);
}

function parseIndexedSuffix(name: string, prefix: string): number | null {
  if (!name.startsWith(prefix) || name.length !== prefix.length + 2) {
    return null;
  }
  const suffix = name.slice(prefix.length);
  if (!/^[0-9a-f]{2}$/.test(suffix)) {
    return null;
  }
  const idx = Number.parseInt(suffix, 16);
  return idx <= MAX_SUPPORTED_MASTER_KEY_GEN ? idx : null;
}

export function parseTitleKeysText(rawText: string): Map<string, string> {
  const result = new Map<string, string>();
  for (const rawLine of rawText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) {
      continue;
    }
    const eq = line.indexOf('=');
    if (eq <= 0) {
      continue;
    }
    const rightsId = line.slice(0, eq).trim().toLowerCase();
    const titleKey = stripInlineComment(line.slice(eq + 1)).toLowerCase();
    if (/^[0-9a-f]{32}$/.test(rightsId) && /^[0-9a-f]{32}$/.test(titleKey)) {
      result.set(rightsId, titleKey);
    }
  }
  return result;
}

export function serializeTitleKeysMap(entries: ReadonlyMap<string, string>): string {
  if (entries.size === 0) {
    return '';
  }
  const sorted = Array.from(entries.entries()).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `${sorted.map(([rid, key]) => `${rid} = ${key}`).join('\n')}\n`;
}

export function isLikelyTitleKeysText(rawText: string): boolean {
  let titleEntries = 0;
  let namedEntries = 0;
  for (const rawLine of rawText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) {
      continue;
    }
    const eq = line.indexOf('=');
    if (eq <= 0) {
      continue;
    }
    const name = line.slice(0, eq).trim().toLowerCase();
    const value = stripInlineComment(line.slice(eq + 1)).toLowerCase();
    if (!/^(?:[0-9a-f]{2})+$/.test(value) || value.length < 32) {
      continue;
    }
    if (/^[0-9a-f]{32}$/.test(name) && value.length === 32) {
      titleEntries += 1;
    } else if (/^[a-z0-9_]+$/.test(name)) {
      namedEntries += 1;
    }
  }
  return titleEntries > 0 && namedEntries === 0;
}

export function compactProdKeysText(rawText: string): ProdKeysCompactionResult {
  const parsed = new Map<string, string>();
  for (const rawLine of rawText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) {
      continue;
    }
    const eq = line.indexOf('=');
    if (eq <= 0) {
      continue;
    }
    const name = line.slice(0, eq).trim().toLowerCase();
    const value = stripInlineComment(line.slice(eq + 1)).toLowerCase();
    if (/^[a-z0-9_]+$/.test(name) && /^(?:[0-9a-f]{2})+$/.test(value) && value.length >= 32) {
      parsed.set(name, value);
    }
  }

  const inputKeyCount = parsed.size;
  if (inputKeyCount === 0) {
    return {
      compactedText: '',
      rootKeyNames: [],
      rootKeyCount: 0,
      inputKeyCount: 0,
      highestMasterKeyGen: null,
      derivedGenerationsEstimate: 0,
      compacted: false,
    };
  }

  const allSourcesPresent = LIBHAC_DERIVATION_SOURCES.every((srcName) => {
    const val = parsed.get(srcName);
    return typeof val === 'string' && isNonZeroHex(val);
  });

  const masterKeyGens: number[] = [];
  for (const [name, value] of parsed) {
    const idx = parseIndexedSuffix(name, 'master_key_');
    if (idx !== null && value.length === 32 && isNonZeroHex(value)) {
      masterKeyGens.push(idx);
    }
  }
  masterKeyGens.sort((a, b) => a - b);

  let highestVectorGen: number | null = null;
  const extraHighMasterGens: number[] = [];
  for (const gen of masterKeyGens) {
    if (gen <= MAX_BUILT_IN_MASTER_KEY_GEN) {
      highestVectorGen = gen;
    } else {
      extraHighMasterGens.push(gen);
    }
  }

  const highestMasterKeyGen = masterKeyGens.length > 0 ? masterKeyGens[masterKeyGens.length - 1]! : null;
  const kept: Array<[string, string]> = [];
  const keptNames = new Set<string>();
  const addIfPresent = (name: string): void => {
    if (keptNames.has(name)) return;
    const val = parsed.get(name);
    if (val !== undefined) {
      keptNames.add(name);
      kept.push([name, val]);
    }
  };

  if (allSourcesPresent && highestVectorGen !== null) {
    for (const srcName of LIBHAC_DERIVATION_SOURCES) {
      addIfPresent(srcName);
    }
    addIfPresent(`master_key_${hex2(highestVectorGen)}`);
    for (const gen of extraHighMasterGens) {
      addIfPresent(`master_key_${hex2(gen)}`);
    }
    addIfPresent('xci_header_key');
    if (parsed.has('eticket_rsa_keypair')) {
      addIfPresent('eticket_rsa_keypair');
    } else if (parsed.has('eticket_extended_kek') && parsed.has('eticket_rsa_kek')) {
      addIfPresent('eticket_extended_kek');
      addIfPresent('eticket_rsa_kek');
    }

    return {
      compactedText: `${kept.map(([k, v]) => `${k} = ${v}`).join('\n')}\n`,
      rootKeyNames: kept.map(([k]) => k),
      rootKeyCount: kept.length,
      inputKeyCount,
      highestMasterKeyGen,
      derivedGenerationsEstimate: highestVectorGen + 1 + extraHighMasterGens.length,
      compacted: true,
    };
  }

  // Stripped/partial prod.keys fallback: preserve minimum required explicit keys
  addIfPresent('header_key');
  for (const srcName of LIBHAC_DERIVATION_SOURCES) {
    addIfPresent(srcName);
  }

  const indexedPrefixes = [
    'master_key_',
    'titlekek_',
    'key_area_key_application_',
    'key_area_key_ocean_',
    'key_area_key_system_',
  ] as const;

  const coveredGens = new Set<number>();
  if (highestVectorGen !== null) {
    for (let g = 0; g <= highestVectorGen; g += 1) {
      coveredGens.add(g);
    }
  }

  for (const prefix of indexedPrefixes) {
    const matched: number[] = [];
    for (const name of parsed.keys()) {
      const idx = parseIndexedSuffix(name, prefix);
      if (idx !== null) {
        matched.push(idx);
      }
    }
    matched.sort((a, b) => a - b);
    for (const idx of matched) {
      addIfPresent(`${prefix}${hex2(idx)}`);
      coveredGens.add(idx);
    }
  }
  addIfPresent('xci_header_key');
  if (parsed.has('eticket_rsa_keypair')) {
    addIfPresent('eticket_rsa_keypair');
  } else if (parsed.has('eticket_extended_kek') && parsed.has('eticket_rsa_kek')) {
    addIfPresent('eticket_extended_kek');
    addIfPresent('eticket_rsa_kek');
  }

  return {
    compactedText: kept.length > 0 ? `${kept.map(([k, v]) => `${k} = ${v}`).join('\n')}\n` : '',
    rootKeyNames: kept.map(([k]) => k),
    rootKeyCount: kept.length,
    inputKeyCount,
    highestMasterKeyGen,
    derivedGenerationsEstimate: coveredGens.size,
    compacted: false,
  };
}

export class KeyVault {
  #storageBackend: KeyVaultStorageBackend = 'memory';
  #firmwareBackend: FirmwareVaultStorageBackend = 'memory';
  #db: IDBDatabase | null = null;
  #opfsDir: FileSystemDirectoryHandle | null = null;
  #memKv = new Map<string, unknown>();
  #memFirmware: { meta: StoredFirmwareMeta; bytes: Uint8Array } | null = null;
  #initPromise: Promise<void> | null = null;

  #prodRecord: StoredProdKeysRecord | null = null;
  #titleRecord: StoredTitleKeysRecord | null = null;
  #firmwareMeta: StoredFirmwareMeta | null = null;

  async init(): Promise<void> {
    if (this.#initPromise) {
      return this.#initPromise;
    }
    this.#initPromise = this.#initInternal();
    return this.#initPromise;
  }

  async #initInternal(): Promise<void> {
    if (typeof indexedDB !== 'undefined') {
      try {
        this.#db = await this.#openIdb();
        this.#storageBackend = 'indexeddb';
      } catch {
        this.#db = null;
        this.#storageBackend = 'memory';
      }
    } else {
      this.#storageBackend = 'memory';
    }

    if (
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.getDirectory === 'function'
    ) {
      try {
        const root = await navigator.storage.getDirectory();
        this.#opfsDir = await root.getDirectoryHandle(VAULT_OPFS_DIR, { create: true });
        this.#firmwareBackend = 'opfs';
      } catch {
        this.#opfsDir = null;
        this.#firmwareBackend = this.#db ? 'indexeddb' : 'memory';
      }
    } else {
      this.#firmwareBackend = this.#db ? 'indexeddb' : 'memory';
    }
  }

  #openIdb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(VAULT_IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(VAULT_IDB_STORE)) {
          db.createObjectStore(VAULT_IDB_STORE, { keyPath: 'key' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('Failed to open WasmNX key vault database'));
    });
  }

  async #kvGet<T>(key: string): Promise<T | null> {
    if (this.#db) {
      return new Promise((resolve, reject) => {
        const tx = this.#db!.transaction(VAULT_IDB_STORE, 'readonly');
        const req = tx.objectStore(VAULT_IDB_STORE).get(key);
        req.onsuccess = () => resolve((req.result as T | undefined) ?? null);
        req.onerror = () => reject(req.error);
      });
    }
    return (this.#memKv.get(key) as T | undefined) ?? null;
  }

  async #kvPut<T extends { key: string }>(record: T): Promise<void> {
    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }
    this.#memKv.set(record.key, record);
  }

  async #kvDelete(key: string): Promise<void> {
    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(VAULT_IDB_STORE, 'readwrite');
        tx.objectStore(VAULT_IDB_STORE).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }
    this.#memKv.delete(key);
  }

  async saveProdKeys(fileName: string, rawText: string): Promise<ProdKeysCompactionResult> {
    await this.init();
    const compacted = compactProdKeysText(rawText);
    if (compacted.rootKeyCount === 0) {
      return compacted;
    }

    const record: StoredProdKeysRecord = {
      key: 'prod-keys',
      fileName,
      compactedText: compacted.compactedText,
      rootKeyNames: [...compacted.rootKeyNames],
      rootKeyCount: compacted.rootKeyCount,
      inputKeyCount: compacted.inputKeyCount,
      highestMasterKeyGen: compacted.highestMasterKeyGen,
      derivedGenerationsEstimate: compacted.derivedGenerationsEstimate,
      savedAtIso: new Date().toISOString(),
    };
    await this.#kvPut(record);
    this.#prodRecord = record;
    return compacted;
  }

  async saveTitleKeys(fileName: string, rawText: string): Promise<TitleKeysSaveResult> {
    await this.init();
    const incoming = parseTitleKeysText(rawText);
    if (incoming.size === 0) {
      const existingCount = this.#titleRecord?.count ?? 0;
      return {
        addedCount: 0,
        totalCount: existingCount,
        mergedText: this.#titleRecord?.mergedText ?? '',
      };
    }

    const existing = this.#titleRecord ?? (await this.#kvGet<StoredTitleKeysRecord>('title-keys'));
    const merged = existing ? parseTitleKeysText(existing.mergedText) : new Map<string, string>();
    for (const [rid, key] of incoming) {
      merged.set(rid, key);
    }

    const mergedText = serializeTitleKeysMap(merged);
    const record: StoredTitleKeysRecord = {
      key: 'title-keys',
      fileName,
      mergedText,
      count: merged.size,
      savedAtIso: new Date().toISOString(),
    };
    await this.#kvPut(record);
    this.#titleRecord = record;

    return {
      addedCount: incoming.size,
      totalCount: merged.size,
      mergedText,
    };
  }

  async saveFirmware(fileName: string, bytes: Uint8Array): Promise<void> {
    await this.init();
    const meta: StoredFirmwareMeta = {
      fileName,
      byteLength: bytes.byteLength,
      savedAtIso: new Date().toISOString(),
    };

    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      const zipHandle = await this.#opfsDir.getFileHandle(OPFS_FW_FILE, { create: true });
      const zipStream = await zipHandle.createWritable();
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await zipStream.write(copy);
      await zipStream.close();

      const metaHandle = await this.#opfsDir.getFileHandle(OPFS_FW_META, { create: true });
      const metaStream = await metaHandle.createWritable();
      await metaStream.write(JSON.stringify(meta));
      await metaStream.close();
      this.#firmwareMeta = meta;
      return;
    }

    if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      const bufCopy = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(bufCopy).set(bytes);
      await this.#kvPut<StoredFirmwareBlobRecord>({ key: 'firmware-blob', bytes: bufCopy });
      await this.#kvPut<StoredFirmwareMetaRecord>({ key: 'firmware-meta', ...meta });
      this.#firmwareMeta = meta;
      return;
    }

    const memCopy = new Uint8Array(bytes.byteLength);
    memCopy.set(bytes);
    this.#memFirmware = { meta, bytes: memCopy };
    this.#firmwareMeta = meta;
  }

  async loadHydrated(): Promise<HydratedVaultData> {
    await this.init();
    this.#prodRecord = await this.#kvGet<StoredProdKeysRecord>('prod-keys');
    this.#titleRecord = await this.#kvGet<StoredTitleKeysRecord>('title-keys');

    let firmwareBytes: Uint8Array | null = null;
    this.#firmwareMeta = null;

    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      try {
        const zipHandle = await this.#opfsDir.getFileHandle(OPFS_FW_FILE);
        const zipFile = await zipHandle.getFile();
        firmwareBytes = new Uint8Array(await zipFile.arrayBuffer());
        try {
          const metaHandle = await this.#opfsDir.getFileHandle(OPFS_FW_META);
          const metaText = await (await metaHandle.getFile()).text();
          this.#firmwareMeta = JSON.parse(metaText) as StoredFirmwareMeta;
        } catch {
          this.#firmwareMeta = {
            fileName: OPFS_FW_FILE,
            byteLength: firmwareBytes.byteLength,
            savedAtIso: new Date(zipFile.lastModified).toISOString(),
          };
        }
      } catch {
        firmwareBytes = null;
        this.#firmwareMeta = null;
      }
    } else if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      const blobRec = await this.#kvGet<StoredFirmwareBlobRecord>('firmware-blob');
      const metaRec = await this.#kvGet<StoredFirmwareMetaRecord>('firmware-meta');
      if (blobRec && blobRec.bytes.byteLength > 0) {
        firmwareBytes = new Uint8Array(blobRec.bytes);
        this.#firmwareMeta = metaRec
          ? {
              fileName: metaRec.fileName,
              byteLength: metaRec.byteLength,
              savedAtIso: metaRec.savedAtIso,
            }
          : {
              fileName: OPFS_FW_FILE,
              byteLength: firmwareBytes.byteLength,
              savedAtIso: new Date().toISOString(),
            };
      }
    } else if (this.#memFirmware) {
      firmwareBytes = new Uint8Array(this.#memFirmware.bytes);
      this.#firmwareMeta = this.#memFirmware.meta;
    }

    return {
      prodKeysText: this.#prodRecord?.compactedText ?? '',
      titleKeysText: this.#titleRecord?.mergedText ?? '',
      firmwareBytes,
      summary: this.getSummary(),
    };
  }

  async clearKeys(): Promise<void> {
    await this.init();
    await this.#kvDelete('prod-keys');
    await this.#kvDelete('title-keys');
    this.#prodRecord = null;
    this.#titleRecord = null;
  }

  async clearFirmware(): Promise<void> {
    await this.init();
    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      for (const name of [OPFS_FW_FILE, OPFS_FW_META]) {
        try {
          await this.#opfsDir.removeEntry(name);
        } catch {
          // Entry already absent.
        }
      }
    } else if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      await this.#kvDelete('firmware-blob');
      await this.#kvDelete('firmware-meta');
    } else {
      this.#memFirmware = null;
    }
    this.#firmwareMeta = null;
  }

  getSummary(): VaultSummary {
    const prod = this.#prodRecord;
    const title = this.#titleRecord;
    const fw = this.#firmwareMeta;
    return {
      storageBackend: this.#storageBackend,
      firmwareBackend: this.#firmwareBackend,
      keysPersisted: Boolean(prod && prod.rootKeyCount > 0),
      prodKeysFileName: prod?.fileName ?? null,
      rootKeyCount: prod?.rootKeyCount ?? 0,
      rootKeyNames: prod ? [...prod.rootKeyNames] : [],
      inputKeyCount: prod?.inputKeyCount ?? 0,
      highestMasterKeyGen: prod?.highestMasterKeyGen ?? null,
      derivedGenerationsEstimate: prod?.derivedGenerationsEstimate ?? 0,
      titleKeyCount: title?.count ?? 0,
      titleKeysFileName: title?.fileName ?? null,
      firmwarePersisted: Boolean(fw && fw.byteLength > 0),
      firmwareFileName: fw?.fileName ?? null,
      firmwareByteLength: fw?.byteLength ?? 0,
    };
  }
}
