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
  consoleKeypairCount: number;
  compacted: boolean;
}

export interface ProdKeysMergeResult extends ProdKeysCompactionResult {
  addedConsoleKeypairs: number;
  sourceFileNames: string[];
}

export interface TitleKeysSaveResult {
  addedCount: number;
  totalCount: number;
  mergedText: string;
}

export type KeyVaultStorageBackend = 'indexeddb' | 'memory';
export type FirmwareVaultStorageBackend = 'opfs' | 'indexeddb' | 'memory';

/** "Version 23.6.0", or the file name when the archive does not tell its version. */
export function firmwareLabel(vault: VaultSummary): string {
  if (vault.firmwareDisplayVersion) return `Version ${vault.firmwareDisplayVersion}`;
  return vault.firmwareFileName ?? 'Installed';
}

export interface VaultSummary {
  storageBackend: KeyVaultStorageBackend;
  firmwareBackend: FirmwareVaultStorageBackend;
  keysPersisted: boolean;
  prodKeysFileName: string | null;
  prodKeysFileNames: readonly string[];
  consoleKeypairCount: number;
  rootKeyCount: number;
  rootKeyNames: readonly string[];
  inputKeyCount: number;
  highestMasterKeyGen: number | null;
  derivedGenerationsEstimate: number;
  titleKeyCount: number;
  titleKeysFileName: string | null;
  firmwarePersisted: boolean;
  firmwareFileName: string | null;
  firmwareDisplayTitle: string | null;
  firmwareDisplayVersion: string | null;
  firmwareByteLength: number;
}

export interface HydratedVaultData {
  prodKeysText: string;
  titleKeysText: string;
  /** The archive, backed by browser storage where possible so it does not take up memory. */
  firmware: Blob | null;
  summary: VaultSummary;
}

interface StoredProdKeysRecord {
  key: 'prod-keys';
  fileName: string;
  fileNames?: string[];
  consoleKeypairCount?: number;
  compactedText: string;
  rootKeyNames: string[];
  rootKeyCount: number;
  inputKeyCount: number;
  highestMasterKeyGen: number | null;
  derivedGenerationsEstimate: number;
  savedAtIso: string;
}

function prodKeysFileNames(record: StoredProdKeysRecord | null): string[] {
  if (!record) return [];
  return record.fileNames?.length ? [...record.fileNames] : [record.fileName];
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
  displayTitle?: string | null;
  displayVersion?: string | null;
  byteLength: number;
  savedAtIso: string;
}

interface StoredFirmwareMetaRecord extends StoredFirmwareMeta {
  key: 'firmware-meta';
}

interface StoredFirmwareBlobRecord {
  key: 'firmware-blob';
  /** Older versions stored an ArrayBuffer. */
  bytes: Blob | ArrayBuffer;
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
  const rightsIds = [...entries.keys()].sort();
  return `${rightsIds.map((id) => `${id} = ${entries.get(id)}`).join('\n')}\n`;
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
  const consoleKeypairs: string[] = [];
  const consoleKeypairSet = new Set<string>();
  const extendedKeks: string[] = [];
  const extendedKekSet = new Set<string>();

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
    if (!/^[a-z0-9_]+$/.test(name) || !/^(?:[0-9a-f]{2})+$/.test(value) || value.length < 32) {
      continue;
    }
    if (name === 'eticket_rsa_keypair' || name.startsWith('eticket_rsa_keypair_')) {
      if (value.length === 1056 && isNonZeroHex(value) && !consoleKeypairSet.has(value)) {
        consoleKeypairSet.add(value);
        consoleKeypairs.push(value);
      }
      parsed.set(name, value);
      continue;
    }
    if (name === 'eticket_extended_kek' || name.startsWith('eticket_extended_kek_')) {
      if (value.length === 1152 && isNonZeroHex(value) && !extendedKekSet.has(value)) {
        extendedKekSet.add(value);
        extendedKeks.push(value);
      }
      parsed.set(name, value);
      continue;
    }
    parsed.set(name, value);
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
      consoleKeypairCount: 0,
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
  let consoleKeypairCount = consoleKeypairs.length;
  if (consoleKeypairCount === 0 && parsed.has('eticket_rsa_kek')) consoleKeypairCount = extendedKeks.length;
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
  const appendEticketKeys = (): void => {
    if (consoleKeypairs.length > 0) {
      for (let i = 0; i < consoleKeypairs.length; i += 1) {
        const keyName = i === 0 ? 'eticket_rsa_keypair' : `eticket_rsa_keypair_${hex2(i)}`;
        keptNames.add(keyName);
        kept.push([keyName, consoleKeypairs[i]!]);
      }
    }
    if (extendedKeks.length > 0 && parsed.has('eticket_rsa_kek') && consoleKeypairs.length === 0) {
      addIfPresent('eticket_rsa_kek');
      for (let i = 0; i < extendedKeks.length; i += 1) {
        const keyName = i === 0 ? 'eticket_extended_kek' : `eticket_extended_kek_${hex2(i)}`;
        keptNames.add(keyName);
        kept.push([keyName, extendedKeks[i]!]);
      }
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
    appendEticketKeys();

    return {
      compactedText: `${kept.map(([k, v]) => `${k} = ${v}`).join('\n')}\n`,
      rootKeyNames: kept.map(([k]) => k),
      rootKeyCount: kept.length,
      inputKeyCount,
      highestMasterKeyGen,
      derivedGenerationsEstimate: highestVectorGen + 1 + extraHighMasterGens.length,
      consoleKeypairCount,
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
  appendEticketKeys();

  return {
    compactedText: kept.length > 0 ? `${kept.map(([k, v]) => `${k} = ${v}`).join('\n')}\n` : '',
    rootKeyNames: kept.map(([k]) => k),
    rootKeyCount: kept.length,
    inputKeyCount,
    highestMasterKeyGen,
    derivedGenerationsEstimate: coveredGens.size,
    consoleKeypairCount,
    compacted: false,
  };
}

export function mergeProdKeysText(existingText: string, incomingText: string): ProdKeysCompactionResult {
  if (!existingText.trim()) {
    return compactProdKeysText(incomingText);
  }
  const combined = `${existingText.trimEnd()}\n${incomingText}`;
  // Preserve distinct eticket_rsa_keypair / eticket_extended_kek across multiple prod.keys files
  const lines = combined.split(/\r?\n/);
  const normalized: string[] = [];
  let kpIdx = 0;
  let extIdx = 0;
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith(';')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const name = line.slice(0, eq).trim().toLowerCase();
    const val = stripInlineComment(line.slice(eq + 1)).toLowerCase();
    if (name === 'eticket_rsa_keypair' || name.startsWith('eticket_rsa_keypair_')) {
      normalized.push(`eticket_rsa_keypair_${hex2(kpIdx++)} = ${val}`);
    } else if (name === 'eticket_extended_kek' || name.startsWith('eticket_extended_kek_')) {
      normalized.push(`eticket_extended_kek_${hex2(extIdx++)} = ${val}`);
    } else {
      normalized.push(`${name} = ${val}`);
    }
  }
  return compactProdKeysText(normalized.join('\n'));
}

export class KeyVault {
  #storageBackend: KeyVaultStorageBackend = 'memory';
  #firmwareBackend: FirmwareVaultStorageBackend = 'memory';
  #db: IDBDatabase | null = null;
  #opfsDir: FileSystemDirectoryHandle | null = null;
  #memKv = new Map<string, unknown>();
  #memFirmware: { meta: StoredFirmwareMeta; archive: Blob } | null = null;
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

  async saveProdKeys(fileName: string, rawText: string): Promise<ProdKeysMergeResult> {
    await this.init();
    const incomingOnly = compactProdKeysText(rawText);
    if (incomingOnly.rootKeyCount === 0) {
      return { ...incomingOnly, addedConsoleKeypairs: 0, sourceFileNames: [] };
    }

    const existing = this.#prodRecord ?? (await this.#kvGet<StoredProdKeysRecord>('prod-keys'));
    const prevKeypairs = existing
      ? (existing.consoleKeypairCount ??
          existing.rootKeyNames.filter((n) => n === 'eticket_rsa_keypair' || n.startsWith('eticket_rsa_keypair_')).length)
      : 0;
    const merged = existing
      ? mergeProdKeysText(existing.compactedText, rawText)
      : incomingOnly;

    const prevNames = prodKeysFileNames(existing);
    const fileNames = prevNames.includes(fileName) ? [...prevNames] : [...prevNames, fileName];

    const record: StoredProdKeysRecord = {
      key: 'prod-keys',
      fileName: fileNames.length === 1 ? fileNames[0]! : `${fileNames.length} keydumps`,
      fileNames,
      consoleKeypairCount: merged.consoleKeypairCount,
      compactedText: merged.compactedText,
      rootKeyNames: [...merged.rootKeyNames],
      rootKeyCount: merged.rootKeyCount,
      inputKeyCount: incomingOnly.inputKeyCount,
      highestMasterKeyGen: merged.highestMasterKeyGen,
      derivedGenerationsEstimate: merged.derivedGenerationsEstimate,
      savedAtIso: new Date().toISOString(),
    };
    await this.#kvPut(record);
    this.#prodRecord = record;
    return {
      ...merged,
      inputKeyCount: incomingOnly.inputKeyCount,
      addedConsoleKeypairs: Math.max(0, merged.consoleKeypairCount - prevKeypairs),
      sourceFileNames: fileNames,
    };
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

  /** Stores the archive and returns the stored copy. */
  async saveFirmware(
    fileName: string,
    archive: Blob,
    info?: { displayTitle?: string | null; displayVersion?: string | null },
  ): Promise<Blob> {
    await this.init();
    const meta: StoredFirmwareMeta = {
      fileName,
      displayTitle: info?.displayTitle?.trim() || null,
      displayVersion: info?.displayVersion?.trim() || null,
      byteLength: archive.size,
      savedAtIso: new Date().toISOString(),
    };

    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      const zipHandle = await this.#opfsDir.getFileHandle(OPFS_FW_FILE, { create: true });
      const zipStream = await zipHandle.createWritable();
      await zipStream.write(archive);
      await zipStream.close();

      const metaHandle = await this.#opfsDir.getFileHandle(OPFS_FW_META, { create: true });
      const metaStream = await metaHandle.createWritable();
      await metaStream.write(JSON.stringify(meta));
      await metaStream.close();
      this.#firmwareMeta = meta;
      return zipHandle.getFile();
    }

    if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      await this.#kvPut<StoredFirmwareBlobRecord>({ key: 'firmware-blob', bytes: archive });
      await this.#kvPut<StoredFirmwareMetaRecord>({ key: 'firmware-meta', ...meta });
      this.#firmwareMeta = meta;
      const stored = await this.#kvGet<StoredFirmwareBlobRecord>('firmware-blob');
      return stored?.bytes instanceof Blob ? stored.bytes : archive;
    }

    this.#memFirmware = { meta, archive };
    this.#firmwareMeta = meta;
    return archive;
  }

  async updateFirmwareMetadata(
    displayTitle: string | null,
    displayVersion: string | null,
  ): Promise<void> {
    await this.init();
    if (!this.#firmwareMeta) {
      return;
    }
    const nextTitle = displayTitle?.trim() || null;
    const nextVer = displayVersion?.trim() || null;
    if (
      this.#firmwareMeta.displayTitle === nextTitle &&
      this.#firmwareMeta.displayVersion === nextVer
    ) {
      return;
    }
    const meta: StoredFirmwareMeta = {
      ...this.#firmwareMeta,
      displayTitle: nextTitle,
      displayVersion: nextVer,
    };
    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      const metaHandle = await this.#opfsDir.getFileHandle(OPFS_FW_META, { create: true });
      const metaStream = await metaHandle.createWritable();
      await metaStream.write(JSON.stringify(meta));
      await metaStream.close();
    } else if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      await this.#kvPut<StoredFirmwareMetaRecord>({ key: 'firmware-meta', ...meta });
    } else if (this.#memFirmware) {
      this.#memFirmware = { ...this.#memFirmware, meta };
    }
    this.#firmwareMeta = meta;
  }

  async #storedFirmwareBlob(record: StoredFirmwareBlobRecord): Promise<Blob | null> {
    const { bytes } = record;
    const archive = bytes instanceof Blob ? bytes : new Blob([bytes]);
    if (archive.size === 0) return null;
    if (archive !== bytes) {
      await this.#kvPut<StoredFirmwareBlobRecord>({ key: 'firmware-blob', bytes: archive });
    }
    return archive;
  }

  async loadHydrated(): Promise<HydratedVaultData> {
    await this.init();
    this.#prodRecord = await this.#kvGet<StoredProdKeysRecord>('prod-keys');
    this.#titleRecord = await this.#kvGet<StoredTitleKeysRecord>('title-keys');

    let firmware: Blob | null = null;
    this.#firmwareMeta = null;

    if (this.#firmwareBackend === 'opfs' && this.#opfsDir) {
      try {
        const zipHandle = await this.#opfsDir.getFileHandle(OPFS_FW_FILE);
        const zipFile = await zipHandle.getFile();
        firmware = zipFile;
        try {
          const metaHandle = await this.#opfsDir.getFileHandle(OPFS_FW_META);
          const metaText = await (await metaHandle.getFile()).text();
          this.#firmwareMeta = JSON.parse(metaText) as StoredFirmwareMeta;
        } catch {
          this.#firmwareMeta = {
            fileName: OPFS_FW_FILE,
            byteLength: zipFile.size,
            savedAtIso: new Date(zipFile.lastModified).toISOString(),
          };
        }
      } catch {
        firmware = null;
        this.#firmwareMeta = null;
      }
    } else if (this.#firmwareBackend === 'indexeddb' && this.#db) {
      const blobRec = await this.#kvGet<StoredFirmwareBlobRecord>('firmware-blob');
      const metaRec = await this.#kvGet<StoredFirmwareMetaRecord>('firmware-meta');
      firmware = blobRec ? await this.#storedFirmwareBlob(blobRec) : null;
      if (firmware) {
        this.#firmwareMeta = metaRec
          ? {
              fileName: metaRec.fileName,
              displayTitle: metaRec.displayTitle ?? null,
              displayVersion: metaRec.displayVersion ?? null,
              byteLength: metaRec.byteLength,
              savedAtIso: metaRec.savedAtIso,
            }
          : {
              fileName: OPFS_FW_FILE,
              byteLength: firmware.size,
              savedAtIso: new Date().toISOString(),
            };
      }
    } else if (this.#memFirmware) {
      firmware = this.#memFirmware.archive;
      this.#firmwareMeta = this.#memFirmware.meta;
    }

    return {
      prodKeysText: this.#prodRecord?.compactedText ?? '',
      titleKeysText: this.#titleRecord?.mergedText ?? '',
      firmware,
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
    const consoleKeypairCount = prod
      ? (prod.consoleKeypairCount ??
          prod.rootKeyNames.filter(
            (n) =>
              n === 'eticket_rsa_keypair' ||
              n.startsWith('eticket_rsa_keypair_') ||
              n === 'eticket_extended_kek' ||
              n.startsWith('eticket_extended_kek_'),
          ).length)
      : 0;
    return {
      storageBackend: this.#storageBackend,
      firmwareBackend: this.#firmwareBackend,
      keysPersisted: Boolean(prod && prod.rootKeyCount > 0),
      prodKeysFileName: prod?.fileName ?? null,
      prodKeysFileNames: prodKeysFileNames(prod),
      consoleKeypairCount,
      rootKeyCount: prod?.rootKeyCount ?? 0,
      rootKeyNames: prod ? [...prod.rootKeyNames] : [],
      inputKeyCount: prod?.inputKeyCount ?? 0,
      highestMasterKeyGen: prod?.highestMasterKeyGen ?? null,
      derivedGenerationsEstimate: prod?.derivedGenerationsEstimate ?? 0,
      titleKeyCount: title?.count ?? 0,
      titleKeysFileName: title?.fileName ?? null,
      firmwarePersisted: Boolean(fw && fw.byteLength > 0),
      firmwareFileName: fw?.fileName ?? null,
      firmwareDisplayTitle: fw?.displayTitle ?? null,
      firmwareDisplayVersion: fw?.displayVersion ?? null,
      firmwareByteLength: fw?.byteLength ?? 0,
    };
  }
}
