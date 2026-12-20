export interface SavedTitleSummary {
  storageKey: string;
  titleId: string;
  accountUid: string | null;
  updatedAtIso: string;
  fileCount: number;
  totalBytes: number;
}

interface StoredSaveRecord {
  titleId: string; // Primary keyPath in IndexedDB: "<TITLE_ID>" or "<TITLE_ID>:<ACCOUNT_UID>"
  baseTitleId?: string;
  accountUid?: string | null;
  updatedAtIso: string;
  fileCount: number;
  totalBytes: number;
  archive: ArrayBuffer;
}

const SAVE_DB_NAME = 'wasmnx-savedata-v1';
const SAVE_DB_STORE = 'saves';
const SAVE_MAGIC = 'WXSAVE01';

export function isSystemSaveTitleId(titleId: string): boolean {
  return titleId.trim().replace(/^0x/i, '').toUpperCase().padStart(16, '0').startsWith('010000000000');
}

export function normalizeSaveAccountUid(uid: string | null | undefined): string | null {
  if (typeof uid !== 'string') return null;
  const cleaned = uid.trim().replace(/^0x/i, '').replace(/-/g, '').toUpperCase();
  if (!/^[0-9A-F]{32}$/.test(cleaned) || /^0+$/.test(cleaned)) {
    return null;
  }
  return cleaned;
}

function normalizeSaveTitleId(titleId: string | bigint): string {
  if (typeof titleId === 'bigint') {
    return titleId.toString(16).toUpperCase().padStart(16, '0');
  }
  return titleId.trim().replace(/^0x/i, '').toUpperCase().padStart(16, '0');
}

export function makeSaveStorageKey(
  titleIdOrKey: string | bigint,
  accountUid?: string | null,
): string {
  if (typeof titleIdOrKey === 'string' && titleIdOrKey.includes(':')) {
    const colon = titleIdOrKey.indexOf(':');
    const tid = normalizeSaveTitleId(titleIdOrKey.slice(0, colon));
    const embeddedUid = normalizeSaveAccountUid(titleIdOrKey.slice(colon + 1));
    const finalUid =
      accountUid !== undefined ? normalizeSaveAccountUid(accountUid) : embeddedUid;
    if (finalUid && !isSystemSaveTitleId(tid)) {
      return `${tid}:${finalUid}`;
    }
    return tid;
  }
  const tid = normalizeSaveTitleId(titleIdOrKey);
  const normUid = normalizeSaveAccountUid(accountUid);
  if (normUid && !isSystemSaveTitleId(tid)) {
    return `${tid}:${normUid}`;
  }
  return tid;
}

export function parseSaveStorageKey(rawKey: string): {
  storageKey: string;
  titleId: string;
  accountUid: string | null;
} {
  const colon = rawKey.indexOf(':');
  if (colon >= 0) {
    const tid = normalizeSaveTitleId(rawKey.slice(0, colon));
    const uid = normalizeSaveAccountUid(rawKey.slice(colon + 1));
    if (uid && !isSystemSaveTitleId(tid)) {
      return { storageKey: `${tid}:${uid}`, titleId: tid, accountUid: uid };
    }
    return { storageKey: tid, titleId: tid, accountUid: null };
  }
  const tid = normalizeSaveTitleId(rawKey);
  return { storageKey: tid, titleId: tid, accountUid: null };
}

export function inspectSaveArchive(bytes: Uint8Array): { fileCount: number; totalBytes: number } {
  if (bytes.byteLength < 16) {
    return { fileCount: 0, totalBytes: bytes.byteLength };
  }
  const magic = String.fromCharCode(...bytes.subarray(0, 8));
  if (magic !== SAVE_MAGIC) {
    return { fileCount: 0, totalBytes: bytes.byteLength };
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8;
  const dirCount = dv.getUint32(off, true);
  off += 4;
  for (let i = 0; i < dirCount && off + 4 <= bytes.byteLength; i += 1) {
    const len = dv.getUint32(off, true);
    off += 4 + len;
  }
  if (off + 4 > bytes.byteLength) {
    return { fileCount: 0, totalBytes: 0 };
  }
  const fileCount = dv.getUint32(off, true);
  off += 4;
  let payloadBytes = 0;
  for (let i = 0; i < fileCount && off + 4 <= bytes.byteLength; i += 1) {
    const pathLen = dv.getUint32(off, true);
    off += 4 + pathLen;
    if (off + 4 > bytes.byteLength) break;
    const dataLen = dv.getUint32(off, true);
    off += 4 + dataLen;
    payloadBytes += dataLen;
  }
  return { fileCount, totalBytes: payloadBytes };
}

export class SaveDataStore {
  #db: IDBDatabase | null = null;
  #memoryStore = new Map<string, StoredSaveRecord>();
  #initPromise: Promise<void> | null = null;

  async init(): Promise<void> {
    if (this.#initPromise) {
      return this.#initPromise;
    }
    this.#initPromise = this.#initInternal();
    return this.#initPromise;
  }

  async #initInternal(): Promise<void> {
    if (typeof indexedDB === 'undefined') {
      return;
    }
    try {
      this.#db = await new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open(SAVE_DB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(SAVE_DB_STORE)) {
            db.createObjectStore(SAVE_DB_STORE, { keyPath: 'titleId' });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('Failed to open SaveData IndexedDB'));
      });
    } catch {
      this.#db = null;
    }
  }

  async #getRaw(key: string): Promise<Uint8Array | null> {
    if (this.#db) {
      const rec = await new Promise<StoredSaveRecord | undefined>((resolve, reject) => {
        const tx = this.#db!.transaction(SAVE_DB_STORE, 'readonly');
        const req = tx.objectStore(SAVE_DB_STORE).get(key);
        req.onsuccess = () => resolve(req.result as StoredSaveRecord | undefined);
        req.onerror = () => reject(req.error);
      });
      return rec ? new Uint8Array(rec.archive) : null;
    }
    const mem = this.#memoryStore.get(key);
    return mem ? new Uint8Array(mem.archive.slice(0)) : null;
  }

  async load(
    titleIdOrKey: string | bigint,
    accountUid?: string | null,
    options?: { fallbackToLegacy?: boolean },
  ): Promise<Uint8Array | null> {
    await this.init();
    const key = makeSaveStorageKey(titleIdOrKey, accountUid);
    const direct = await this.#getRaw(key);
    if (direct) {
      return direct;
    }
    if (options?.fallbackToLegacy && key.includes(':')) {
      const parsed = parseSaveStorageKey(key);
      return this.#getRaw(parsed.titleId);
    }
    return null;
  }

  async save(
    titleIdOrKey: string | bigint,
    archiveBytes: Uint8Array,
    accountUid?: string | null,
  ): Promise<SavedTitleSummary> {
    await this.init();
    const key = makeSaveStorageKey(titleIdOrKey, accountUid);
    const parsed = parseSaveStorageKey(key);
    const { fileCount, totalBytes } = inspectSaveArchive(archiveBytes);
    const copy = new ArrayBuffer(archiveBytes.byteLength);
    new Uint8Array(copy).set(archiveBytes);
    const rec: StoredSaveRecord = {
      titleId: parsed.storageKey,
      baseTitleId: parsed.titleId,
      accountUid: parsed.accountUid,
      updatedAtIso: new Date().toISOString(),
      fileCount,
      totalBytes,
      archive: copy,
    };

    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(SAVE_DB_STORE, 'readwrite');
        tx.objectStore(SAVE_DB_STORE).put(rec);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } else {
      this.#memoryStore.set(parsed.storageKey, rec);
    }

    return {
      storageKey: parsed.storageKey,
      titleId: parsed.titleId,
      accountUid: parsed.accountUid,
      updatedAtIso: rec.updatedAtIso,
      fileCount: rec.fileCount,
      totalBytes: rec.totalBytes,
    };
  }

  async remove(titleIdOrKey: string | bigint, accountUid?: string | null): Promise<void> {
    await this.init();
    const key = makeSaveStorageKey(titleIdOrKey, accountUid);
    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(SAVE_DB_STORE, 'readwrite');
        tx.objectStore(SAVE_DB_STORE).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } else {
      this.#memoryStore.delete(key);
    }
  }

  async listSummaries(): Promise<SavedTitleSummary[]> {
    await this.init();
    const records: StoredSaveRecord[] = [];
    if (this.#db) {
      const all = await new Promise<StoredSaveRecord[]>((resolve, reject) => {
        const tx = this.#db!.transaction(SAVE_DB_STORE, 'readonly');
        const req = tx.objectStore(SAVE_DB_STORE).getAll();
        req.onsuccess = () => resolve((req.result as StoredSaveRecord[]) ?? []);
        req.onerror = () => reject(req.error);
      });
      records.push(...all);
    } else {
      records.push(...this.#memoryStore.values());
    }
    return records
      .map((r) => {
        const parsed = parseSaveStorageKey(r.titleId);
        return {
          storageKey: parsed.storageKey,
          titleId: parsed.titleId,
          accountUid: parsed.accountUid,
          updatedAtIso: r.updatedAtIso,
          fileCount: r.fileCount,
          totalBytes: r.totalBytes,
        };
      })
      .sort((a, b) => b.updatedAtIso.localeCompare(a.updatedAtIso));
  }
}
