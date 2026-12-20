export interface SavedTitleSummary {
  titleId: string;
  updatedAtIso: string;
  fileCount: number;
  totalBytes: number;
}

interface StoredSaveRecord {
  titleId: string;
  updatedAtIso: string;
  fileCount: number;
  totalBytes: number;
  archive: ArrayBuffer;
}

const SAVE_DB_NAME = 'wasmnx-savedata-v1';
const SAVE_DB_STORE = 'saves';
const SAVE_MAGIC = 'WXSAVE01';

function normalizeSaveTitleId(titleId: string | bigint): string {
  if (typeof titleId === 'bigint') {
    return titleId.toString(16).toUpperCase().padStart(16, '0');
  }
  return titleId.trim().replace(/^0x/i, '').toUpperCase().padStart(16, '0');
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

  async load(titleId: string | bigint): Promise<Uint8Array | null> {
    await this.init();
    const key = normalizeSaveTitleId(titleId);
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

  async save(titleId: string | bigint, archiveBytes: Uint8Array): Promise<SavedTitleSummary> {
    await this.init();
    const key = normalizeSaveTitleId(titleId);
    const { fileCount, totalBytes } = inspectSaveArchive(archiveBytes);
    const copy = new ArrayBuffer(archiveBytes.byteLength);
    new Uint8Array(copy).set(archiveBytes);
    const rec: StoredSaveRecord = {
      titleId: key,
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
      this.#memoryStore.set(key, rec);
    }

    return {
      titleId: rec.titleId,
      updatedAtIso: rec.updatedAtIso,
      fileCount: rec.fileCount,
      totalBytes: rec.totalBytes,
    };
  }

  async remove(titleId: string | bigint): Promise<void> {
    await this.init();
    const key = normalizeSaveTitleId(titleId);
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
      .map((r) => ({
        titleId: r.titleId,
        updatedAtIso: r.updatedAtIso,
        fileCount: r.fileCount,
        totalBytes: r.totalBytes,
      }))
      .sort((a, b) => b.updatedAtIso.localeCompare(a.updatedAtIso));
  }
}
