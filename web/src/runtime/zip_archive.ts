/**
 * Zero-dependency ZIP archive reader and writer (Store + Deflate via Web Streams).
 * Compatible with JKSV (minizip), Ryujinx/Yuzu/Eden save zips, and standard OS tools.
 */

export interface ZipReadEntry {
  name: string;
  isDirectory: boolean;
  data: Uint8Array;
  crc32: number;
  method: number;
  uncompressedSize: number;
}

export interface ZipWriteEntry {
  name: string;
  data?: Uint8Array;
  isDirectory?: boolean;
  mtime?: Date;
}

interface CentralDirEntry {
  rawName: string;
  name: string;
  isDirectory: boolean;
  flags: number;
  method: number;
  crc32: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
}

const SIG_LOCAL_HEADER = 0x04034b50;
const SIG_CENTRAL_DIR = 0x02014b50;
const SIG_EOCD = 0x06054b50;
const SIG_ZIP64_EOCD = 0x06064b50;
const SIG_ZIP64_LOCATOR = 0x07064b50;

const FLAG_ENCRYPTED = 0x0001;
const FLAG_UTF8 = 0x0800;

const ARCHIVE_TAIL_BYTES = 256 * 1024;
const MAX_ZIP_ENTRIES = 65536;
const MAX_ZIP_ENTRY_BYTES = 256 * 1024 * 1024; // 256 MiB per file (matches VirtualFileSystem)

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER_UTF8 = new TextDecoder('utf-8', { fatal: false });

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function computeCrc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function normalizeZipEntryName(raw: string): { name: string; isDirectory: boolean } {
  const replaced = raw.replace(/\\/g, '/').replace(/^\/+/, '');
  const isDirectory = replaced.endsWith('/');
  const trimmed = replaced.replace(/\/+$/, '');
  if (trimmed.includes('\0')) {
    throw new Error(`Invalid ZIP entry name containing NUL byte: ${raw}`);
  }
  const parts = trimmed.split('/').filter((p) => p.length > 0 && p !== '.');
  for (const part of parts) {
    if (part === '..') {
      throw new Error(`Unsafe ZIP entry path traversal: ${raw}`);
    }
  }
  const clean = parts.join('/');
  return {
    name: isDirectory && clean.length > 0 ? `${clean}/` : clean,
    isDirectory: isDirectory || clean.length === 0,
  };
}

function findEocdOffset(bytes: Uint8Array): number {
  const minOffset = Math.max(0, bytes.byteLength - 65557);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let off = bytes.byteLength - 22; off >= minOffset; off -= 1) {
    if (dv.getUint32(off, true) === SIG_EOCD) {
      const commentLen = dv.getUint16(off + 20, true);
      if (off + 22 + commentLen === bytes.byteLength) {
        return off;
      }
    }
  }
  return -1;
}

function readU64Safe(dv: DataView, offset: number): number {
  const lo = dv.getUint32(offset, true);
  const hi = dv.getUint32(offset + 4, true);
  return hi * 0x100000000 + lo;
}

interface CentralDirLocation {
  totalEntries: number;
  offset: number;
  size: number;
}

/** Finds the Central Directory. `bytes` is the end of the archive and starts at offset `base` in it. */
function locateCentralDirectory(bytes: Uint8Array, base: number): CentralDirLocation {
  if (bytes.byteLength < 22) {
    throw new Error('Archive is too small to be a valid ZIP file.');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const eocdOff = findEocdOffset(bytes);
  if (eocdOff < 0) {
    throw new Error('ZIP End of Central Directory record not found.');
  }

  let totalEntries = dv.getUint16(eocdOff + 10, true);
  let cdSize = dv.getUint32(eocdOff + 12, true);
  let cdOffset = dv.getUint32(eocdOff + 16, true);

  // Check for ZIP64 EOCD Locator immediately preceding EOCD
  if (
    (totalEntries === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) &&
    eocdOff >= 20 &&
    dv.getUint32(eocdOff - 20, true) === SIG_ZIP64_LOCATOR
  ) {
    const z64Off = readU64Safe(dv, eocdOff - 12) - base;
    if (z64Off >= 0 && z64Off + 56 <= bytes.byteLength && dv.getUint32(z64Off, true) === SIG_ZIP64_EOCD) {
      if (totalEntries === 0xffff) totalEntries = readU64Safe(dv, z64Off + 32);
      if (cdSize === 0xffffffff) cdSize = readU64Safe(dv, z64Off + 40);
      if (cdOffset === 0xffffffff) cdOffset = readU64Safe(dv, z64Off + 48);
    }
  }

  if (totalEntries > MAX_ZIP_ENTRIES) {
    throw new Error(`ZIP archive exceeds maximum entry count (${MAX_ZIP_ENTRIES}).`);
  }
  if (cdOffset < 0 || cdOffset + cdSize > base + bytes.byteLength) {
    throw new Error('ZIP Central Directory bounds are out of range.');
  }
  return { totalEntries, offset: cdOffset, size: cdSize };
}

function parseCentralDirectory(bytes: Uint8Array): CentralDirEntry[] {
  const { totalEntries, offset, size } = locateCentralDirectory(bytes, 0);
  return parseCentralDirectoryEntries(bytes.subarray(offset, offset + size), totalEntries);
}

async function readBlobBytes(blob: Blob, start: number, end: number): Promise<Uint8Array> {
  return new Uint8Array(await blob.slice(start, end).arrayBuffer());
}

/** Reads the Central Directory of an archive on disk without loading the rest of it. */
async function readCentralDirectory(archive: Blob): Promise<CentralDirEntry[]> {
  const base = Math.max(0, archive.size - ARCHIVE_TAIL_BYTES);
  const tail = await readBlobBytes(archive, base, archive.size);
  const { totalEntries, offset, size } = locateCentralDirectory(tail, base);
  const directory =
    offset >= base
      ? tail.subarray(offset - base, offset - base + size)
      : await readBlobBytes(archive, offset, offset + size);
  return parseCentralDirectoryEntries(directory, totalEntries);
}

function parseCentralDirectoryEntries(bytes: Uint8Array, totalEntries: number): CentralDirEntry[] {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const entries: CentralDirEntry[] = [];
  let pos = 0;
  const cdEnd = bytes.byteLength;

  for (let i = 0; i < totalEntries && pos + 46 <= cdEnd; i += 1) {
    if (dv.getUint32(pos, true) !== SIG_CENTRAL_DIR) {
      throw new Error(`Invalid ZIP Central Directory header at offset ${pos}.`);
    }
    const flags = dv.getUint16(pos + 8, true);
    const method = dv.getUint16(pos + 10, true);
    const crc32 = dv.getUint32(pos + 16, true);
    let compressedSize = dv.getUint32(pos + 20, true);
    let uncompressedSize = dv.getUint32(pos + 24, true);
    const nameLen = dv.getUint16(pos + 28, true);
    const extraLen = dv.getUint16(pos + 30, true);
    const commentLen = dv.getUint16(pos + 32, true);
    const extAttrs = dv.getUint32(pos + 38, true);
    let localHeaderOffset = dv.getUint32(pos + 42, true);

    const nameStart = pos + 46;
    const extraStart = nameStart + nameLen;
    const nextPos = extraStart + extraLen + commentLen;
    if (nextPos > cdEnd) {
      throw new Error('Truncated ZIP Central Directory entry.');
    }

    const rawName = TEXT_DECODER_UTF8.decode(bytes.subarray(nameStart, nameStart + nameLen));

    // Parse ZIP64 extra field (tag 0x0001) when 32-bit fields use 0xFFFFFFFF sentinel
    if (
      compressedSize === 0xffffffff ||
      uncompressedSize === 0xffffffff ||
      localHeaderOffset === 0xffffffff
    ) {
      let ex = extraStart;
      const exEnd = extraStart + extraLen;
      while (ex + 4 <= exEnd) {
        const tag = dv.getUint16(ex, true);
        const sz = dv.getUint16(ex + 2, true);
        ex += 4;
        if (ex + sz > exEnd) break;
        if (tag === 0x0001) {
          let cursor = ex;
          if (uncompressedSize === 0xffffffff && cursor + 8 <= ex + sz) {
            uncompressedSize = readU64Safe(dv, cursor);
            cursor += 8;
          }
          if (compressedSize === 0xffffffff && cursor + 8 <= ex + sz) {
            compressedSize = readU64Safe(dv, cursor);
            cursor += 8;
          }
          if (localHeaderOffset === 0xffffffff && cursor + 8 <= ex + sz) {
            localHeaderOffset = readU64Safe(dv, cursor);
          }
          break;
        }
        ex += sz;
      }
    }

    const norm = normalizeZipEntryName(rawName);
    const dosDirBit = (extAttrs & 0x10) !== 0 && uncompressedSize === 0;
    entries.push({
      rawName,
      name: norm.name,
      isDirectory: norm.isDirectory || dosDirBit,
      flags,
      method,
      crc32,
      compressedSize,
      uncompressedSize,
      localHeaderOffset,
    });

    pos = nextPos;
  }

  return entries;
}

/**
 * Synchronously lists normalized entry paths from a ZIP Central Directory without decompressing.
 * Returns null if the bytes are not a valid ZIP archive.
 */
export function listZipEntryNames(bytes: Uint8Array): string[] | null {
  try {
    return parseCentralDirectory(bytes)
      .map((e) => e.name)
      .filter((name) => name.length > 0);
  } catch {
    return null;
  }
}

async function runWebTransform(
  input: Uint8Array,
  stream: TransformStream<Uint8Array, Uint8Array>,
): Promise<Uint8Array> {
  const writer = stream.writable.getWriter();
  const reader = stream.readable.getReader();

  // Feed input concurrently while draining output so large buffers never deadlock.
  const writePromise = (async () => {
    try {
      await writer.write(new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
      await writer.close();
    } catch {
      // Errors surface via reader.read() as well.
    }
  })();

  const chunks: Uint8Array[] = [];
  let totalLength = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      totalLength += value.byteLength;
    }
  }
  await writePromise;

  const out = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

async function inflateRaw(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser lacks DecompressionStream("deflate-raw") for compressed ZIP entries.');
  }
  const ds = new DecompressionStream('deflate-raw') as unknown as TransformStream<
    Uint8Array,
    Uint8Array
  >;
  return runWebTransform(compressed, ds);
}

async function deflateRaw(raw: Uint8Array): Promise<Uint8Array | null> {
  if (typeof CompressionStream === 'undefined') {
    return null;
  }
  try {
    const cs = new CompressionStream('deflate-raw') as unknown as TransformStream<
      Uint8Array,
      Uint8Array
    >;
    return await runWebTransform(raw, cs);
  } catch {
    return null;
  }
}

export async function readZipEntries(bytes: Uint8Array): Promise<ZipReadEntry[]> {
  const cdEntries = parseCentralDirectory(bytes);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const results: ZipReadEntry[] = [];

  for (const entry of cdEntries) {
    if (!entry.name) {
      continue;
    }
    if ((entry.flags & FLAG_ENCRYPTED) !== 0) {
      throw new Error(`Encrypted ZIP entry is not supported: ${entry.name}`);
    }
    if (entry.uncompressedSize > MAX_ZIP_ENTRY_BYTES) {
      throw new Error(`ZIP entry exceeds 256 MiB limit: ${entry.name}`);
    }

    if (entry.isDirectory) {
      results.push({
        name: entry.name.endsWith('/') ? entry.name : `${entry.name}/`,
        isDirectory: true,
        data: new Uint8Array(0),
        crc32: 0,
        method: entry.method,
        uncompressedSize: 0,
      });
      continue;
    }

    const lh = entry.localHeaderOffset;
    if (lh < 0 || lh + 30 > bytes.byteLength || dv.getUint32(lh, true) !== SIG_LOCAL_HEADER) {
      throw new Error(`Invalid local file header for ZIP entry: ${entry.name}`);
    }
    const localNameLen = dv.getUint16(lh + 26, true);
    const localExtraLen = dv.getUint16(lh + 28, true);
    const dataStart = lh + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > bytes.byteLength) {
      throw new Error(`Truncated payload for ZIP entry: ${entry.name}`);
    }

    const compressedSlice = bytes.subarray(dataStart, dataEnd);
    let data: Uint8Array;
    if (entry.method === 0) {
      data = compressedSlice.slice();
    } else if (entry.method === 8) {
      data = await inflateRaw(compressedSlice);
    } else {
      throw new Error(
        `Unsupported ZIP compression method ${entry.method} for entry: ${entry.name}`,
      );
    }

    if (data.byteLength !== entry.uncompressedSize) {
      throw new Error(
        `ZIP size mismatch for ${entry.name}: expected ${entry.uncompressedSize}, got ${data.byteLength}`,
      );
    }
    const actualCrc = computeCrc32(data);
    if (actualCrc !== entry.crc32) {
      throw new Error(
        `ZIP CRC-32 mismatch for ${entry.name}: expected 0x${entry.crc32.toString(16)}, got 0x${actualCrc.toString(16)}`,
      );
    }

    results.push({
      name: entry.name,
      isDirectory: false,
      data,
      crc32: actualCrc,
      method: entry.method,
      uncompressedSize: data.byteLength,
    });
  }

  return results;
}

function encodeDosDateTime(date: Date): { dosTime: number; dosDate: number } {
  const year = Math.min(2107, Math.max(1980, date.getFullYear()));
  const month = date.getMonth() + 1;
  const day = date.getDate();
  const hours = date.getHours();
  const minutes = date.getMinutes();
  const seconds = Math.floor(date.getSeconds() / 2);
  const dosTime = ((hours & 0x1f) << 11) | ((minutes & 0x3f) << 5) | (seconds & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);
  return { dosTime, dosDate };
}

export async function writeZipArchive(entries: readonly ZipWriteEntry[]): Promise<Uint8Array> {
  interface PreparedEntry {
    nameBytes: Uint8Array;
    payload: Uint8Array;
    uncompressedSize: number;
    crc32: number;
    method: number;
    dosTime: number;
    dosDate: number;
    externalAttrs: number;
    localOffset: number;
  }

  const prepared: PreparedEntry[] = [];
  let localSectionBytes = 0;
  let centralDirBytes = 0;

  for (const item of entries) {
    const norm = normalizeZipEntryName(item.name);
    const isDir = Boolean(item.isDirectory || norm.isDirectory);
    if (!norm.name) continue;
    let finalName = norm.name;
    if (!isDir) finalName = finalName.replace(/\/+$/, '');
    else if (!finalName.endsWith('/')) finalName += '/';
    const nameBytes = TEXT_ENCODER.encode(finalName);
    const { dosTime, dosDate } = encodeDosDateTime(item.mtime ?? new Date());

    if (isDir) {
      prepared.push({
        nameBytes,
        payload: new Uint8Array(0),
        uncompressedSize: 0,
        crc32: 0,
        method: 0,
        dosTime,
        dosDate,
        externalAttrs: 0x10,
        localOffset: localSectionBytes,
      });
      localSectionBytes += 30 + nameBytes.byteLength;
      centralDirBytes += 46 + nameBytes.byteLength;
      continue;
    }

    const raw = item.data ?? new Uint8Array(0);
    const crc32 = computeCrc32(raw);
    let method = 0;
    let payload = raw;

    if (raw.byteLength > 0) {
      const deflated = await deflateRaw(raw);
      if (deflated && deflated.byteLength < raw.byteLength) {
        method = 8;
        payload = deflated;
      }
    }

    prepared.push({
      nameBytes,
      payload,
      uncompressedSize: raw.byteLength,
      crc32,
      method,
      dosTime,
      dosDate,
      externalAttrs: 0,
      localOffset: localSectionBytes,
    });
    localSectionBytes += 30 + nameBytes.byteLength + payload.byteLength;
    centralDirBytes += 46 + nameBytes.byteLength;
  }

  const totalSize = localSectionBytes + centralDirBytes + 22;
  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  let pos = 0;

  for (const e of prepared) {
    dv.setUint32(pos, SIG_LOCAL_HEADER, true);
    dv.setUint16(pos + 4, 20, true); // version needed: 2.0
    dv.setUint16(pos + 6, FLAG_UTF8, true);
    dv.setUint16(pos + 8, e.method, true);
    dv.setUint16(pos + 10, e.dosTime, true);
    dv.setUint16(pos + 12, e.dosDate, true);
    dv.setUint32(pos + 14, e.crc32, true);
    dv.setUint32(pos + 18, e.payload.byteLength, true);
    dv.setUint32(pos + 22, e.uncompressedSize, true);
    dv.setUint16(pos + 26, e.nameBytes.byteLength, true);
    dv.setUint16(pos + 28, 0, true); // extra len
    pos += 30;
    out.set(e.nameBytes, pos);
    pos += e.nameBytes.byteLength;
    out.set(e.payload, pos);
    pos += e.payload.byteLength;
  }

  const cdOffset = pos;
  for (const e of prepared) {
    dv.setUint32(pos, SIG_CENTRAL_DIR, true);
    dv.setUint16(pos + 4, 20, true); // version made by: 2.0 (DOS)
    dv.setUint16(pos + 6, 20, true); // version needed: 2.0
    dv.setUint16(pos + 8, FLAG_UTF8, true);
    dv.setUint16(pos + 10, e.method, true);
    dv.setUint16(pos + 12, e.dosTime, true);
    dv.setUint16(pos + 14, e.dosDate, true);
    dv.setUint32(pos + 16, e.crc32, true);
    dv.setUint32(pos + 20, e.payload.byteLength, true);
    dv.setUint32(pos + 24, e.uncompressedSize, true);
    dv.setUint16(pos + 28, e.nameBytes.byteLength, true);
    dv.setUint16(pos + 30, 0, true); // extra len
    dv.setUint16(pos + 32, 0, true); // comment len
    dv.setUint16(pos + 34, 0, true); // disk start
    dv.setUint16(pos + 36, 0, true); // internal attrs
    dv.setUint32(pos + 38, e.externalAttrs, true);
    dv.setUint32(pos + 42, e.localOffset, true);
    pos += 46;
    out.set(e.nameBytes, pos);
    pos += e.nameBytes.byteLength;
  }

  // End of Central Directory
  dv.setUint32(pos, SIG_EOCD, true);
  dv.setUint16(pos + 4, 0, true);
  dv.setUint16(pos + 6, 0, true);
  dv.setUint16(pos + 8, prepared.length, true);
  dv.setUint16(pos + 10, prepared.length, true);
  dv.setUint32(pos + 12, centralDirBytes, true);
  dv.setUint32(pos + 16, cdOffset, true);
  dv.setUint16(pos + 20, 0, true);

  return out;
}

/** Whether any entry with this extension is compressed. Throws when the archive is not a valid ZIP. */
export async function hasCompressedEntries(archive: Blob, extension: string): Promise<boolean> {
  const entries = await readCentralDirectory(archive);
  return entries.some((e) => e.method !== 0 && e.name.toLowerCase().endsWith(extension));
}

/**
 * Builds a compact valid ZIP with only the requested entries. Their raw payloads stay slices of
 * the archive, so nothing is loaded until the result is read. Returns null if the archive is
 * invalid or has none of the entries.
 */
export async function extractZipSubset(
  archive: Blob,
  wantedNames: ReadonlySet<string>,
): Promise<Blob | null> {
  if (wantedNames.size === 0 || archive.size < 22) {
    return null;
  }
  let entries: CentralDirEntry[];
  try {
    entries = await readCentralDirectory(archive);
  } catch {
    return null;
  }

  interface RawSubsetItem {
    nameBytes: Uint8Array;
    flags: number;
    method: number;
    crc32: number;
    compressedSize: number;
    uncompressedSize: number;
    payloadStart: number;
    localOffset: number;
  }

  const items: RawSubsetItem[] = [];
  let localSectionBytes = 0;
  let centralDirBytes = 0;

  for (const e of entries) {
    if (e.isDirectory) continue;
    if (!wantedNames.has(e.rawName) && !wantedNames.has(e.name)) continue;
    const local = await readBlobBytes(archive, e.localHeaderOffset, e.localHeaderOffset + 30);
    if (local.byteLength < 30) return null;
    const localView = new DataView(local.buffer);
    if (localView.getUint32(0, true) !== SIG_LOCAL_HEADER) return null;
    const payloadStart =
      e.localHeaderOffset + 30 + localView.getUint16(26, true) + localView.getUint16(28, true);
    if (payloadStart + e.compressedSize > archive.size) return null;

    const nameBytes = TEXT_ENCODER.encode(e.rawName);
    items.push({
      nameBytes,
      // Clear data-descriptor bit (bit 3) since exact sizes and crc32 are written in local header
      flags: (e.flags & ~0x0008) | FLAG_UTF8,
      method: e.method,
      crc32: e.crc32,
      compressedSize: e.compressedSize,
      uncompressedSize: e.uncompressedSize,
      payloadStart,
      localOffset: localSectionBytes,
    });
    localSectionBytes += 30 + nameBytes.byteLength + e.compressedSize;
    centralDirBytes += 46 + nameBytes.byteLength;
  }

  if (items.length === 0) {
    return null;
  }
  if (localSectionBytes + centralDirBytes + 22 > 0x7fffffff) {
    return null;
  }

  const parts: BlobPart[] = [];
  for (const item of items) {
    const out = new Uint8Array(30 + item.nameBytes.byteLength);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, SIG_LOCAL_HEADER, true);
    dv.setUint16(4, 20, true);
    dv.setUint16(6, item.flags, true);
    dv.setUint16(8, item.method, true);
    dv.setUint16(10, 0, true);
    dv.setUint16(12, 0x5821, true);
    dv.setUint32(14, item.crc32, true);
    dv.setUint32(18, item.compressedSize, true);
    dv.setUint32(22, item.uncompressedSize, true);
    dv.setUint16(26, item.nameBytes.byteLength, true);
    dv.setUint16(28, 0, true);
    out.set(item.nameBytes, 30);
    parts.push(out, archive.slice(item.payloadStart, item.payloadStart + item.compressedSize));
  }

  const out = new Uint8Array(centralDirBytes + 22);
  const dv = new DataView(out.buffer);
  let pos = 0;
  for (const item of items) {
    dv.setUint32(pos, SIG_CENTRAL_DIR, true);
    dv.setUint16(pos + 4, 20, true);
    dv.setUint16(pos + 6, 20, true);
    dv.setUint16(pos + 8, item.flags, true);
    dv.setUint16(pos + 10, item.method, true);
    dv.setUint16(pos + 12, 0, true);
    dv.setUint16(pos + 14, 0x5821, true);
    dv.setUint32(pos + 16, item.crc32, true);
    dv.setUint32(pos + 20, item.compressedSize, true);
    dv.setUint32(pos + 24, item.uncompressedSize, true);
    dv.setUint16(pos + 28, item.nameBytes.byteLength, true);
    dv.setUint16(pos + 30, 0, true);
    dv.setUint16(pos + 32, 0, true);
    dv.setUint16(pos + 34, 0, true);
    dv.setUint16(pos + 36, 0, true);
    dv.setUint32(pos + 38, 0, true);
    dv.setUint32(pos + 42, item.localOffset, true);
    pos += 46;
    out.set(item.nameBytes, pos);
    pos += item.nameBytes.byteLength;
  }

  dv.setUint32(pos, SIG_EOCD, true);
  dv.setUint16(pos + 4, 0, true);
  dv.setUint16(pos + 6, 0, true);
  dv.setUint16(pos + 8, items.length, true);
  dv.setUint16(pos + 10, items.length, true);
  dv.setUint32(pos + 12, centralDirBytes, true);
  dv.setUint32(pos + 16, localSectionBytes, true);
  dv.setUint16(pos + 20, 0, true);
  parts.push(out);
  return new Blob(parts);
}
