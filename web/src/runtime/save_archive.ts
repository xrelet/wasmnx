/**
 * WXSAVE01 <-> JKSV (.zip + .nx_save_meta.bin) save data codec.
 * Matches J-D-K/JKSV rewrite's 86-byte SaveMetaData struct and root-mounted save layout,
 * while also importing plain save ZIPs (Ryujinx/Yuzu/Eden/Checkpoint), folders, and raw WXSAVE01 files.
 */

import {
  listZipEntryNames,
  readZipEntries,
  writeZipArchive,
  type ZipWriteEntry,
} from './zip_archive.ts';

export const WXSAVE_MAGIC = 'WXSAVE01';
export const NX_SAVE_META_FILENAME = '.nx_save_meta.bin';
export const NX_SAVE_META_MAGIC = 0x56534b4a; // "JKSV" LE
export const NX_SAVE_META_SIZE = 86; // 0x56 bytes

export const FS_SAVE_TYPE_SYSTEM = 0;
export const FS_SAVE_TYPE_ACCOUNT = 1;
export const FS_SAVE_TYPE_BCAT = 2;
export const FS_SAVE_TYPE_DEVICE = 3;
export const FS_SAVE_TYPE_TEMPORARY = 4;
export const FS_SAVE_TYPE_CACHE = 5;
export const FS_SAVE_TYPE_SYSTEM_BCAT = 6;

export const FS_SAVE_SPACE_USER = 1;

// Default WasmNX account UID matching src/runtime/services/services.hpp
export const DEFAULT_ACCOUNT_UID = new Uint8Array([
  0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x57, 0x41, 0x53, 0x4d, 0x4e, 0x58, 0x00, 0x01,
]);

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8');

export interface SaveTree {
  dirs: Set<string>;
  files: Map<string, Uint8Array>;
}

export interface NxSaveMeta {
  magic: number;
  revision: number;
  applicationId: bigint;
  accountId: Uint8Array; // 16 bytes
  systemSaveId: bigint;
  saveDataType: number;
  saveDataRank: number;
  saveDataIndex: number;
  ownerId: bigint;
  timestamp: bigint;
  flags: number;
  saveDataSize: bigint;
  journalSize: bigint;
  commitId: bigint;
  saveDataSpaceId: number;
}

export interface ExportJksvOptions {
  titleId: string;
  titleName?: string;
  nickname?: string;
  accountId?: Uint8Array | null;
  nacpBytes?: Uint8Array | null;
  now?: Date;
}

export interface ExportJksvResult {
  fileName: string;
  bytes: Uint8Array;
  fileCount: number;
  totalBytes: number;
  saveDataType: number;
}

export interface BulkSaveExportItem {
  titleId: string;
  titleName?: string;
  nickname?: string;
  accountId?: Uint8Array | null;
  accountUidHex?: string | null;
  nacpBytes?: Uint8Array | null;
  wxSaveBytes: Uint8Array;
}

export interface BulkExportJksvResult {
  fileName: string;
  bytes: Uint8Array;
  saveCount: number;
  fileCount: number;
  totalBytes: number;
}

export interface SaveImportEntry {
  path: string;
  data?: Uint8Array;
  isDirectory?: boolean;
}

export interface ImportSaveOptions {
  targetTitleId?: string;
  sourceName?: string;
  existingWxSave?: Uint8Array | null;
}

export interface ImportSaveResult {
  titleId: string;
  wxSaveBytes: Uint8Array;
  fileCount: number;
  totalBytes: number;
  saveDataType: number;
  meta: NxSaveMeta | null;
  titleIdMismatchWarning: string | null;
}

export interface SaveImportPreview {
  sourceName: string;
  isJksv: boolean;
  isRawWxSave: boolean;
  detectedTitleId: string | null;
  detectedAccountUid: string | null;
  saveDataType: number;
  fileCount: number;
  totalBytes: number;
}

export class SaveImportTargetRequiredError extends Error {
  constructor(message = 'Could not detect a Switch Title ID from this save archive. Select a target game first.') {
    super(message);
    this.name = 'SaveImportTargetRequiredError';
  }
}

export function normalizeVfsPath(raw: string): string {
  let out = '/';
  let lastSlash = true;
  for (let i = 0; i < raw.length; i += 1) {
    let ch = raw[i]!;
    if (ch === '\\') ch = '/';
    if (ch === '/') {
      if (!lastSlash) {
        out += '/';
        lastSlash = true;
      }
    } else {
      out += ch;
      lastSlash = false;
    }
  }
  if (out.length > 1 && out.endsWith('/')) {
    out = out.slice(0, -1);
  }
  return out;
}

export function normalizeBaseTitleId(raw: string | bigint): string {
  const value =
    typeof raw === 'bigint'
      ? raw
      : BigInt(`0x${raw.trim().replace(/^0x/i, '')}`);
  // Preserve exact 64-bit System Title / Applet IDs (010000000000xxxx); only strip
  // update/DLC low 12 bits on application Title IDs.
  const isSystemTitle = (value & 0xffffffffffff0000n) === 0x0100000000000000n;
  const base = isSystemTitle ? value : value & ~0xfffn;
  return base.toString(16).toUpperCase().padStart(16, '0');
}

export function parseTitleIdHex(raw: string): string | null {
  const cleaned = raw.trim().replace(/^0x/i, '');
  if (!/^[0-9a-fA-F]{16}$/.test(cleaned)) {
    return null;
  }
  return normalizeBaseTitleId(cleaned);
}

function ensureParentDirs(dirs: Set<string>, normalizedPath: string): void {
  dirs.add('/');
  let pos = 1;
  while (pos < normalizedPath.length) {
    const slash = normalizedPath.indexOf('/', pos);
    if (slash < 0) break;
    dirs.add(normalizedPath.slice(0, slash));
    pos = slash + 1;
  }
}

export function createEmptySaveTree(): SaveTree {
  return {
    dirs: new Set<string>(['/']),
    files: new Map<string, Uint8Array>(),
  };
}

export function isWxSaveBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 16) return false;
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== WXSAVE_MAGIC.charCodeAt(i)) return false;
  }
  return true;
}

export function decodeWxSave(bytes: Uint8Array): SaveTree {
  if (!isWxSaveBytes(bytes)) {
    throw new Error('Invalid WXSAVE01 save archive header.');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8;

  const readU32 = (): number => {
    if (off + 4 > bytes.byteLength) {
      throw new Error('Truncated WXSAVE01 archive.');
    }
    const v = dv.getUint32(off, true);
    off += 4;
    return v;
  };

  const dirCount = readU32();
  if (dirCount > 65536) {
    throw new Error('WXSAVE01 directory count out of bounds.');
  }
  const tree = createEmptySaveTree();
  for (let i = 0; i < dirCount; i += 1) {
    const len = readU32();
    if (len > 4096 || off + len > bytes.byteLength) {
      throw new Error('Truncated WXSAVE01 directory entry.');
    }
    const norm = normalizeVfsPath(TEXT_DECODER.decode(bytes.subarray(off, off + len)));
    off += len;
    tree.dirs.add(norm);
    ensureParentDirs(tree.dirs, norm);
  }

  const fileCount = readU32();
  if (fileCount > 65536) {
    throw new Error('WXSAVE01 file count out of bounds.');
  }
  for (let i = 0; i < fileCount; i += 1) {
    const pathLen = readU32();
    if (pathLen > 4096 || off + pathLen > bytes.byteLength) {
      throw new Error('Truncated WXSAVE01 file path.');
    }
    const norm = normalizeVfsPath(TEXT_DECODER.decode(bytes.subarray(off, off + pathLen)));
    off += pathLen;

    const dataLen = readU32();
    if (dataLen > 256 * 1024 * 1024 || off + dataLen > bytes.byteLength) {
      throw new Error('Truncated WXSAVE01 file payload.');
    }
    const payload = bytes.slice(off, off + dataLen);
    off += dataLen;
    tree.files.set(norm, payload);
    ensureParentDirs(tree.dirs, norm);
  }

  return tree;
}

export function encodeWxSave(tree: SaveTree): Uint8Array {
  const dirs = new Set<string>(['/']);
  for (const d of tree.dirs) {
    const norm = normalizeVfsPath(d);
    dirs.add(norm);
    ensureParentDirs(dirs, norm);
  }
  const normalizedFiles: Array<[string, Uint8Array]> = [];
  for (const [p, data] of tree.files.entries()) {
    const norm = normalizeVfsPath(p);
    if (norm === '/') continue;
    ensureParentDirs(dirs, norm);
    normalizedFiles.push([norm, data]);
  }
  normalizedFiles.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  const sortedDirs = Array.from(dirs).sort();

  const encodedDirs = sortedDirs.map((d) => TEXT_ENCODER.encode(d));
  const encodedFiles = normalizedFiles.map(([p, data]) => ({
    pathBytes: TEXT_ENCODER.encode(p),
    data,
  }));

  let totalSize = 8 + 4 + 4;
  for (const d of encodedDirs) totalSize += 4 + d.byteLength;
  for (const f of encodedFiles) totalSize += 4 + f.pathBytes.byteLength + 4 + f.data.byteLength;

  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  let off = 0;

  for (let i = 0; i < 8; i += 1) {
    out[off + i] = WXSAVE_MAGIC.charCodeAt(i);
  }
  off += 8;

  dv.setUint32(off, encodedDirs.length, true);
  off += 4;
  for (const d of encodedDirs) {
    dv.setUint32(off, d.byteLength, true);
    off += 4;
    out.set(d, off);
    off += d.byteLength;
  }

  dv.setUint32(off, encodedFiles.length, true);
  off += 4;
  for (const f of encodedFiles) {
    dv.setUint32(off, f.pathBytes.byteLength, true);
    off += 4;
    out.set(f.pathBytes, off);
    off += f.pathBytes.byteLength;
    dv.setUint32(off, f.data.byteLength, true);
    off += 4;
    out.set(f.data, off);
    off += f.data.byteLength;
  }

  return out;
}

export function parseNxSaveMeta(bytes: Uint8Array): NxSaveMeta | null {
  if (bytes.byteLength < NX_SAVE_META_SIZE) {
    return null;
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0x00, true);
  if (magic !== NX_SAVE_META_MAGIC) {
    return null;
  }
  const revision = dv.getUint8(0x04);
  if (revision < 1) {
    return null;
  }
  return {
    magic,
    revision,
    applicationId: dv.getBigUint64(0x05, true),
    accountId: bytes.slice(0x0d, 0x1d),
    systemSaveId: dv.getBigUint64(0x1d, true),
    saveDataType: dv.getUint8(0x25),
    saveDataRank: dv.getUint8(0x26),
    saveDataIndex: dv.getUint16(0x27, true),
    ownerId: dv.getBigUint64(0x29, true),
    timestamp: dv.getBigUint64(0x31, true),
    flags: dv.getUint32(0x39, true),
    saveDataSize: dv.getBigInt64(0x3d, true),
    journalSize: dv.getBigInt64(0x45, true),
    commitId: dv.getBigUint64(0x4d, true),
    saveDataSpaceId: dv.getUint8(0x55),
  };
}

function alignUpBigInt(value: bigint, alignment: bigint): bigint {
  return ((value + alignment - 1n) / alignment) * alignment;
}

export function buildNxSaveMeta(opts: {
  titleId: bigint;
  saveDataType: number;
  saveDataIndex?: number;
  systemSaveId?: bigint;
  accountId?: Uint8Array | null;
  payloadBytes: number;
  nacpBytes?: Uint8Array | null;
  timestampSeconds?: bigint;
}): Uint8Array {
  const buf = new Uint8Array(NX_SAVE_META_SIZE);
  const dv = new DataView(buf.buffer);

  const isSystemTitle = (opts.titleId & 0xffffffffffff0000n) === 0x0100000000000000n;
  const baseAppId = isSystemTitle ? opts.titleId : opts.titleId & ~0xfffn;
  let ownerId = baseAppId;
  let nacpDataSize = 0n;
  let nacpJournalSize = 0n;

  if (opts.nacpBytes && opts.nacpBytes.byteLength >= 0x30a0) {
    const ndv = new DataView(
      opts.nacpBytes.buffer,
      opts.nacpBytes.byteOffset,
      opts.nacpBytes.byteLength,
    );
    const rawOwner = ndv.getBigUint64(0x3078, true);
    if (rawOwner !== 0n) {
      ownerId = rawOwner;
    }
    if (opts.saveDataType === FS_SAVE_TYPE_DEVICE) {
      nacpDataSize = ndv.getBigInt64(0x3090, true);
      nacpJournalSize = ndv.getBigInt64(0x3098, true);
    } else {
      nacpDataSize = ndv.getBigInt64(0x3080, true);
      nacpJournalSize = ndv.getBigInt64(0x3088, true);
    }
  }

  const minNeededSize = alignUpBigInt(
    BigInt(Math.max(0x4000, opts.payloadBytes + 0x4000)),
    0x4000n,
  );
  const defaultSaveSize = 16n * 1024n * 1024n; // 16 MiB
  const saveDataSize =
    nacpDataSize > 0n
      ? nacpDataSize > minNeededSize
        ? nacpDataSize
        : minNeededSize
      : minNeededSize > defaultSaveSize
        ? minNeededSize
        : defaultSaveSize;
  const journalSize = nacpJournalSize > 0n ? nacpJournalSize : 4n * 1024n * 1024n; // 4 MiB

  const timestamp = opts.timestampSeconds ?? BigInt(Math.floor(Date.now() / 1000));

  dv.setUint32(0x00, NX_SAVE_META_MAGIC, true);
  dv.setUint8(0x04, 0x01);
  dv.setBigUint64(0x05, baseAppId, true);
  if (opts.saveDataType === FS_SAVE_TYPE_ACCOUNT) {
    const uid =
      opts.accountId && opts.accountId.byteLength === 16
        ? opts.accountId
        : DEFAULT_ACCOUNT_UID;
    buf.set(uid, 0x0d);
  }
  dv.setBigUint64(0x1d, opts.systemSaveId ?? 0n, true); // systemSaveID
  dv.setUint8(0x25, opts.saveDataType & 0xff);
  dv.setUint8(0x26, 0x00); // Primary rank
  dv.setUint16(0x27, (opts.saveDataIndex ?? 0) & 0xffff, true);
  dv.setBigUint64(0x29, ownerId, true);
  dv.setBigUint64(0x31, timestamp, true);
  dv.setUint32(0x39, 0, true); // flags
  dv.setBigInt64(0x3d, saveDataSize, true);
  dv.setBigInt64(0x45, journalSize, true);
  dv.setBigUint64(0x4d, 1n, true); // commitID
  dv.setUint8(0x55, FS_SAVE_SPACE_USER);

  return buf;
}

function isInternalNamespacePath(normPath: string): boolean {
  return normPath.startsWith('/__');
}

function namespacePrefixForSaveType(
  saveDataType: number,
  saveDataIndex = 0,
  systemSaveId = 0n,
): string {
  switch (saveDataType) {
    case FS_SAVE_TYPE_SYSTEM:
      return `/__sys_${systemSaveId.toString(16).toLowerCase().padStart(16, '0')}`;
    case FS_SAVE_TYPE_DEVICE:
      return '/__device';
    case FS_SAVE_TYPE_BCAT:
      return '/__bcat';
    case FS_SAVE_TYPE_TEMPORARY:
      return '/__temp';
    case FS_SAVE_TYPE_CACHE:
      return `/__cache_${saveDataIndex}`;
    case FS_SAVE_TYPE_SYSTEM_BCAT:
      return '/__sysbcat';
    case FS_SAVE_TYPE_ACCOUNT:
    default:
      return '';
  }
}

export function sanitizeJksvPathSegment(raw: string, fallback: string): string {
  const cleaned = raw
    .replace(/[™©®]/g, '')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/\.+$/, '');
  return cleaned.length > 0 ? cleaned.slice(0, 80) : fallback;
}

export function formatJksvBackupFileName(
  titleName: string | undefined,
  titleId: string,
  nickname: string | undefined,
  now = new Date(),
): string {
  const pad = (n: number) => n.toString().padStart(2, '0');
  const stamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}`;
  const safeTitle = sanitizeJksvPathSegment(titleName ?? '', titleId);
  const safeUser = sanitizeJksvPathSegment(nickname ?? '', 'WasmNX');
  return `${safeTitle} - ${safeUser} - ${stamp}.zip`;
}

function extractSaveExportPayload(
  wxSaveBytes: Uint8Array,
  opts: ExportJksvOptions,
  now: Date,
): {
  titleIdHex: string;
  saveDataType: number;
  metaBytes: Uint8Array;
  sortedDirs: string[];
  sortedFiles: Array<[string, Uint8Array]>;
  payloadBytes: number;
} {
  const titleIdHex = normalizeBaseTitleId(opts.titleId);
  const titleIdBig = BigInt(`0x${titleIdHex}`);
  const tree = decodeWxSave(wxSaveBytes);

  // Detect whether this title uses Account root (/), Device-only (/__device), or System (/__sys_*)
  const accountFiles: Array<[string, Uint8Array]> = [];
  const deviceFiles: Array<[string, Uint8Array]> = [];
  const systemFiles: Array<{ prefix: string; sysIdHex: string; relPath: string; data: Uint8Array }> = [];
  const otherInternalFiles: Array<[string, Uint8Array]> = [];

  for (const [path, data] of tree.files.entries()) {
    if (!isInternalNamespacePath(path)) {
      accountFiles.push([path, data]);
    } else if (path.startsWith('/__device/')) {
      deviceFiles.push([path.slice('/__device'.length), data]);
    } else {
      const sysMatch = path.match(/^\/(__sys_([0-9a-fA-F]{16}))(\/.*)$/);
      if (sysMatch) {
        systemFiles.push({
          prefix: `/${sysMatch[1]!}`,
          sysIdHex: sysMatch[2]!,
          relPath: sysMatch[3]!,
          data,
        });
      } else {
        otherInternalFiles.push([path, data]);
      }
    }
  }

  let saveDataType = FS_SAVE_TYPE_ACCOUNT;
  let systemSaveId = 0n;
  let exportFiles = accountFiles;
  let exportDirs: string[] = [];

  if (accountFiles.length === 0 && deviceFiles.length > 0) {
    saveDataType = FS_SAVE_TYPE_DEVICE;
    exportFiles = deviceFiles;
    for (const dir of tree.dirs) {
      if (dir.startsWith('/__device/')) {
        exportDirs.push(dir.slice('/__device/'.length));
      }
    }
  } else if (accountFiles.length === 0 && systemFiles.length > 0) {
    saveDataType = FS_SAVE_TYPE_SYSTEM;
    const distinctSysIds = new Set(systemFiles.map((f) => f.sysIdHex.toLowerCase()));
    if (distinctSysIds.size === 1) {
      const single = systemFiles[0]!;
      systemSaveId = BigInt(`0x${single.sysIdHex}`);
      exportFiles = systemFiles.map((f) => [f.relPath, f.data]);
      const prefSlash = `${single.prefix}/`;
      for (const dir of tree.dirs) {
        if (dir.startsWith(prefSlash)) {
          exportDirs.push(dir.slice(prefSlash.length));
        }
      }
    } else {
      // Multiple system save IDs inside one title save: keep <sysId>/ subpath so nothing collides.
      systemSaveId = BigInt(`0x${systemFiles[0]!.sysIdHex}`);
      exportFiles = systemFiles.map((f) => [`/${f.sysIdHex}${f.relPath}`, f.data]);
    }
  } else if (accountFiles.length === 0 && otherInternalFiles.length > 0) {
    saveDataType = FS_SAVE_TYPE_SYSTEM;
    exportFiles = otherInternalFiles;
  } else {
    for (const dir of tree.dirs) {
      if (dir !== '/' && !isInternalNamespacePath(dir)) {
        exportDirs.push(dir.slice(1));
      }
    }
  }

  let payloadBytes = 0;
  for (const [, data] of exportFiles) {
    payloadBytes += data.byteLength;
  }

  const metaBytes = buildNxSaveMeta({
    titleId: titleIdBig,
    saveDataType,
    systemSaveId,
    accountId: opts.accountId,
    payloadBytes,
    nacpBytes: opts.nacpBytes,
    timestampSeconds: BigInt(Math.floor(now.getTime() / 1000)),
  });

  const sortedDirs = Array.from(new Set(exportDirs)).filter(Boolean).sort();
  const sortedFiles = [...exportFiles].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  return {
    titleIdHex,
    saveDataType,
    metaBytes,
    sortedDirs,
    sortedFiles,
    payloadBytes,
  };
}

export async function exportWxSaveToJksvZip(
  wxSaveBytes: Uint8Array,
  opts: ExportJksvOptions,
): Promise<ExportJksvResult> {
  const now = opts.now ?? new Date();
  const extracted = extractSaveExportPayload(wxSaveBytes, opts, now);

  const zipEntries: ZipWriteEntry[] = [
    { name: NX_SAVE_META_FILENAME, data: extracted.metaBytes, mtime: now },
  ];

  // Emit explicit directories (matching JKSV rewrite's MiniZip::add_directory)
  for (const dir of extracted.sortedDirs) {
    zipEntries.push({ name: `${dir}/`, isDirectory: true, mtime: now });
  }

  for (const [vfsPath, data] of extracted.sortedFiles) {
    const rel = vfsPath.replace(/^\/+/, '');
    if (!rel || rel === NX_SAVE_META_FILENAME) continue;
    zipEntries.push({ name: rel, data, mtime: now });
  }

  const bytes = await writeZipArchive(zipEntries);
  return {
    fileName: formatJksvBackupFileName(opts.titleName, extracted.titleIdHex, opts.nickname, now),
    bytes,
    fileCount: extracted.sortedFiles.length,
    totalBytes: extracted.payloadBytes,
    saveDataType: extracted.saveDataType,
  };
}

export async function exportAllSavesToJksvZip(
  items: readonly BulkSaveExportItem[],
  now = new Date(),
): Promise<BulkExportJksvResult> {
  if (items.length === 0) {
    throw new Error('No save data available to export.');
  }

  const zipEntries: ZipWriteEntry[] = [];
  const emittedDirs = new Set<string>();
  const usedRootPrefixes = new Set<string>();
  let totalFiles = 0;
  let totalBytes = 0;

  const ensureDir = (dirPath: string): void => {
    const clean = dirPath.replace(/^\/+/, '').replace(/\/+$/, '');
    if (!clean) return;
    const parts = clean.split('/');
    let cur = '';
    for (const part of parts) {
      cur = cur ? `${cur}/${part}` : part;
      if (!emittedDirs.has(cur)) {
        emittedDirs.add(cur);
        zipEntries.push({ name: `${cur}/`, isDirectory: true, mtime: now });
      }
    }
  };

  for (const item of items) {
    const extracted = extractSaveExportPayload(item.wxSaveBytes, item, now);
    const isSystem = extracted.titleIdHex.startsWith('010000000000');
    const profileFolder = sanitizeJksvPathSegment(
      isSystem ? 'System' : (item.nickname ?? (item.accountUidHex ? `User ${item.accountUidHex.slice(-6)}` : 'Shared')),
      'Shared',
    );
    const titleLabel = sanitizeJksvPathSegment(item.titleName ?? '', extracted.titleIdHex);
    let folderPrefix = `${profileFolder}/${titleLabel} [${extracted.titleIdHex}]`;
    if (usedRootPrefixes.has(folderPrefix.toLowerCase())) {
      const disambig = item.accountUidHex ? item.accountUidHex.slice(-6) : String(usedRootPrefixes.size + 1);
      folderPrefix = `${profileFolder}/${titleLabel} [${extracted.titleIdHex}_${disambig}]`;
    }
    usedRootPrefixes.add(folderPrefix.toLowerCase());

    ensureDir(folderPrefix);
    zipEntries.push({
      name: `${folderPrefix}/${NX_SAVE_META_FILENAME}`,
      data: extracted.metaBytes,
      mtime: now,
    });
    for (const dir of extracted.sortedDirs) {
      ensureDir(`${folderPrefix}/${dir}`);
    }
    for (const [vfsPath, data] of extracted.sortedFiles) {
      const rel = vfsPath.replace(/^\/+/, '');
      if (!rel || rel === NX_SAVE_META_FILENAME) continue;
      const slash = rel.lastIndexOf('/');
      if (slash > 0) {
        ensureDir(`${folderPrefix}/${rel.slice(0, slash)}`);
      }
      zipEntries.push({ name: `${folderPrefix}/${rel}`, data, mtime: now });
      totalFiles += 1;
      totalBytes += data.byteLength;
    }
  }

  const pad = (n: number) => n.toString().padStart(2, '0');
  const stamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}_${pad(now.getHours())}-${pad(now.getMinutes())}-${pad(now.getSeconds())}`;
  const bytes = await writeZipArchive(zipEntries);
  return {
    fileName: `WasmNX_AllSaves_${stamp}.zip`,
    bytes,
    saveCount: items.length,
    fileCount: totalFiles,
    totalBytes,
  };
}

function isOsJunkPath(relPath: string): boolean {
  const parts = relPath.split('/').filter(Boolean);
  if (parts.length === 0) return true;
  if (parts[0] === '__MACOSX') return true;
  const leaf = parts[parts.length - 1]!;
  return (
    leaf === '.DS_Store' ||
    leaf === 'Thumbs.db' ||
    leaf === 'desktop.ini' ||
    leaf.startsWith('._')
  );
}

function extractTitleIdFromName(raw: string | undefined): string | null {
  if (!raw) return null;
  const match = raw.match(/(?:^|[^0-9a-fA-F])(0100[0-9a-fA-F]{12})(?:[^0-9a-fA-F]|$)/);
  if (!match?.[1]) return null;
  return normalizeBaseTitleId(match[1]);
}

function stripWrapperDirectory(
  entries: SaveImportEntry[],
  sourceName?: string,
): { entries: SaveImportEntry[]; wrapperName: string | null } {
  const nonEmpty = entries.filter((e) => e.path.length > 0);
  if (nonEmpty.length === 0) {
    return { entries: nonEmpty, wrapperName: null };
  }

  // Check whether every entry shares a single top-level directory segment
  let sharedTop: string | null = null;
  for (const e of nonEmpty) {
    const clean = e.path.replace(/^\/+/, '').replace(/\/+$/, '');
    const slash = clean.indexOf('/');
    if (slash < 0) {
      // Top-level file or solitary top-level dir entry
      if (!e.isDirectory) {
        return { entries: nonEmpty, wrapperName: null };
      }
      if (sharedTop === null) sharedTop = clean;
      else if (sharedTop !== clean) return { entries: nonEmpty, wrapperName: null };
    } else {
      const top = clean.slice(0, slash);
      if (sharedTop === null) sharedTop = top;
      else if (sharedTop !== top) return { entries: nonEmpty, wrapperName: null };
    }
  }

  if (!sharedTop) {
    return { entries: nonEmpty, wrapperName: null };
  }

  // Rule 1: Unwrap unconditionally if .nx_save_meta.bin lives right inside <sharedTop>/
  const hasWrappedMeta = nonEmpty.some(
    (e) => !e.isDirectory && e.path.replace(/^\/+/, '') === `${sharedTop}/${NX_SAVE_META_FILENAME}`,
  );

  // Rule 2: Unwrap if wrapper matches a 16-hex Title ID, 32-hex Yuzu UID, or ZIP filename stem
  const stem = sourceName ? sourceName.replace(/\.zip$/i, '').trim() : '';
  const looksLikeIdOrStem =
    extractTitleIdFromName(sharedTop) !== null ||
    /^[0-9a-fA-F]{32}$/.test(sharedTop) ||
    (stem.length > 0 && sharedTop.toLowerCase() === stem.toLowerCase());

  if (!hasWrappedMeta && !looksLikeIdOrStem) {
    return { entries: nonEmpty, wrapperName: null };
  }

  const prefix = `${sharedTop}/`;
  const unwrapped: SaveImportEntry[] = [];
  for (const e of nonEmpty) {
    const clean = e.path.replace(/^\/+/, '');
    if (clean === sharedTop || clean === prefix) continue;
    if (clean.startsWith(prefix)) {
      unwrapped.push({ ...e, path: clean.slice(prefix.length) });
    }
  }
  return { entries: unwrapped, wrapperName: sharedTop };
}

function accountIdBytesToHex(bytes: Uint8Array | null | undefined): string | null {
  if (!bytes || bytes.byteLength < 16) return null;
  let nonZero = false;
  let hex = '';
  for (let i = 0; i < 16; i += 1) {
    const b = bytes[i]!;
    if (b !== 0) nonZero = true;
    hex += b.toString(16).toUpperCase().padStart(2, '0');
  }
  return nonZero ? hex : null;
}

function inferWxSaveDataType(tree: SaveTree): number {
  let hasAccount = false;
  let hasDevice = false;
  let hasInternal = false;
  for (const path of tree.files.keys()) {
    if (!isInternalNamespacePath(path)) {
      hasAccount = true;
      break;
    }
    if (path.startsWith('/__device/')) {
      hasDevice = true;
    } else {
      hasInternal = true;
    }
  }
  if (hasAccount) return FS_SAVE_TYPE_ACCOUNT;
  if (hasDevice) return FS_SAVE_TYPE_DEVICE;
  if (hasInternal) return FS_SAVE_TYPE_SYSTEM;
  return FS_SAVE_TYPE_ACCOUNT;
}

interface ParsedSaveImportEntries {
  contentEntries: SaveImportEntry[];
  meta: NxSaveMeta | null;
  metaTitleId: string | null;
  detectedTitleId: string | null;
  detectedAccountUid: string | null;
  saveDataType: number;
  fileCount: number;
  totalBytes: number;
}

function parseSaveImportEntries(
  rawEntries: readonly SaveImportEntry[],
  sourceName?: string,
): ParsedSaveImportEntries {
  const cleaned: SaveImportEntry[] = [];
  for (const raw of rawEntries) {
    const path = raw.path.replace(/\\/g, '/').replace(/^\/+/, '');
    if (!path || isOsJunkPath(path)) continue;
    const parts = path.split('/').filter(Boolean);
    if (parts.some((p) => p === '..')) {
      throw new Error(`Unsafe save entry path: ${raw.path}`);
    }
    cleaned.push({
      path: raw.isDirectory ? `${parts.join('/')}/` : parts.join('/'),
      data: raw.data,
      isDirectory: raw.isDirectory,
    });
  }

  const { entries, wrapperName } = stripWrapperDirectory(cleaned, sourceName);

  // Locate and parse optional .nx_save_meta.bin at root
  let meta: NxSaveMeta | null = null;
  const contentEntries: SaveImportEntry[] = [];
  for (const entry of entries) {
    const bare = entry.path.replace(/\/+$/, '');
    if (!entry.isDirectory && bare === NX_SAVE_META_FILENAME) {
      if (entry.data) {
        meta = parseNxSaveMeta(entry.data);
      }
      continue;
    }
    contentEntries.push(entry);
  }

  if (contentEntries.length === 0) {
    throw new Error('Save archive contains no save files.');
  }

  let fileCount = 0;
  let totalBytes = 0;
  for (const entry of contentEntries) {
    const rel = entry.path.replace(/^\/+/, '').replace(/\/+$/, '');
    if (!rel || entry.isDirectory) continue;
    fileCount += 1;
    totalBytes += entry.data?.byteLength ?? 0;
  }

  const metaTitleId =
    meta && meta.applicationId !== 0n ? normalizeBaseTitleId(meta.applicationId) : null;
  const inferredFromName =
    extractTitleIdFromName(wrapperName ?? undefined) ?? extractTitleIdFromName(sourceName);
  const detectedTitleId = metaTitleId ?? inferredFromName;
  const detectedAccountUid = accountIdBytesToHex(meta?.accountId);
  const saveDataType = meta ? meta.saveDataType : FS_SAVE_TYPE_ACCOUNT;

  return {
    contentEntries,
    meta,
    metaTitleId,
    detectedTitleId,
    detectedAccountUid,
    saveDataType,
    fileCount,
    totalBytes,
  };
}

export function inspectSaveImportFromEntries(
  rawEntries: readonly SaveImportEntry[],
  sourceName = '',
): SaveImportPreview {
  const parsed = parseSaveImportEntries(rawEntries, sourceName || undefined);
  return {
    sourceName,
    isJksv: parsed.meta !== null,
    isRawWxSave: false,
    detectedTitleId: parsed.detectedTitleId,
    detectedAccountUid: parsed.detectedAccountUid,
    saveDataType: parsed.saveDataType,
    fileCount: parsed.fileCount,
    totalBytes: parsed.totalBytes,
  };
}

export async function inspectSaveImportFromZip(
  zipBytes: Uint8Array,
  sourceName = '',
): Promise<SaveImportPreview> {
  if (isWxSaveBytes(zipBytes)) {
    const tree = decodeWxSave(zipBytes);
    let totalBytes = 0;
    for (const payload of tree.files.values()) totalBytes += payload.byteLength;
    return {
      sourceName,
      isJksv: false,
      isRawWxSave: true,
      detectedTitleId: extractTitleIdFromName(sourceName || undefined),
      detectedAccountUid: null,
      saveDataType: inferWxSaveDataType(tree),
      fileCount: tree.files.size,
      totalBytes,
    };
  }

  const zipEntries = await readZipEntries(zipBytes);
  return inspectSaveImportFromEntries(
    zipEntries.map((e) => ({
      path: e.name,
      data: e.data,
      isDirectory: e.isDirectory,
    })),
    sourceName,
  );
}

export function importSaveFromEntries(
  rawEntries: readonly SaveImportEntry[],
  opts: ImportSaveOptions = {},
): ImportSaveResult {
  const parsed = parseSaveImportEntries(rawEntries, opts.sourceName);
  const { contentEntries, meta, metaTitleId, detectedTitleId, saveDataType } = parsed;
  const explicitTarget = opts.targetTitleId ? parseTitleIdHex(opts.targetTitleId) : null;

  const resolvedTitleId: string | null = explicitTarget ?? detectedTitleId;
  if (!resolvedTitleId) {
    throw new SaveImportTargetRequiredError();
  }

  let titleIdMismatchWarning: string | null = null;
  if (explicitTarget && metaTitleId && explicitTarget !== metaTitleId) {
    titleIdMismatchWarning = `Backup metadata targets ${metaTitleId}, imported into ${explicitTarget}.`;
  }

  const saveDataIndex = meta ? meta.saveDataIndex : 0;
  const nsPrefix = namespacePrefixForSaveType(saveDataType, saveDataIndex, meta?.systemSaveId ?? 0n);

  // Start from existing WXSAVE01 if provided, replacing only the target namespace
  const tree =
    opts.existingWxSave && isWxSaveBytes(opts.existingWxSave)
      ? decodeWxSave(opts.existingWxSave)
      : createEmptySaveTree();

  if (nsPrefix === '') {
    // Clear existing Account root entries, preserving /__* namespaces
    for (const f of Array.from(tree.files.keys())) {
      if (!isInternalNamespacePath(f)) tree.files.delete(f);
    }
    for (const d of Array.from(tree.dirs)) {
      if (d !== '/' && !isInternalNamespacePath(d)) tree.dirs.delete(d);
    }
  } else {
    const nsSlash = `${nsPrefix}/`;
    for (const f of Array.from(tree.files.keys())) {
      if (f === nsPrefix || f.startsWith(nsSlash)) tree.files.delete(f);
    }
    for (const d of Array.from(tree.dirs)) {
      if (d === nsPrefix || d.startsWith(nsSlash)) tree.dirs.delete(d);
    }
    tree.dirs.add(nsPrefix);
  }

  let importedFileCount = 0;
  let importedBytes = 0;
  for (const entry of contentEntries) {
    const rel = entry.path.replace(/^\/+/, '').replace(/\/+$/, '');
    if (!rel) continue;
    const vfsPath = normalizeVfsPath(`${nsPrefix}/${rel}`);
    if (entry.isDirectory) {
      tree.dirs.add(vfsPath);
      ensureParentDirs(tree.dirs, vfsPath);
    } else {
      const payload = entry.data ?? new Uint8Array(0);
      tree.files.set(vfsPath, payload);
      ensureParentDirs(tree.dirs, vfsPath);
      importedFileCount += 1;
      importedBytes += payload.byteLength;
    }
  }

  return {
    titleId: resolvedTitleId,
    wxSaveBytes: encodeWxSave(tree),
    fileCount: importedFileCount,
    totalBytes: importedBytes,
    saveDataType,
    meta,
    titleIdMismatchWarning,
  };
}

export async function importSaveFromZip(
  zipBytes: Uint8Array,
  opts: ImportSaveOptions = {},
): Promise<ImportSaveResult> {
  if (isWxSaveBytes(zipBytes)) {
    const target =
      (opts.targetTitleId ? parseTitleIdHex(opts.targetTitleId) : null) ??
      extractTitleIdFromName(opts.sourceName);
    if (!target) {
      throw new SaveImportTargetRequiredError(
        'Raw WXSAVE01 file has no embedded Title ID. Select a target game first.',
      );
    }
    const tree = decodeWxSave(zipBytes);
    let totalBytes = 0;
    for (const payload of tree.files.values()) totalBytes += payload.byteLength;
    return {
      titleId: target,
      wxSaveBytes: encodeWxSave(tree),
      fileCount: tree.files.size,
      totalBytes,
      saveDataType: inferWxSaveDataType(tree),
      meta: null,
      titleIdMismatchWarning: null,
    };
  }

  const zipEntries = await readZipEntries(zipBytes);
  return importSaveFromEntries(
    zipEntries.map((e) => ({
      path: e.name,
      data: e.data,
      isDirectory: e.isDirectory,
    })),
    opts,
  );
}

/**
 * Classifies a dropped .zip file synchronously from its Central Directory:
 * - 'jksv-save': contains .nx_save_meta.bin at root or one folder deep
 * - 'firmware': contains Nintendo Switch .nca firmware archives
 * - 'unknown': plain zip (could be a raw save zip without .nx_save_meta.bin)
 */
export function sniffZipKind(zipBytes: Uint8Array): 'jksv-save' | 'firmware' | 'unknown' {
  const names = listZipEntryNames(zipBytes);
  if (!names || names.length === 0) {
    return 'unknown';
  }
  let hasNca = false;
  for (const name of names) {
    const clean = name.replace(/\/+$/, '');
    const parts = clean.split('/').filter(Boolean);
    if (
      (parts.length === 1 && parts[0] === NX_SAVE_META_FILENAME) ||
      (parts.length === 2 && parts[1] === NX_SAVE_META_FILENAME)
    ) {
      return 'jksv-save';
    }
    if (clean.toLowerCase().endsWith('.nca')) {
      hasNca = true;
    }
  }
  return hasNca ? 'firmware' : 'unknown';
}
