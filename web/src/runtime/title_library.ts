// Virtual Game Card (VGC) library backed by a user-selected NSP folder and local persistence.
// Handles fast PFS0 header inspection, filename/metadata pairing, and inserted vs ejected state.

import { bytesToBase64 } from './base64.ts';

export type VgcStatus = 'inserted' | 'ejected';

export interface VgcTitleRecord {
  titleId: string; // 16-hex-char uppercase, e.g. "01009AA000FAA000"
  version: number; // u32 display/cnmt version
  name: string;
  author: string;
  displayVersion: string;
  cnmtBase64: string; // cached raw .cnmt bytes (or empty if parsed from filename/control)
  nacpBase64: string; // cached 0x4000 control.nacp bytes (or empty)
  iconBase64: string; // cached JPEG icon bytes (or empty)
  fileName: string | null; // matched Base NSP filename in folder
  updateFileName: string | null; // optional matched Update NSP ([...800])
  status: VgcStatus; // 'inserted' = NSP readable in mounted folder/session; 'ejected' = cached locally, NSP unavailable
  lastSeenMs: number;
  lastPlayedMs?: number;
  files?: TitleFile[]; // every game and update file found, kept so that they are only examined once
}

/** A game or update file as it was last examined. */
export interface TitleFile {
  fileName: string;
  size: number;
  modifiedMs: number;
  isUpdate: boolean;
  version: number;
  displayVersion: string;
}

/** A version of a game that the files in the folder can run. */
export interface TitleVersion {
  version: number;
  displayVersion: string;
  fileName: string;
  updateFileName: string | null;
  /** The file was made by combining a game with its update. */
  isCombined: boolean;
}

/** An update that no file in the folder can use. */
export interface UnusedUpdate {
  titleId: string;
  name: string;
  fileName: string;
  /** Only a combined file is there, and updates need the original game. */
  needsOriginal: boolean;
}

export interface ExtractedTitleMeta {
  titleId?: string;
  rawTitleId?: string;
  isUpdate?: boolean;
  isDlc?: boolean;
  version?: number;
  name?: string;
  author?: string;
  displayVersion?: string;
  cnmtBytes?: Uint8Array | null;
  nacpBytes?: Uint8Array | null;
  iconBytes?: Uint8Array | null;
}

export interface InspectedNspFile {
  fileName: string;
  rawTitleId: string | null;
  baseTitleId: string | null;
  isUpdate: boolean;
  isDlc: boolean;
  version: number;
  nameHint: string;
  isCombined: boolean;
}

export type NspMetadataExtractor = (
  nspBytes: Uint8Array,
  fileName: string,
) => Promise<ExtractedTitleMeta | null>;

export interface LibraryScanProgress {
  scanned: number;
  total: number;
  currentFileName: string;
}

export interface Pfs0Entry {
  name: string;
  relativeOffset: number;
  offset: number;
  size: number;
}

export interface Pfs0Header {
  fileCount: number;
  stringTableSize: number;
  dataOffset: number;
  entries: Pfs0Entry[];
}

export interface ParsedNspFileNameHint {
  rawTitleId: string | null;
  baseTitleId: string | null;
  isUpdate: boolean;
  isDlc: boolean;
  version: number;
  name: string;
}

export interface MountedNspPair {
  baseFile: File;
  updateFile: File | null;
}

export interface FolderMountResult {
  mounted: boolean;
  cancelled: boolean;
  folderName: string | null;
  insertedCount: number;
  ejectedCount: number;
  titles: VgcTitleRecord[];
}

type PermissionMode = 'read' | 'readwrite';
type PermissionStateValue = 'granted' | 'denied' | 'prompt';

export interface BrowserFileHandle {
  readonly kind: 'file';
  readonly name: string;
  getFile(): Promise<File>;
}

export interface BrowserDirectoryHandle {
  readonly kind: 'directory';
  readonly name: string;
  values(): AsyncIterableIterator<BrowserFileHandle | BrowserDirectoryHandle>;
  queryPermission?(descriptor?: { mode?: PermissionMode }): Promise<PermissionStateValue>;
  requestPermission?(descriptor?: { mode?: PermissionMode }): Promise<PermissionStateValue>;
}

interface StoredFolderHandleRecord {
  key: 'nsp-folder';
  name: string;
  handle: BrowserDirectoryHandle;
  savedAtMs: number;
}

type MountedFileSource =
  | { kind: 'handle'; handle: BrowserFileHandle; name: string }
  | { kind: 'file'; file: File; name: string };

interface MountedTitleSources {
  base: MountedFileSource | null;
  update: MountedFileSource | null;
}

interface DiscoveredNspCandidate {
  source: MountedFileSource;
  file: File;
  header: Pfs0Header | null;
  rawTitleId: string | null;
  baseTitleId: string | null;
  isUpdate: boolean;
  isDlc: boolean;
  version: number;
  displayVersion: string;
  isCombined: boolean;
  nameHint: string;
  rawCnmtBytes: Uint8Array | null;
  extractedMeta: ExtractedTitleMeta | null;
}

/** Name of the entry that marks a file made by combining a game with its update. */
export const COMBINED_MARKER = 'combined.txt';

const TITLE_LIBRARY_IDB_NAME = 'wasmnx-title-library-v1';
const TITLE_LIBRARY_IDB_VERSION = 1;
const STORE_TITLES = 'titles';
const STORE_HANDLES = 'handles';
const SAVED_FOLDER_KEY = 'nsp-folder';

const PFS0_MAGIC = 0x30534650; // "PFS0"
const HFS0_MAGIC = 0x30534648; // "HFS0"
const XCI_HEAD_MAGIC = 0x44414548; // "HEAD"
const INITIAL_HEADER_READ_BYTES = 64 * 1024;
const MAX_HEADER_READ_BYTES = 4 * 1024 * 1024;
const FULL_NSP_EXTRACT_LIMIT_BYTES = 64 * 1024 * 1024;
const METADATA_SLICE_MAX_ENTRY_BYTES = 32 * 1024 * 1024;
const METADATA_SLICE_MAX_TOTAL_BYTES = 48 * 1024 * 1024;
const MAX_DIRECTORY_WALK_DEPTH = 3;

const utf8Decoder = new TextDecoder('utf-8');
const utf8Encoder = new TextEncoder();

export function normalizeTitleId(titleId: string | bigint | null | undefined): string | null {
  if (typeof titleId === 'bigint') {
    if (titleId <= 0n) return null;
    return titleId.toString(16).toUpperCase().padStart(16, '0');
  }
  if (typeof titleId !== 'string') {
    return null;
  }
  const cleaned = titleId.trim().replace(/^0x/i, '');
  if (!/^[0-9a-fA-F]{16}$/.test(cleaned)) {
    return null;
  }
  return cleaned.toUpperCase();
}

export function getBaseTitleId(rawTitleId: string): string {
  const tid = BigInt(`0x${rawTitleId}`);
  const base = tid & ~0xfffn;
  return base.toString(16).toUpperCase().padStart(16, '0');
}

export function isUpdateTitleId(rawTitleId: string): boolean {
  const tid = BigInt(`0x${rawTitleId}`);
  return (tid & 0xfffn) === 0x800n;
}

export function isDlcTitleId(rawTitleId: string): boolean {
  const tid = BigInt(`0x${rawTitleId}`);
  const low12 = tid & 0xfffn;
  return low12 !== 0n && low12 !== 0x800n;
}

export function getPfs0HeaderByteLength(bytes: Uint8Array): number | null {
  if (bytes.byteLength < 16) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== PFS0_MAGIC && magic !== HFS0_MAGIC) {
    return null;
  }
  const entryStride = magic === HFS0_MAGIC ? 64 : 24;
  const fileCount = view.getUint32(4, true);
  const stringTableSize = view.getUint32(8, true);
  if (fileCount > 65536 || stringTableSize > MAX_HEADER_READ_BYTES) {
    return null;
  }
  const total = 16 + fileCount * entryStride + stringTableSize;
  if (!Number.isSafeInteger(total) || total > MAX_HEADER_READ_BYTES) {
    return null;
  }
  return total;
}

export function parsePfs0Header(bytes: Uint8Array, baseOffset = 0): Pfs0Header | null {
  const dataOffset = getPfs0HeaderByteLength(bytes);
  if (dataOffset === null || dataOffset > bytes.byteLength) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  const entryStride = magic === HFS0_MAGIC ? 64 : 24;
  const fileCount = view.getUint32(4, true);
  const stringTableSize = view.getUint32(8, true);
  const entryTableOffset = 16;
  const stringTableOffset = entryTableOffset + fileCount * entryStride;

  const entries: Pfs0Entry[] = [];
  for (let i = 0; i < fileCount; i += 1) {
    const base = entryTableOffset + i * entryStride;
    const relativeOffset = Number(view.getBigUint64(base, true));
    const size = Number(view.getBigUint64(base + 8, true));
    const nameOffset = view.getUint32(base + 16, true);
    let name = '';
    if (nameOffset < stringTableSize) {
      const start = stringTableOffset + nameOffset;
      let end = start;
      while (end < dataOffset && bytes[end] !== 0) {
        end += 1;
      }
      name = utf8Decoder.decode(bytes.subarray(start, end));
    }
    entries.push({
      name,
      relativeOffset,
      offset: baseOffset + dataOffset + relativeOffset,
      size,
    });
  }

  return {
    fileCount,
    stringTableSize,
    dataOffset: baseOffset + dataOffset,
    entries,
  };
}

export function isGamePackageFileName(fileName: string): boolean {
  return /\.(nsp|xci)$/i.test(fileName);
}

export function parseNspFileNameHint(fileName: string): ParsedNspFileNameHint {
  const baseName = fileName.replace(/^.*[\\/]/, '');
  const withoutExt = baseName.replace(/\.(nsp|xci)$/i, '');

  let rawTitleId: string | null = null;
  const bracketTidMatch = withoutExt.match(/[\[(]([0-9a-fA-F]{16})[\])]/);
  if (bracketTidMatch?.[1]) {
    rawTitleId = bracketTidMatch[1].toUpperCase();
  } else {
    const standaloneTidMatch = withoutExt.match(/(?:^|[^0-9a-fA-F])(01[0-9a-fA-F]{14})(?:$|[^0-9a-fA-F])/);
    if (standaloneTidMatch?.[1]) {
      rawTitleId = standaloneTidMatch[1].toUpperCase();
    }
  }

  let version = 0;
  const verMatch =
    withoutExt.match(/[\[(]v(\d+)[\])]/i) ?? withoutExt.match(/(?:^|[\s._-])v(\d+)(?:$|[\s._-])/i);
  if (verMatch?.[1]) {
    const parsed = Number.parseInt(verMatch[1], 10);
    if (Number.isFinite(parsed) && parsed >= 0) {
      version = parsed >>> 0;
    }
  }

  const hasBaseTag = /[\[(]\s*base\s*[\])]/i.test(withoutExt);
  const hasUpdateTag = /[\[(]\s*(?:upd|update|patch)\s*[\])]/i.test(withoutExt) ||
    /(?:^|[\s._-])(?:upd|update|patch)(?:$|[\s._-])/i.test(withoutExt);
  const hasDlcTag = /[\[(]\s*(?:dlc|aoc)\s*[\])]/i.test(withoutExt);

  let baseTitleId: string | null = null;
  let isUpdate = false;
  let isDlc = false;

  if (rawTitleId) {
    const updateById = isUpdateTitleId(rawTitleId);
    const dlcById = isDlcTitleId(rawTitleId);
    baseTitleId = getBaseTitleId(rawTitleId);
    isUpdate = updateById || (!dlcById && !hasBaseTag && hasUpdateTag);
    isDlc = dlcById || (!isUpdate && hasDlcTag);
  } else {
    isUpdate = !hasBaseTag && hasUpdateTag;
    isDlc = !isUpdate && hasDlcTag;
  }

  const cleanedName = withoutExt
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/\((?:[0-9a-fA-F]{16}|v\d+|base|upd|update|patch|dlc|aoc|us|usa|eu|eur|jp|jpn|world)\)/gi, ' ')
    .replace(/(?:^|[\s._-])01[0-9a-fA-F]{14}(?:$|[\s._-])/g, ' ')
    .replace(/(?:^|[\s._-])v\d+(?:$|[\s._-])/gi, ' ')
    .replace(/(?:^|[\s._-])(?:upd|update|patch|base)(?:$|[\s._-])/gi, ' ')
    .replace(/_/g, ' ')
    .replace(/\s+/g, ' ')
    .replace(/^[\s-]+|[\s-]+$/g, '')
    .trim();

  return {
    rawTitleId,
    baseTitleId,
    isUpdate,
    isDlc,
    version,
    name: cleanedName || withoutExt || baseName,
  };
}

async function readPartitionHeaderAtOffset(
  blob: Blob,
  offset: number,
  maxBytes?: number,
): Promise<Pfs0Header | null> {
  if (offset < 0 || offset + 16 > blob.size) {
    return null;
  }
  const limit = maxBytes !== undefined ? Math.min(blob.size - offset, maxBytes) : blob.size - offset;
  const initialSize = Math.min(limit, INITIAL_HEADER_READ_BYTES);
  if (initialSize < 16) {
    return null;
  }
  const initialBytes = new Uint8Array(await blob.slice(offset, offset + initialSize).arrayBuffer());
  const fullHeaderSize = getPfs0HeaderByteLength(initialBytes);
  if (fullHeaderSize === null) {
    return null;
  }
  if (fullHeaderSize <= initialBytes.byteLength) {
    return parsePfs0Header(initialBytes, offset);
  }
  if (fullHeaderSize > limit) {
    return null;
  }
  const exactBytes = new Uint8Array(await blob.slice(offset, offset + fullHeaderSize).arrayBuffer());
  return parsePfs0Header(exactBytes, offset);
}

async function readXciSecureHeaderFromBlob(
  blob: Blob,
  initialBytes: Uint8Array,
): Promise<Pfs0Header | null> {
  if (initialBytes.byteLength < 0x200) {
    return null;
  }
  const view = new DataView(initialBytes.buffer, initialBytes.byteOffset, initialBytes.byteLength);
  let headBase = -1;
  if (view.getUint32(0x100, true) === XCI_HEAD_MAGIC) {
    headBase = 0;
  } else if (initialBytes.byteLength >= 0x1200 && view.getUint32(0x1100, true) === XCI_HEAD_MAGIC) {
    headBase = 0x1000;
  } else {
    return null;
  }

  const hfs0Offset = Number(view.getBigUint64(headBase + 0x130, true));
  const rootOff = headBase + hfs0Offset;
  if (!Number.isSafeInteger(rootOff) || rootOff < headBase + 0x200 || rootOff + 16 > blob.size) {
    return null;
  }

  const rootHfs0 = await readPartitionHeaderAtOffset(blob, rootOff);
  if (!rootHfs0) {
    return null;
  }
  const partition =
    rootHfs0.entries.find((e) => e.name === 'secure') ??
    rootHfs0.entries.find((e) => e.name === 'normal');
  if (!partition || partition.offset + 16 > blob.size) {
    return null;
  }
  return readPartitionHeaderAtOffset(blob, partition.offset, partition.size);
}

export async function readPfs0HeaderFromBlob(blob: Blob): Promise<Pfs0Header | null> {
  const initialSize = Math.min(blob.size, INITIAL_HEADER_READ_BYTES);
  if (initialSize < 16) {
    return null;
  }
  const initialBytes = new Uint8Array(await blob.slice(0, initialSize).arrayBuffer());
  const fullHeaderSize = getPfs0HeaderByteLength(initialBytes);
  if (fullHeaderSize !== null) {
    if (fullHeaderSize <= initialBytes.byteLength) {
      return parsePfs0Header(initialBytes, 0);
    }
    if (fullHeaderSize > blob.size) {
      return null;
    }
    const exactBytes = new Uint8Array(await blob.slice(0, fullHeaderSize).arrayBuffer());
    return parsePfs0Header(exactBytes, 0);
  }
  return readXciSecureHeaderFromBlob(blob, initialBytes);
}

export async function buildMetadataPfs0Slice(
  blob: Blob,
  header: Pfs0Header,
): Promise<Uint8Array | null> {
  if (blob.size <= FULL_NSP_EXTRACT_LIMIT_BYTES) {
    return new Uint8Array(await blob.arrayBuffer());
  }

  const selected: Pfs0Entry[] = [];
  let payloadTotal = 0;

  for (const entry of header.entries) {
    const lower = entry.name.toLowerCase();
    const isMetaSidecar =
      lower.endsWith('.tik') ||
      lower.endsWith('.cert') ||
      lower.endsWith('.cnmt') ||
      lower.endsWith('.cnmt.xml') ||
      lower.endsWith('.cnmt.nca');
    const isSmallNca = lower.endsWith('.nca') && entry.size <= METADATA_SLICE_MAX_ENTRY_BYTES;
    if (!isMetaSidecar && !isSmallNca) {
      continue;
    }
    if (entry.offset + entry.size > blob.size) {
      continue;
    }
    if (payloadTotal + entry.size > METADATA_SLICE_MAX_TOTAL_BYTES) {
      continue;
    }
    selected.push(entry);
    payloadTotal += entry.size;
  }

  if (selected.length === 0) {
    return null;
  }

  const encodedNames = selected.map((entry) => utf8Encoder.encode(entry.name));
  let stringTableSize = 0;
  for (const nameBytes of encodedNames) {
    stringTableSize += nameBytes.byteLength + 1;
  }
  // Align data start to 16 bytes for clean NCA reads.
  const unalignedHeader = 16 + selected.length * 24 + stringTableSize;
  const padBytes = (16 - (unalignedHeader % 16)) % 16;
  const paddedStringTableSize = stringTableSize + padBytes;
  const dataOffset = 16 + selected.length * 24 + paddedStringTableSize;

  const out = new Uint8Array(dataOffset + payloadTotal);
  const view = new DataView(out.buffer);
  view.setUint32(0, PFS0_MAGIC, true);
  view.setUint32(4, selected.length, true);
  view.setUint32(8, paddedStringTableSize, true);
  view.setUint32(12, 0, true);

  let strCursor = 0;
  let relCursor = 0;
  const strBase = 16 + selected.length * 24;

  for (let i = 0; i < selected.length; i += 1) {
    const entry = selected[i]!;
    const nameBytes = encodedNames[i]!;
    const entryBase = 16 + i * 24;
    view.setBigUint64(entryBase, BigInt(relCursor), true);
    view.setBigUint64(entryBase + 8, BigInt(entry.size), true);
    view.setUint32(entryBase + 16, strCursor, true);
    view.setUint32(entryBase + 20, 0, true);

    out.set(nameBytes, strBase + strCursor);
    out[strBase + strCursor + nameBytes.byteLength] = 0;
    strCursor += nameBytes.byteLength + 1;

    const entryData = new Uint8Array(await blob.slice(entry.offset, entry.offset + entry.size).arrayBuffer());
    out.set(entryData, dataOffset + relCursor);
    relCursor += entry.size;
  }

  return out;
}

function parseRawCnmtHeader(bytes: Uint8Array): {
  rawTitleId: string;
  version: number;
  isUpdate: boolean;
  isDlc: boolean;
} | null {
  if (bytes.byteLength < 0x20) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tid = view.getBigUint64(0x00, true);
  if (tid === 0n) {
    return null;
  }
  const rawTitleId = tid.toString(16).toUpperCase().padStart(16, '0');
  const version = view.getUint32(0x08, true);
  const metaType = bytes[0x0c]!;
  return {
    rawTitleId,
    version,
    isUpdate: metaType === 0x81 || isUpdateTitleId(rawTitleId),
    isDlc: metaType === 0x82 || isDlcTitleId(rawTitleId),
  };
}

function parseCnmtXmlMetadata(xmlText: string): {
  rawTitleId: string | null;
  version: number | null;
  isUpdate: boolean | null;
  isDlc: boolean | null;
} {
  const idMatch = xmlText.match(/<Id>\s*(?:0x)?([0-9a-fA-F]{16})\s*<\/Id>/i);
  const verMatch = xmlText.match(/<Version>\s*(\d+)\s*<\/Version>/i);
  const typeMatch = xmlText.match(/<Type>\s*([A-Za-z]+)\s*<\/Type>/i);
  const typeLower = typeMatch?.[1]?.toLowerCase() ?? '';
  // Null leaves the question to the title ID.
  const otherType = typeLower === 'application' ? false : null;
  return {
    rawTitleId: idMatch?.[1] ? idMatch[1].toUpperCase() : null,
    version: verMatch?.[1] ? Number.parseInt(verMatch[1], 10) >>> 0 : null,
    isUpdate: typeLower === 'patch' || otherType,
    isDlc: typeLower === 'addoncontent' || otherType,
  };
}

function inferFolderNameFromFiles(files: readonly File[]): string {
  for (const file of files) {
    const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
    if (rel && rel.includes('/')) {
      const firstSeg = rel.split('/')[0]?.trim();
      if (firstSeg) {
        return firstSeg;
      }
    }
  }
  return 'Game Folder';
}

function formatVersionFallback(version: number): string {
  if (version <= 0) {
    return '1.0.0';
  }
  const major = (version >>> 16) & 0xffff;
  return major > 0 ? `v${major}` : `v${version}`;
}

interface VersionOption {
  version: number;
  base: DiscoveredNspCandidate;
  update: DiscoveredNspCandidate | null;
}

interface MountedTitle {
  options: VersionOption[]; // newest first
  files: TitleFile[];
}

/**
 * Lists the versions that a set of files can run, newest first. Updates only fit the original game,
 * which is the oldest base file that was not combined.
 */
function listVersionOptions(candidates: readonly DiscoveredNspCandidate[]): VersionOption[] {
  const bases = candidates
    .filter((candidate) => !candidate.isUpdate)
    .sort((a, b) => a.version - b.version || b.file.size - a.file.size);
  const original = bases.find((base) => !base.isCombined) ?? null;

  const options = new Map<number, VersionOption>();
  if (original) {
    for (const update of candidates) {
      if (update.isUpdate) options.set(update.version, { version: update.version, base: original, update });
    }
  }
  for (const base of bases) {
    const existing = options.get(base.version);
    // One file is simpler than two, but an update of unknown version must not hide behind the game
    if (existing && (!existing.update || base.version === original?.version)) continue;
    options.set(base.version, { version: base.version, base, update: null });
  }
  return Array.from(options.values()).sort((a, b) => b.version - a.version);
}

function toTitleFile(candidate: DiscoveredNspCandidate): TitleFile {
  return {
    fileName: candidate.source.name,
    size: candidate.file.size,
    modifiedMs: candidate.file.lastModified,
    isUpdate: candidate.isUpdate,
    version: candidate.version,
    displayVersion: candidate.displayVersion,
  };
}

function toMountedSources({ base, update }: VersionOption): MountedTitleSources {
  return { base: base.source, update: update?.source ?? null };
}

export class TitleLibrary {
  #chosenVersion: (titleId: string) => number | undefined;
  #mountedTitles = new Map<string, MountedTitle>();
  #unusedUpdates: UnusedUpdate[] = [];
  #mountedFiles: File[] = [];
  #db: IDBDatabase | null = null;
  #initPromise: Promise<void> | null = null;
  #hydrated = false;
  #memTitles = new Map<string, VgcTitleRecord>();
  #memHandles = new Map<string, StoredFolderHandleRecord>();

  #records = new Map<string, VgcTitleRecord>();
  #mountedTitleSources = new Map<string, MountedTitleSources>();
  #mountedDirHandle: BrowserDirectoryHandle | null = null;
  #savedDirHandle: BrowserDirectoryHandle | null = null;
  #savedFolderName: string | null = null;
  #mountedFolderName: string | null = null;

  /** `chosenVersion` returns the version the user picked for a game, or undefined for the newest. */
  constructor(chosenVersion: (titleId: string) => number | undefined = () => undefined) {
    this.#chosenVersion = chosenVersion;
  }

  async init(
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<void> {
    await this.#ensureInit();

    const savedFolder = await this.#readSavedFolderHandle();
    if (savedFolder) {
      this.#savedDirHandle = savedFolder.handle;
      this.#savedFolderName = savedFolder.name;

      // Silent permission probe only (no user gesture required).
      if (!this.#mountedFolderName && typeof savedFolder.handle.queryPermission === 'function') {
        try {
          const perm = await savedFolder.handle.queryPermission({ mode: 'read' });
          if (perm === 'granted') {
            await this.mountDirectoryHandle(savedFolder.handle, extractor, onProgress);
          }
        } catch {
          // Leave saved handle available for 1-click Remount Folder.
        }
      }
    }
  }

  supportsDirectoryPicker(): boolean {
    if (typeof window === 'undefined') {
      return false;
    }
    const win = window as unknown as { showDirectoryPicker?: unknown };
    return typeof win.showDirectoryPicker === 'function';
  }

  getMountedFolderName(): string | null {
    return this.#mountedFolderName;
  }

  getSavedFolderName(): string | null {
    return this.#savedFolderName;
  }

  hasSavedFolderHandle(): boolean {
    return this.#savedDirHandle !== null;
  }

  getTitles(): VgcTitleRecord[] {
    return Array.from(this.#records.values())
      .map((rec) => ({ ...rec, lastPlayedMs: rec.lastPlayedMs ?? 0 }))
      .sort((a, b) => {
        const playedA = a.lastPlayedMs ?? 0;
        const playedB = b.lastPlayedMs ?? 0;
        if (playedA !== playedB) {
          return playedB - playedA;
        }
        if (a.status !== b.status) {
          return a.status === 'inserted' ? -1 : 1;
        }
        const nameCmp = a.name.localeCompare(b.name, undefined, { sensitivity: 'base' });
        if (nameCmp !== 0) {
          return nameCmp;
        }
        return a.titleId.localeCompare(b.titleId);
      });
  }

  getTitle(titleId: string): VgcTitleRecord | null {
    const norm = normalizeTitleId(titleId);
    if (!norm) return null;
    const rec = this.#records.get(norm);
    return rec ? { ...rec } : null;
  }

  /** The versions of a game that can be started, newest first. */
  getVersions(titleId: string): TitleVersion[] {
    const mounted = this.#mountedTitles.get(normalizeTitleId(titleId) ?? '');
    if (!mounted) return [];
    return mounted.options.map(({ version, base, update }) => ({
      version,
      displayVersion: (update ?? base).displayVersion || formatVersionFallback(version),
      fileName: base.source.name,
      updateFileName: update?.source.name ?? null,
      isCombined: base.isCombined,
    }));
  }

  /** The file that updates of a game can be added to. */
  async readOriginalFile(titleId: string): Promise<File | null> {
    const options = this.#mountedTitles.get(normalizeTitleId(titleId) ?? '')?.options ?? [];
    const original = options.find((option) => !option.base.isCombined);
    try {
      return original ? await this.#resolveSourceFile(original.base.source) : null;
    } catch {
      return null;
    }
  }

  getUnusedUpdates(): UnusedUpdate[] {
    return this.#unusedUpdates;
  }

  /** The folder the games are in, when the browser gives access to it. */
  getMountedDirectory(): BrowserDirectoryHandle | null {
    return this.#mountedDirHandle;
  }

  /** Switches every mounted game whose chosen version changed. Returns whether any did. */
  async applyChosenVersions(extractor?: NspMetadataExtractor): Promise<boolean> {
    let changed = false;
    for (const titleId of this.#mountedTitles.keys()) {
      const option = this.#activeOption(titleId);
      const record = this.#records.get(titleId);
      if (!option || !record) continue;
      const updateName = option.update?.source.name ?? null;
      if (record.fileName === option.base.source.name && record.updateFileName === updateName) continue;
      await this.#activateTitle(titleId, extractor);
      changed = true;
    }
    return changed;
  }

  async selectDirectory(
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    await this.#ensureInit();
    if (!this.supportsDirectoryPicker()) {
      throw new Error('Folder picker is not supported in this browser.');
    }

    const picker = (
      window as unknown as {
        showDirectoryPicker: (options?: { mode?: PermissionMode }) => Promise<BrowserDirectoryHandle>;
      }
    ).showDirectoryPicker;

    let dirHandle: BrowserDirectoryHandle;
    try {
      dirHandle = await picker({ mode: 'read' });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return {
          mounted: false,
          cancelled: true,
          folderName: this.#mountedFolderName,
          insertedCount: this.#countByStatus('inserted'),
          ejectedCount: this.#countByStatus('ejected'),
          titles: this.getTitles(),
        };
      }
      throw err;
    }

    await this.#saveFolderHandle(dirHandle);
    return this.mountDirectoryHandle(dirHandle, extractor, onProgress);
  }

  async remountSavedDirectory(
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    await this.#ensureInit();
    const handle = this.#savedDirHandle;
    if (!handle) {
      throw new Error('No saved Game Folder found. Select a Game Folder first.');
    }

    let granted = true;
    if (typeof handle.queryPermission === 'function') {
      const current = await handle.queryPermission({ mode: 'read' });
      if (current !== 'granted') {
        if (typeof handle.requestPermission === 'function') {
          granted = (await handle.requestPermission({ mode: 'read' })) === 'granted';
        } else {
          granted = false;
        }
      }
    }

    if (!granted) {
      throw new Error(`Read permission was not granted for "${handle.name}".`);
    }

    return this.mountDirectoryHandle(handle, extractor, onProgress);
  }

  async rescanMountedDirectory(
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    await this.#ensureInit();
    if (this.#mountedDirHandle) {
      return this.mountDirectoryHandle(this.#mountedDirHandle, extractor, onProgress);
    }
    if (this.#mountedFolderName) {
      // FileList-mounted session: re-run extraction on already-mounted session files.
      return this.mountFileList(this.#mountedFiles, this.#mountedFolderName, extractor, onProgress);
    }
    if (this.#savedDirHandle) {
      return this.remountSavedDirectory(extractor, onProgress);
    }
    throw new Error('No Game Folder is mounted.');
  }

  async mountDirectoryHandle(
    dirHandle: BrowserDirectoryHandle,
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    await this.#ensureInit();
    const sources: MountedFileSource[] = [];
    await this.#collectNspHandles(dirHandle, sources, 0);
    this.#mountedDirHandle = dirHandle;
    this.#mountedFiles = [];
    this.#savedDirHandle = dirHandle;
    this.#savedFolderName = dirHandle.name;
    return this.#reconcileMountedSources(dirHandle.name, sources, extractor, onProgress);
  }

  async mountFileList(
    files: FileList | readonly File[],
    folderName?: string,
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    await this.#ensureInit();
    const allFiles = Array.from(files);
    const nspFiles = allFiles.filter((f) => isGamePackageFileName(f.name));
    const resolvedName = folderName?.trim() || inferFolderNameFromFiles(allFiles);
    const sources: MountedFileSource[] = nspFiles.map((file) => ({
      kind: 'file',
      file,
      name: file.name,
    }));
    this.#mountedDirHandle = null;
    this.#mountedFiles = nspFiles;
    return this.#reconcileMountedSources(resolvedName, sources, extractor, onProgress);
  }

  async unmountFolder(): Promise<void> {
    await this.#ensureInit();
    this.#mountedDirHandle = null;
    this.#mountedFolderName = null;
    this.#forgetMountedTitles();

    for (const [titleId, rec] of this.#records.entries()) {
      if (rec.status !== 'ejected') {
        const updated: VgcTitleRecord = { ...rec, status: 'ejected' };
        this.#records.set(titleId, updated);
        await this.#putTitle(updated);
      }
    }
  }

  async inspectSingleNspFile(file: File): Promise<InspectedNspFile> {
    const candidate = await this.#inspectNspSource({
      kind: 'file',
      file,
      name: file.name,
    });
    return {
      fileName: file.name,
      rawTitleId: candidate.rawTitleId,
      baseTitleId: candidate.baseTitleId,
      isUpdate: candidate.isUpdate,
      isDlc: candidate.isDlc,
      version: candidate.version,
      nameHint: candidate.nameHint,
      isCombined: candidate.isCombined,
    };
  }

  async registerSingleLoadedNsp(
    baseFile: File,
    updateFile: File | null = null,
    extractor?: NspMetadataExtractor,
  ): Promise<VgcTitleRecord | null> {
    await this.#ensureInit();
    const baseCandidate = await this.#inspectNspSource({
      kind: 'file',
      file: baseFile,
      name: baseFile.name,
    });
    if (baseCandidate.isUpdate || baseCandidate.isDlc) {
      return null;
    }
    const updateCandidate = updateFile
      ? await this.#inspectNspSource({
          kind: 'file',
          file: updateFile,
          name: updateFile.name,
        })
      : null;
    if (updateCandidate) updateCandidate.isUpdate = true;

    let extracted: ExtractedTitleMeta | null = null;
    if (extractor) {
      extracted = await this.#extractFromCandidate(baseCandidate, extractor);
      if (extracted?.isUpdate || extracted?.isDlc) {
        return null;
      }
    }

    const extractedTid = normalizeTitleId(extracted?.titleId);
    const baseTitleId =
      (extractedTid ? getBaseTitleId(extractedTid) : null) ??
      baseCandidate.baseTitleId ??
      updateCandidate?.baseTitleId ??
      null;

    if (!baseTitleId) {
      return null;
    }

    let updateExtracted: ExtractedTitleMeta | null = null;
    if (updateCandidate && extractor) {
      updateExtracted = await this.#extractFromCandidate(updateCandidate, extractor);
    }
    this.#adoptExtractedVersion(baseCandidate, extracted);
    if (updateCandidate) this.#adoptExtractedVersion(updateCandidate, updateExtracted);

    const prev = this.#records.get(baseTitleId) ?? null;
    const record = this.#mergeTitleRecord(
      baseTitleId,
      prev,
      baseCandidate,
      updateCandidate,
      extracted,
      updateExtracted,
      'inserted',
    );
    record.lastPlayedMs = Date.now();

    this.#records.set(baseTitleId, record);
    this.#mountedTitleSources.set(baseTitleId, {
      base: baseCandidate.source,
      update: updateCandidate?.source ?? null,
    });
    await this.#putTitle(record);
    return { ...record };
  }

  async recordTitlePlayed(titleId: string, playedAtMs = Date.now()): Promise<void> {
    await this.#ensureInit();
    const norm = normalizeTitleId(titleId);
    if (!norm) return;
    const prev = this.#records.get(norm);
    if (!prev) return;
    const updated: VgcTitleRecord = { ...prev, lastPlayedMs: playedAtMs };
    this.#records.set(norm, updated);
    await this.#putTitle(updated);
  }

  async readMountedNspPair(titleId: string): Promise<MountedNspPair | null> {
    const norm = normalizeTitleId(titleId);
    if (!norm) {
      return null;
    }
    const sources = this.#mountedTitleSources.get(norm);
    if (!sources || !sources.base) {
      return null;
    }
    try {
      const baseFile = await this.#resolveSourceFile(sources.base);
      const updateFile = sources.update ? await this.#resolveSourceFile(sources.update) : null;
      return { baseFile, updateFile };
    } catch {
      return null;
    }
  }

  async markTitleEjected(titleId: string): Promise<void> {
    await this.#ensureInit();
    const norm = normalizeTitleId(titleId);
    if (!norm) return;
    this.#mountedTitleSources.delete(norm);
    const prev = this.#records.get(norm);
    if (prev && prev.status !== 'ejected') {
      const updated: VgcTitleRecord = { ...prev, status: 'ejected' };
      this.#records.set(norm, updated);
      await this.#putTitle(updated);
    }
  }

  async clear(): Promise<void> {
    await this.#ensureInit();
    this.#records.clear();
    this.#forgetMountedTitles();
    this.#mountedDirHandle = null;
    this.#savedDirHandle = null;
    this.#savedFolderName = null;
    this.#mountedFolderName = null;

    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction([STORE_TITLES, STORE_HANDLES], 'readwrite');
        tx.objectStore(STORE_TITLES).clear();
        tx.objectStore(STORE_HANDLES).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }
    this.#memTitles.clear();
    this.#memHandles.clear();
  }

  #forgetMountedTitles(): void {
    this.#mountedFiles = [];
    this.#mountedTitleSources.clear();
    this.#mountedTitles.clear();
    this.#unusedUpdates = [];
  }

  async #reconcileMountedSources(
    folderName: string,
    sources: readonly MountedFileSource[],
    extractor?: NspMetadataExtractor,
    onProgress?: (progress: LibraryScanProgress) => void,
  ): Promise<FolderMountResult> {
    const candidates: DiscoveredNspCandidate[] = [];
    for (let i = 0; i < sources.length; i += 1) {
      const source = sources[i]!;
      onProgress?.({
        scanned: i,
        total: sources.length,
        currentFileName: source.name,
      });
      try {
        const candidate = await this.#inspectNspSource(source);
        candidates.push(candidate);
      } catch {
        // Skip unreadable entries cleanly.
      }
    }

    const groups = new Map<string, DiscoveredNspCandidate[]>();

    for (const candidate of candidates) {
      if (candidate.isDlc) {
        continue;
      }
      let titleId = candidate.baseTitleId;
      // If filename + PFS0 header lacked a titleId, ask extractor if available.
      if (!titleId && extractor) {
        candidate.extractedMeta = await this.#extractFromCandidate(candidate, extractor);
        const rawNorm = normalizeTitleId(candidate.extractedMeta?.rawTitleId ?? candidate.extractedMeta?.titleId);
        if (rawNorm) {
          candidate.rawTitleId = rawNorm;
          candidate.isUpdate =
            typeof candidate.extractedMeta?.isUpdate === 'boolean'
              ? candidate.extractedMeta.isUpdate
              : isUpdateTitleId(rawNorm);
          candidate.isDlc =
            typeof candidate.extractedMeta?.isDlc === 'boolean'
              ? candidate.extractedMeta.isDlc
              : isDlcTitleId(rawNorm);
          candidate.baseTitleId = getBaseTitleId(rawNorm);
          titleId = candidate.baseTitleId;
        }
      }

      if (!titleId || candidate.isDlc) {
        continue;
      }

      const group = groups.get(titleId);
      if (group) group.push(candidate);
      else groups.set(titleId, [candidate]);
    }

    this.#mountedTitleSources.clear();
    this.#mountedTitles.clear();
    this.#unusedUpdates = [];
    const insertedTitleIds = new Set<string>();
    const groupEntries = Array.from(groups.entries());

    for (let i = 0; i < groupEntries.length; i += 1) {
      const [baseTitleId, group] = groupEntries[i]!;
      onProgress?.({
        scanned: i + 1,
        total: groupEntries.length,
        currentFileName: group[0]!.source.name,
      });
      const known = this.#records.get(baseTitleId)?.files ?? [];
      for (const candidate of group) await this.#examineCandidate(candidate, known, extractor);

      const files = group.filter((candidate) => !candidate.isDlc);
      const options = listVersionOptions(files);
      const usesUpdates = options.some((option) => option.update);
      if (!usesUpdates) this.#reportUnusedUpdates(baseTitleId, files, options);
      if (options.length === 0) continue;

      insertedTitleIds.add(baseTitleId);
      this.#mountedTitles.set(baseTitleId, { options, files: files.map(toTitleFile) });
      await this.#activateTitle(baseTitleId, extractor);
    }

    // Any previously cached title missing from the mounted folder transitions to 'ejected'
    // while preserving its cached .cnmt, control.nacp, and cover icon bytes.
    for (const [titleId, prev] of this.#records.entries()) {
      if (!insertedTitleIds.has(titleId) && prev.status !== 'ejected') {
        const ejected: VgcTitleRecord = {
          ...prev,
          status: 'ejected',
        };
        this.#records.set(titleId, ejected);
        await this.#putTitle(ejected);
      }
    }

    this.#mountedFolderName = folderName;
    onProgress?.({
      scanned: sources.length,
      total: sources.length,
      currentFileName: '',
    });

    return {
      mounted: true,
      cancelled: false,
      folderName,
      insertedCount: this.#countByStatus('inserted'),
      ejectedCount: this.#countByStatus('ejected'),
      titles: this.getTitles(),
    };
  }

  /** Finds out what a file holds, from what is already known about it if it did not change. */
  async #examineCandidate(
    candidate: DiscoveredNspCandidate,
    known: readonly TitleFile[],
    extractor?: NspMetadataExtractor,
  ): Promise<void> {
    const same = known.find(
      (file) =>
        file.fileName === candidate.source.name &&
        file.size === candidate.file.size &&
        file.modifiedMs === candidate.file.lastModified,
    );
    if (same) {
      candidate.isUpdate = same.isUpdate;
      candidate.version = same.version;
      candidate.displayVersion = same.displayVersion;
      return;
    }
    if (!extractor) return;
    candidate.extractedMeta ??= await this.#extractFromCandidate(candidate, extractor);
    const meta = candidate.extractedMeta;
    if (!meta) return;
    // File names can lack the tags that tell an update or add-on from the game itself.
    if (meta.isUpdate) candidate.isUpdate = true;
    if (meta.isDlc) candidate.isDlc = true;
    this.#adoptExtractedVersion(candidate, meta);
  }

  #adoptExtractedVersion(candidate: DiscoveredNspCandidate, meta: ExtractedTitleMeta | null): void {
    candidate.version = Math.max(candidate.version, meta?.version ?? 0);
    candidate.displayVersion = meta?.displayVersion?.trim() ?? '';
  }

  #reportUnusedUpdates(
    titleId: string,
    files: readonly DiscoveredNspCandidate[],
    options: readonly VersionOption[],
  ): void {
    const newest = options[0]?.version ?? -1;
    for (const file of files) {
      // Updates that a combined file already contains are no loss.
      if (!file.isUpdate || file.version <= newest) continue;
      this.#unusedUpdates.push({
        titleId,
        name: file.extractedMeta?.name?.trim() || this.#records.get(titleId)?.name || file.nameHint,
        fileName: file.source.name,
        needsOriginal: options.length > 0,
      });
    }
  }

  #activeOption(titleId: string): VersionOption | null {
    const options = this.#mountedTitles.get(titleId)?.options ?? [];
    const chosen = this.#chosenVersion(titleId);
    return options.find((option) => option.version === chosen) ?? options[0] ?? null;
  }

  /** Makes the chosen version of a mounted game the one that starts and is shown. */
  async #activateTitle(titleId: string, extractor?: NspMetadataExtractor): Promise<void> {
    const option = this.#activeOption(titleId);
    if (!option) return;
    const { base, update } = option;
    this.#mountedTitleSources.set(titleId, toMountedSources(option));

    const prev = this.#records.get(titleId) ?? null;
    const prevHasCorruptName = Boolean(
      prev?.nacpBase64 && (!prev.name || /[\x00-\x1f\x7f\ufffd]/.test(prev.name)),
    );
    const needsExtract =
      !prev ||
      prevHasCorruptName ||
      (!prev.nacpBase64 && !prev.iconBase64) ||
      prev.fileName !== base.source.name ||
      prev.updateFileName !== (update?.source.name ?? null);
    if (needsExtract && extractor) {
      base.extractedMeta ??= await this.#extractFromCandidate(base, extractor);
      if (update) update.extractedMeta ??= await this.#extractFromCandidate(update, extractor);
    }

    const record = this.#mergeTitleRecord(
      titleId,
      prev,
      base,
      update,
      base.extractedMeta,
      update?.extractedMeta ?? null,
      'inserted',
    );
    record.files = this.#mountedTitles.get(titleId)?.files ?? [];
    this.#records.set(titleId, record);
    await this.#putTitle(record);
  }

  async #inspectNspSource(source: MountedFileSource): Promise<DiscoveredNspCandidate> {
    const file = await this.#resolveSourceFile(source);
    const hint = parseNspFileNameHint(source.name);
    const header = await readPfs0HeaderFromBlob(file);

    let rawTitleId = hint.rawTitleId;
    let baseTitleId = hint.baseTitleId;
    let isUpdate = hint.isUpdate;
    let isDlc = hint.isDlc;
    let version = hint.version;
    let rawCnmtBytes: Uint8Array | null = null;

    if (header) {
      for (const entry of header.entries) {
        const lower = entry.name.toLowerCase();

        // Check .tik filename (<32-hex-rights-id>.tik) if filename lacked Title ID.
        if (!rawTitleId && lower.endsWith('.tik')) {
          const stem = lower.slice(0, -4);
          if (/^[0-9a-f]{32}$/.test(stem)) {
            rawTitleId = stem.slice(0, 16).toUpperCase();
            baseTitleId = getBaseTitleId(rawTitleId);
            isUpdate = isUpdateTitleId(rawTitleId);
            isDlc = isDlcTitleId(rawTitleId);
          }
        }

        // Parse small unencrypted .cnmt.xml sidecar if present.
        if (lower.endsWith('.cnmt.xml') && entry.size > 0 && entry.size <= 128 * 1024) {
          if (entry.offset + entry.size <= file.size) {
            const xmlBytes = new Uint8Array(
              await file.slice(entry.offset, entry.offset + entry.size).arrayBuffer(),
            );
            const parsedXml = parseCnmtXmlMetadata(utf8Decoder.decode(xmlBytes));
            if (parsedXml.rawTitleId && !rawTitleId) {
              rawTitleId = parsedXml.rawTitleId;
              baseTitleId = getBaseTitleId(rawTitleId);
            }
            if (parsedXml.version !== null && version === 0) {
              version = parsedXml.version;
            }
            if (parsedXml.isUpdate !== null) {
              isUpdate = parsedXml.isUpdate;
            }
            if (parsedXml.isDlc !== null) {
              isDlc = parsedXml.isDlc;
            }
          }
        }

        // Read raw unencrypted .cnmt payload (not .cnmt.nca) if present in PFS0.
        if (
          lower.endsWith('.cnmt') &&
          !lower.endsWith('.cnmt.nca') &&
          entry.size >= 0x20 &&
          entry.size <= 256 * 1024 &&
          entry.offset + entry.size <= file.size
        ) {
          rawCnmtBytes = new Uint8Array(
            await file.slice(entry.offset, entry.offset + entry.size).arrayBuffer(),
          );
          const parsedCnmt = parseRawCnmtHeader(rawCnmtBytes);
          if (parsedCnmt) {
            rawTitleId = parsedCnmt.rawTitleId;
            baseTitleId = getBaseTitleId(parsedCnmt.rawTitleId);
            isUpdate = parsedCnmt.isUpdate;
            isDlc = parsedCnmt.isDlc;
            if (parsedCnmt.version > version) {
              version = parsedCnmt.version;
            }
          }
        }
      }
    }

    const isCombined = header?.entries.some((entry) => entry.name === COMBINED_MARKER) ?? false;
    if (isCombined) {
      // Its ticket still carries the ID of the update that went into it
      rawTitleId = baseTitleId;
      isUpdate = false;
    }

    return {
      source,
      file,
      header,
      rawTitleId,
      baseTitleId,
      isUpdate,
      isDlc,
      version,
      displayVersion: '',
      isCombined,
      nameHint: hint.name,
      rawCnmtBytes,
      extractedMeta: null,
    };
  }

  async #extractFromCandidate(
    candidate: DiscoveredNspCandidate,
    extractor: NspMetadataExtractor,
  ): Promise<ExtractedTitleMeta | null> {
    try {
      let payload: Uint8Array | null = null;
      if (candidate.header) {
        payload = await buildMetadataPfs0Slice(candidate.file, candidate.header);
      } else if (candidate.file.size <= FULL_NSP_EXTRACT_LIMIT_BYTES) {
        payload = new Uint8Array(await candidate.file.arrayBuffer());
      }
      if (!payload || payload.byteLength === 0) {
        return null;
      }
      return await extractor(payload, candidate.source.name);
    } catch {
      return null;
    }
  }

  #mergeTitleRecord(
    baseTitleId: string,
    prev: VgcTitleRecord | null,
    base: DiscoveredNspCandidate,
    update: DiscoveredNspCandidate | null,
    baseExtracted: ExtractedTitleMeta | null,
    updateExtracted: ExtractedTitleMeta | null,
    status: VgcStatus,
  ): VgcTitleRecord {
    const cnmtBytes =
      updateExtracted?.cnmtBytes ??
      baseExtracted?.cnmtBytes ??
      update?.rawCnmtBytes ??
      base.rawCnmtBytes ??
      null;
    const nacpBytes = updateExtracted?.nacpBytes ?? baseExtracted?.nacpBytes ?? null;
    const iconBytes = updateExtracted?.iconBytes ?? baseExtracted?.iconBytes ?? null;

    const active = update ?? base;
    const sameFiles = prev?.fileName === base.source.name && prev.updateFileName === (update?.source.name ?? null);
    const known = sameFiles ? prev : null;
    const version = active.version || known?.version || 0;

    const name =
      updateExtracted?.name?.trim() ||
      baseExtracted?.name?.trim() ||
      prev?.name ||
      base.nameHint ||
      `Title ${baseTitleId}`;

    const author =
      updateExtracted?.author?.trim() ||
      baseExtracted?.author?.trim() ||
      prev?.author ||
      '';

    const displayVersion =
      active.displayVersion || known?.displayVersion || formatVersionFallback(version);

    const cnmtBase64 = cnmtBytes && cnmtBytes.byteLength > 0
      ? bytesToBase64(cnmtBytes)
      : prev?.cnmtBase64 ?? '';
    const nacpBase64 = nacpBytes && nacpBytes.byteLength > 0
      ? bytesToBase64(nacpBytes)
      : prev?.nacpBase64 ?? '';
    const iconBase64 = iconBytes && iconBytes.byteLength > 0
      ? bytesToBase64(iconBytes)
      : prev?.iconBase64 ?? '';

    return {
      titleId: baseTitleId,
      version,
      name,
      author,
      displayVersion,
      cnmtBase64,
      nacpBase64,
      iconBase64,
      fileName: base.source.name,
      updateFileName: update ? update.source.name : null,
      status,
      lastSeenMs: Date.now(),
      lastPlayedMs: prev?.lastPlayedMs ?? 0,
      files: prev?.files,
    };
  }

  async #collectNspHandles(
    dir: BrowserDirectoryHandle,
    out: MountedFileSource[],
    depth: number,
  ): Promise<void> {
    if (depth > MAX_DIRECTORY_WALK_DEPTH) {
      return;
    }
    for await (const entry of dir.values()) {
      if (entry.kind === 'file') {
        if (isGamePackageFileName(entry.name)) {
          out.push({ kind: 'handle', handle: entry, name: entry.name });
        }
      } else if (entry.kind === 'directory' && !entry.name.startsWith('.')) {
        await this.#collectNspHandles(entry, out, depth + 1);
      }
    }
  }

  async #resolveSourceFile(source: MountedFileSource): Promise<File> {
    if (source.kind === 'file') {
      return source.file;
    }
    return source.handle.getFile();
  }

  #countByStatus(status: VgcStatus): number {
    let count = 0;
    for (const rec of this.#records.values()) {
      if (rec.status === status) count += 1;
    }
    return count;
  }

  async #ensureInit(): Promise<void> {
    if (!this.#initPromise) {
      this.#initPromise = (async () => {
        await this.#initStorage();
        if (!this.#hydrated) {
          this.#hydrated = true;
          const storedTitles = await this.#readAllStoredTitles();
          for (const rec of storedTitles) {
            if (!this.#records.has(rec.titleId)) {
              // Until a folder is mounted/verified in this session, cached titles start as ejected.
              this.#records.set(rec.titleId, { ...rec, status: 'ejected' });
            }
          }
        }
      })();
    }
    await this.#initPromise;
  }

  async #initStorage(): Promise<void> {
    if (typeof indexedDB === 'undefined') {
      this.#db = null;
      return;
    }
    try {
      this.#db = await new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open(TITLE_LIBRARY_IDB_NAME, TITLE_LIBRARY_IDB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_TITLES)) {
            db.createObjectStore(STORE_TITLES, { keyPath: 'titleId' });
          }
          if (!db.objectStoreNames.contains(STORE_HANDLES)) {
            db.createObjectStore(STORE_HANDLES, { keyPath: 'key' });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('Failed to open title library store'));
      });
    } catch {
      this.#db = null;
    }
  }

  async #readAllStoredTitles(): Promise<VgcTitleRecord[]> {
    if (this.#db) {
      return new Promise((resolve, reject) => {
        const tx = this.#db!.transaction(STORE_TITLES, 'readonly');
        const req = tx.objectStore(STORE_TITLES).getAll();
        req.onsuccess = () => resolve((req.result as VgcTitleRecord[] | undefined) ?? []);
        req.onerror = () => reject(req.error);
      });
    }
    return Array.from(this.#memTitles.values()).map((r) => ({ ...r }));
  }

  async #putTitle(record: VgcTitleRecord): Promise<void> {
    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(STORE_TITLES, 'readwrite');
        tx.objectStore(STORE_TITLES).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }
    this.#memTitles.set(record.titleId, { ...record });
  }

  async #readSavedFolderHandle(): Promise<StoredFolderHandleRecord | null> {
    if (this.#db) {
      return new Promise((resolve, reject) => {
        const tx = this.#db!.transaction(STORE_HANDLES, 'readonly');
        const req = tx.objectStore(STORE_HANDLES).get(SAVED_FOLDER_KEY);
        req.onsuccess = () => resolve((req.result as StoredFolderHandleRecord | undefined) ?? null);
        req.onerror = () => reject(req.error);
      });
    }
    return this.#memHandles.get(SAVED_FOLDER_KEY) ?? null;
  }

  async #saveFolderHandle(handle: BrowserDirectoryHandle): Promise<void> {
    const record: StoredFolderHandleRecord = {
      key: SAVED_FOLDER_KEY,
      name: handle.name,
      handle,
      savedAtMs: Date.now(),
    };
    this.#savedDirHandle = handle;
    this.#savedFolderName = handle.name;
    if (this.#db) {
      await new Promise<void>((resolve, reject) => {
        const tx = this.#db!.transaction(STORE_HANDLES, 'readwrite');
        tx.objectStore(STORE_HANDLES).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      return;
    }
    this.#memHandles.set(SAVED_FOLDER_KEY, record);
  }
}
