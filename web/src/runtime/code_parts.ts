// Splits translated code by use. The main module keeps the index of every function, but only the bodies
// of functions that earlier runs called. Everything else is a short placeholder that calls through the
// dispatch table, where a loader sits until the first call brings the code in from storage.

const SECTION_TYPE = 1;
const SECTION_IMPORT = 2;
const SECTION_FUNCTION = 3;
const SECTION_EXPORT = 7;
const SECTION_ELEMENT = 9;
const SECTION_CODE = 10;

const OP_END = 0x0b;
const OP_CALL = 0x10;
const OP_CALL_INDIRECT = 0x11;
const OP_RETURN_CALL = 0x12;
const OP_RETURN_CALL_INDIRECT = 0x13;
const OP_LOCAL_GET = 0x20;
const OP_I64_LOAD = 0x29;
const OP_I64_STORE = 0x37;
const OP_I32_CONST = 0x41;
const OP_I64_CONST = 0x42;

/** Index of the import that turns a guest address into a table slot. */
const RESOLVE_PC_IMPORT = 1;

/** Offset of the program counter in a guest thread's context. */
const CTX_PC_OFFSET = 0x100;

const WASM_HEADER = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

/** Where everything sits in a translated module. Shared between the CPU cores. */
export interface CodeLayout {
  /** The type and import sections, as they are in the file. */
  prefix: Uint8Array;
  importCount: number;
  /** Functions that programs can call by address. They come first and have consecutive table slots. */
  guestCount: number;
  /** Type and code position of every function in the module, helpers included. */
  types: Uint32Array;
  offsets: Uint32Array;
  /** Index of the guest function type. */
  guestType: number;
  guestParams: number;
  /** The functions that start guest code. */
  runFunction: number;
  callFunction: number;
}

/** Reads part of a translated module's file. */
export type ReadRange = (start: number, end: number) => Uint8Array;

export interface TableSlots {
  /** Slot of the first guest function. */
  first: number;
  /** Slot of the first loader entry, with one entry per guest function. */
  firstLoader: number;
}

class Reader {
  pos: number;
  readonly bytes: Uint8Array;

  constructor(bytes: Uint8Array, pos = 0) {
    this.bytes = bytes;
    this.pos = pos;
  }

  u32(): number {
    let result = 0;
    let shift = 0;
    for (;;) {
      const byte = this.bytes[this.pos]!;
      this.pos += 1;
      result |= (byte & 0x7f) << shift;
      if (byte < 0x80) return result >>> 0;
      shift += 7;
    }
  }

  skipLeb(): void {
    while (this.bytes[this.pos]! >= 0x80) this.pos += 1;
    this.pos += 1;
  }

  skipName(): void {
    const length = this.u32();
    this.pos += length;
  }
}

class Writer {
  #bytes: Uint8Array;
  #length = 0;

  constructor(capacity = 4096) {
    this.#bytes = new Uint8Array(capacity);
  }

  get length(): number {
    return this.#length;
  }

  #reserve(extra: number): void {
    const needed = this.#length + extra;
    if (needed <= this.#bytes.length) return;
    const grown = new Uint8Array(Math.max(needed, this.#bytes.length * 2));
    grown.set(this.#bytes.subarray(0, this.#length));
    this.#bytes = grown;
  }

  byte(value: number): void {
    this.#reserve(1);
    this.#bytes[this.#length] = value;
    this.#length += 1;
  }

  raw(bytes: ArrayLike<number>): void {
    this.#reserve(bytes.length);
    this.#bytes.set(bytes, this.#length);
    this.#length += bytes.length;
  }

  u32(value: number): void {
    let rest = value >>> 0;
    while (rest >= 0x80) {
      this.byte((rest & 0x7f) | 0x80);
      rest >>>= 7;
    }
    this.byte(rest);
  }

  s64(value: bigint): void {
    let rest = value;
    for (;;) {
      const low = Number(rest & 0x7fn);
      rest >>= 7n;
      const done = (rest === 0n && low < 0x40) || (rest === -1n && low >= 0x40);
      this.byte(done ? low : low | 0x80);
      if (done) return;
    }
  }

  i32Const(value: number): void {
    this.byte(OP_I32_CONST);
    this.s64(BigInt(value));
  }

  section(id: number, content: Writer): void {
    this.byte(id);
    this.u32(content.length);
    this.raw(content.view());
  }

  /** Leaves room for a size that is only known later. */
  reserveSize(): number {
    const at = this.#length;
    this.raw([0x80, 0x80, 0x80, 0x80, 0x00]);
    return at;
  }

  /** Fills in the number of bytes written since `reserveSize`. */
  patchSize(at: number): void {
    const size = this.#length - at - 5;
    for (let i = 0; i < 4; i += 1) this.#bytes[at + i] = ((size >>> (7 * i)) & 0x7f) | 0x80;
    this.#bytes[at + 4] = size >>> 28;
  }

  view(): Uint8Array<ArrayBuffer> {
    return this.#bytes.subarray(0, this.#length) as Uint8Array<ArrayBuffer>;
  }
}

function skipLimits(r: Reader): void {
  const flags = r.u32();
  r.skipLeb();
  if ((flags & 1) !== 0) r.skipLeb();
}

function countFunctionImports(r: Reader): number {
  let functions = 0;
  for (let left = r.u32(); left > 0; left -= 1) {
    r.skipName();
    r.skipName();
    const kind = r.bytes[r.pos]!;
    r.pos += 1;
    switch (kind) {
      case 0:
        functions += 1;
        r.skipLeb();
        break;
      case 1:
        r.pos += 1;
        skipLimits(r);
        break;
      case 2:
        skipLimits(r);
        break;
      default:
        throw new Error(`Unexpected import kind ${kind} in translated code.`);
    }
  }
  return functions;
}

function countParams(r: Reader, typeIndex: number): number {
  const count = r.u32();
  for (let i = 0; i < count; i += 1) {
    r.pos += 1;
    const params = r.u32();
    r.pos += params;
    const results = r.u32();
    r.pos += results;
    if (i === typeIndex) return params;
  }
  throw new Error('Translated code has no guest function type.');
}

/** Finds `run` and `call_fn` among the exports, which otherwise name one guest function each. */
function readEntryExports(r: Reader, entries: Map<string, number>): void {
  for (let left = r.u32(); left > 0; left -= 1) {
    const length = r.u32();
    const name = length <= 7 ? String.fromCharCode(...r.bytes.subarray(r.pos, r.pos + length)) : '';
    r.pos += length + 1;
    const index = r.u32();
    if (name === 'run' || name === 'call_fn') entries.set(name, index);
  }
}

/** Typed arrays that all CPU cores can read without a copy each. */
function sharedU32(length: number): Uint32Array {
  return new Uint32Array(new SharedArrayBuffer(length * 4));
}

export function readCodeLayout(bytes: Uint8Array, guestCount: number): CodeLayout {
  const r = new Reader(bytes, WASM_HEADER.length);
  let typeSection = 0;
  let prefixEnd = 0;
  let importCount = 0;
  let types: Uint32Array = new Uint32Array(0);
  let offsets: Uint32Array = new Uint32Array(0);
  const entries = new Map<string, number>();

  while (r.pos < bytes.length) {
    const id = bytes[r.pos]!;
    r.pos += 1;
    const size = r.u32();
    const end = r.pos + size;
    if (id === SECTION_TYPE) typeSection = r.pos;
    if (id === SECTION_IMPORT) {
      importCount = countFunctionImports(r);
      prefixEnd = end;
    }
    if (id === SECTION_FUNCTION) {
      types = sharedU32(r.u32());
      for (let i = 0; i < types.length; i += 1) types[i] = r.u32();
    }
    if (id === SECTION_EXPORT) readEntryExports(r, entries);
    if (id === SECTION_CODE) {
      const count = r.u32();
      offsets = sharedU32(count + 1);
      for (let i = 0; i < count; i += 1) {
        offsets[i] = r.pos;
        const length = r.u32();
        r.pos += length;
      }
      offsets[count] = r.pos;
    }
    r.pos = end;
  }

  if (types.length < guestCount || offsets.length !== types.length + 1 || guestCount === 0) {
    throw new Error('Translated code does not match its function list.');
  }
  const runFunction = entries.get('run');
  const callFunction = entries.get('call_fn');
  if (runFunction === undefined || callFunction === undefined) {
    throw new Error('Translated code has no entry functions.');
  }
  const guestType = types[0]!;
  return {
    prefix: bytes.slice(WASM_HEADER.length, prefixEnd),
    importCount,
    guestCount,
    types,
    offsets,
    guestType,
    guestParams: countParams(new Reader(bytes, typeSection), guestType),
    runFunction,
    callFunction,
  };
}

const LAYOUT_FORMAT = 1;
const LAYOUT_HEADER_WORDS = 9;

export function packCodeLayout(layout: CodeLayout): Uint8Array<ArrayBuffer> {
  const { types, offsets, prefix } = layout;
  const words = LAYOUT_HEADER_WORDS + types.length + offsets.length;
  const out = new Uint8Array(words * 4 + prefix.length);
  const u32 = new Uint32Array(out.buffer, 0, words);
  u32.set([
    LAYOUT_FORMAT,
    types.length,
    prefix.length,
    layout.importCount,
    layout.guestCount,
    layout.guestType,
    layout.guestParams,
    layout.runFunction,
    layout.callFunction,
  ]);
  u32.set(types, LAYOUT_HEADER_WORDS);
  u32.set(offsets, LAYOUT_HEADER_WORDS + types.length);
  out.set(prefix, words * 4);
  return out;
}

export function unpackCodeLayout(packed: ArrayBuffer): CodeLayout | null {
  if (packed.byteLength < LAYOUT_HEADER_WORDS * 4) return null;
  const header = new Uint32Array(packed, 0, LAYOUT_HEADER_WORDS);
  const count = header[1]!;
  const words = LAYOUT_HEADER_WORDS + count * 2 + 1;
  if (header[0] !== LAYOUT_FORMAT || packed.byteLength !== words * 4 + header[2]!) return null;
  const types = sharedU32(count);
  types.set(new Uint32Array(packed, LAYOUT_HEADER_WORDS * 4, count));
  const offsets = sharedU32(count + 1);
  offsets.set(new Uint32Array(packed, (LAYOUT_HEADER_WORDS + count) * 4, count + 1));
  return {
    prefix: new Uint8Array(packed.slice(words * 4)),
    types,
    offsets,
    importCount: header[3]!,
    guestCount: header[4]!,
    guestType: header[5]!,
    guestParams: header[6]!,
    runFunction: header[7]!,
    callFunction: header[8]!,
  };
}

function skipMemoryAccess(r: Reader): void {
  const align = r.u32();
  // Bit 6 says that a memory index follows
  if ((align & 0x40) !== 0) r.skipLeb();
  r.skipLeb();
}

function skipSimd(r: Reader): void {
  const op = r.u32();
  if (op <= 11 || op === 92 || op === 93) {
    skipMemoryAccess(r);
  } else if (op === 12 || op === 13) {
    r.pos += 16;
  } else if (op >= 21 && op <= 34) {
    r.pos += 1;
  } else if (op >= 84 && op <= 91) {
    skipMemoryAccess(r);
    r.pos += 1;
  }
}

function skipMisc(r: Reader): void {
  const op = r.u32();
  if (op <= 7) return;
  r.skipLeb();
  // Everything but data.drop, memory.fill, elem.drop and the table.grow group has two operands
  if (op === 8 || op === 10 || op === 12 || op === 14) r.skipLeb();
}

function skipOperands(r: Reader, op: number): void {
  if (op >= 0x28 && op <= 0x3e) {
    skipMemoryAccess(r);
    return;
  }
  switch (op) {
    case 0x02: // block
    case 0x03: // loop
    case 0x04: // if
    case 0x0c: // br
    case 0x0d: // br_if
    case 0x20: // local.get
    case 0x21: // local.set
    case 0x22: // local.tee
    case 0x23: // global.get
    case 0x24: // global.set
    case 0x25: // table.get
    case 0x26: // table.set
    case 0x3f: // memory.size
    case 0x40: // memory.grow
    case 0x41: // i32.const
    case 0x42: // i64.const
      r.skipLeb();
      return;
    case 0x0e: // br_table
      for (let left = r.u32() + 1; left > 0; left -= 1) r.skipLeb();
      return;
    case OP_CALL_INDIRECT:
    case OP_RETURN_CALL_INDIRECT:
      r.skipLeb();
      r.skipLeb();
      return;
    case 0x1c: { // select with types
      const count = r.u32();
      r.pos += count;
      return;
    }
    case 0x43: // f32.const
      r.pos += 4;
      return;
    case 0x44: // f64.const
      r.pos += 8;
      return;
    case 0xfc:
      skipMisc(r);
      return;
    case 0xfd:
      skipSimd(r);
      return;
    case 0xfe: {
      const atomic = r.u32();
      if (atomic === 3) r.pos += 1;
      else skipMemoryAccess(r);
      return;
    }
    default:
  }
}

/** Reports every direct call in a function body: where its operand starts and ends, and the callee. */
function forEachCall(body: Uint8Array, visit: (start: number, end: number, callee: number) => void): void {
  const r = new Reader(body);
  for (let groups = r.u32(); groups > 0; groups -= 1) {
    r.skipLeb();
    r.pos += 1;
  }
  while (r.pos < body.length) {
    const op = body[r.pos]!;
    r.pos += 1;
    if (op === OP_CALL || op === OP_RETURN_CALL) {
      const start = r.pos;
      const callee = r.u32();
      visit(start, r.pos, callee);
    } else {
      skipOperands(r, op);
    }
  }
}

/** A function that only calls the table slot `slot` with its own arguments. */
function writeLinkBody(out: Writer, layout: CodeLayout, slot: number, tailCall: boolean, pc: bigint | null): void {
  const body = new Writer(64);
  body.byte(0);
  if (pc !== null) {
    // The loader finds the function by this address
    body.byte(OP_LOCAL_GET);
    body.byte(0);
    body.byte(OP_I64_CONST);
    body.s64(pc);
    body.byte(OP_I64_STORE);
    body.byte(3);
    body.u32(CTX_PC_OFFSET);
  }
  for (let i = 0; i < layout.guestParams; i += 1) {
    body.byte(OP_LOCAL_GET);
    body.byte(i);
  }
  body.i32Const(slot);
  body.byte(tailCall ? OP_RETURN_CALL_INDIRECT : OP_CALL_INDIRECT);
  body.u32(layout.guestType);
  body.byte(0);
  body.byte(OP_END);
  out.u32(body.length);
  out.raw(body.view());
}

const UNREACHABLE_BODY = [0x03, 0x00, 0x00, OP_END];

/** Reads are joined up to this size, over gaps of unused code up to the second one. */
const READ_WINDOW_BYTES = 1 << 20;
const READ_GAP_BYTES = 4096;

function writeExports(out: Writer, exports: ReadonlyArray<readonly [string, number]>): void {
  const section = new Writer();
  section.u32(exports.length);
  for (const [name, index] of exports) {
    section.u32(name.length);
    for (let i = 0; i < name.length; i += 1) section.byte(name.charCodeAt(i));
    section.byte(0);
    section.u32(index);
  }
  out.section(SECTION_EXPORT, section);
}

function writeActiveElements(out: Writer, slot: number, first: number, count: number): void {
  out.u32(0);
  out.i32Const(slot);
  out.byte(OP_END);
  out.u32(count);
  for (let i = 0; i < count; i += 1) out.u32(first + i);
}

/** Runs of consecutive guest functions that are in use, as [first, end). */
function usedRuns(used: Uint8Array, guestCount: number): Array<[number, number]> {
  const runs: Array<[number, number]> = [];
  let start = -1;
  for (let i = 0; i <= guestCount; i += 1) {
    const isUsed = i < guestCount && used[i] !== 0;
    if (isUsed && start < 0) start = i;
    if (!isUsed && start >= 0) {
      runs.push([start, i]);
      start = -1;
    }
  }
  return runs;
}

/** The body of one function, without its size, out of bytes that start at `base` in the file. */
export function functionBody(bytes: Uint8Array, base: number, layout: CodeLayout, index: number): Uint8Array {
  const r = new Reader(bytes, layout.offsets[index]! - base);
  r.skipLeb();
  return bytes.subarray(r.pos, layout.offsets[index + 1]! - base);
}

/** Calls `visit` for each used guest function in order, with the bytes that hold it. */
function readUsedFunctions(
  layout: CodeLayout,
  used: Uint8Array,
  read: ReadRange,
  visit: (index: number, bytes: Uint8Array, base: number) => void,
): void {
  const { offsets, guestCount } = layout;
  let bytes: Uint8Array = new Uint8Array(0);
  let base = 0;
  for (let i = 0; i < guestCount; i += 1) {
    if (used[i] === 0) continue;
    if (offsets[i + 1]! > base + bytes.length) {
      base = offsets[i]!;
      let end = offsets[i + 1]!;
      for (let next = i + 1; next < guestCount && offsets[next]! - end <= READ_GAP_BYTES; next += 1) {
        if (offsets[next + 1]! - base > READ_WINDOW_BYTES) break;
        if (used[next] !== 0) end = offsets[next + 1]!;
      }
      bytes = read(base, end);
    }
    visit(i, bytes, base);
  }
}

/**
 * The module with the code that is in use. `used` has a non-zero entry for every guest function to
 * include, and `addresses` holds the guest address of each function. The module puts its functions into
 * the table by itself, so one built later replaces an earlier one and the parts loaded since.
 */
export function buildMainModule(
  read: ReadRange,
  layout: CodeLayout,
  used: Uint8Array,
  addresses: ArrayLike<bigint>,
  slots: TableSlots,
  tailCall: boolean,
): Uint8Array<ArrayBuffer> {
  const { importCount, guestCount, types, offsets, runFunction, callFunction } = layout;
  const total = types.length;
  const runs = usedRuns(used, guestCount);

  let usedBytes = 0;
  for (const [first, end] of runs) usedBytes += offsets[end]! - offsets[first]!;
  const helperBytes = offsets[total]! - offsets[guestCount]!;
  const out = new Writer(usedBytes + helperBytes + total * 48 + layout.prefix.length + 1024);
  out.raw(WASM_HEADER);
  out.raw(layout.prefix);

  out.byte(SECTION_FUNCTION);
  const functionSize = out.reserveSize();
  out.u32(total);
  for (let i = 0; i < total; i += 1) out.u32(types[i]!);
  out.patchSize(functionSize);

  writeExports(out, [
    ['run', runFunction],
    ['call_fn', callFunction],
  ]);

  out.byte(SECTION_ELEMENT);
  const elementSize = out.reserveSize();
  out.u32(1 + runs.length);
  writeActiveElements(out, slots.first, importCount, guestCount);
  for (const [first, end] of runs) {
    writeActiveElements(out, slots.firstLoader + first, importCount + first, end - first);
  }
  out.patchSize(elementSize);

  // Helpers are only needed when something that is kept calls them
  const helpers = new Map<number, Uint8Array>();
  const pending = [runFunction, callFunction];
  const addCallees = (body: Uint8Array): void => {
    forEachCall(body, (_start, _end, callee) => {
      if (callee >= importCount + guestCount) pending.push(callee);
    });
  };

  out.byte(SECTION_CODE);
  const codeSize = out.reserveSize();
  out.u32(total);
  let next = 0;
  const writePlaceholders = (end: number): void => {
    for (; next < end; next += 1) {
      writeLinkBody(out, layout, slots.firstLoader + next, tailCall, addresses[next]!);
    }
  };
  readUsedFunctions(layout, used, read, (index, bytes, base) => {
    writePlaceholders(index);
    out.raw(bytes.subarray(offsets[index]! - base, offsets[index + 1]! - base));
    next = index + 1;
    addCallees(functionBody(bytes, base, layout, index));
  });
  writePlaceholders(guestCount);

  while (pending.length > 0) {
    const index = pending.pop()! - importCount;
    if (helpers.has(index)) continue;
    const bytes = read(offsets[index]!, offsets[index + 1]!);
    helpers.set(index, bytes);
    addCallees(functionBody(bytes, offsets[index]!, layout, index));
  }
  for (let i = guestCount; i < total; i += 1) out.raw(helpers.get(i) ?? UNREACHABLE_BODY);
  out.patchSize(codeSize);
  return out.view();
}

/**
 * A module with the code of a few guest functions, exported as "0", "1" and so on. All their calls to
 * other guest functions go through the table, so the loader sees the first call of each.
 */
export function buildPartModule(
  layout: CodeLayout,
  members: readonly number[],
  readFunction: (index: number) => Uint8Array,
  slots: TableSlots,
  tailCall: boolean,
): Uint8Array<ArrayBuffer> {
  const { importCount, guestCount } = layout;
  // Functions of the new module in order: an index in the original one, or a link to a guest function
  const order: Array<{ source: number; isLink: boolean }> = members.map((source) => ({ source, isLink: false }));
  const helperIndex = new Map<number, number>();
  const linkIndex = new Map<number, number>();
  const indexOf = (callee: number): number => {
    if (callee < importCount) return callee;
    const source = callee - importCount;
    const isLink = source < guestCount;
    const known = isLink ? linkIndex : helperIndex;
    let index = known.get(source);
    if (index === undefined) {
      index = importCount + order.length;
      known.set(source, index);
      order.push({ source, isLink });
    }
    return index;
  };

  const code = new Writer(1 << 16);
  // `order` grows while the bodies are copied
  for (let i = 0; i < order.length; i += 1) {
    const { source, isLink } = order[i]!;
    if (isLink) {
      writeLinkBody(code, layout, slots.first + source, tailCall, null);
      continue;
    }
    const original = readFunction(source);
    const body = new Writer(original.length + 64);
    let copied = 0;
    forEachCall(original, (start, end, callee) => {
      body.raw(original.subarray(copied, start));
      body.u32(indexOf(callee));
      copied = end;
    });
    body.raw(original.subarray(copied));
    code.u32(body.length);
    code.raw(body.view());
  }

  const functions = new Writer(order.length * 2 + 8);
  functions.u32(order.length);
  for (const { source, isLink } of order) functions.u32(isLink ? layout.guestType : layout.types[source]!);
  const codeSection = new Writer(code.length + 8);
  codeSection.u32(order.length);
  codeSection.raw(code.view());

  const out = new Writer(code.length + layout.prefix.length + 1024);
  out.raw(WASM_HEADER);
  out.raw(layout.prefix);
  out.section(SECTION_FUNCTION, functions);
  writeExports(out, members.map((_source, i) => [String(i), importCount + i] as const));
  out.section(SECTION_CODE, codeSection);
  return out.view();
}

/**
 * The function that sits in the table for code that isn't loaded yet. It passes the address of the called
 * function to its `resolve_pc` import and calls the table slot it gets back.
 */
export function buildLoaderModule(layout: CodeLayout, tailCall: boolean): Uint8Array<ArrayBuffer> {
  const body = new Writer(64);
  body.byte(0);
  for (let i = 0; i < layout.guestParams; i += 1) {
    body.byte(OP_LOCAL_GET);
    body.byte(i);
  }
  body.byte(OP_LOCAL_GET);
  body.byte(0);
  body.byte(OP_I64_LOAD);
  body.byte(3);
  body.u32(CTX_PC_OFFSET);
  body.byte(OP_CALL);
  body.u32(RESOLVE_PC_IMPORT);
  body.byte(tailCall ? OP_RETURN_CALL_INDIRECT : OP_CALL_INDIRECT);
  body.u32(layout.guestType);
  body.byte(0);
  body.byte(OP_END);

  const functions = new Writer(8);
  functions.u32(1);
  functions.u32(layout.guestType);
  const code = new Writer(64);
  code.u32(1);
  code.u32(body.length);
  code.raw(body.view());

  const out = new Writer(layout.prefix.length + 128);
  out.raw(WASM_HEADER);
  out.raw(layout.prefix);
  out.section(SECTION_FUNCTION, functions);
  writeExports(out, [['load', layout.importCount]]);
  out.section(SECTION_CODE, code);
  return out.view();
}

/** Functions are loaded together with their neighbours, in parts of about this many bytes. */
const PART_BYTES = 8192;

/** The guest functions, as [first, end), that are loaded together with `index`. */
export function partRange(layout: CodeLayout, index: number): [number, number] {
  const { offsets, guestCount } = layout;
  const start = offsets[0]!;
  const partOf = (i: number): number => Math.floor((offsets[i]! - start) / PART_BYTES);
  const part = partOf(index);
  let first = index;
  while (first > 0 && partOf(first - 1) === part) first -= 1;
  let end = index + 1;
  while (end < guestCount && partOf(end) === part) end += 1;
  return [first, end];
}
