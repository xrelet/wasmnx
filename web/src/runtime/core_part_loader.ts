// Runs inside each CPU core's worker. Loads translated code from storage the first time it is called.

import {
  buildLoaderModule,
  buildPartModule,
  functionBody,
  partRange,
  type CodeLayout,
  type TableSlots,
} from './code_parts.ts';

export interface CoreCodeModule {
  file: File;
  layout: CodeLayout;
  addresses: BigUint64Array;
  used: Uint8Array;
  /** The functions that the first main module contains. */
  inMain: Uint8Array;
  slots: TableSlots;
  tailCall: boolean;
}

export interface CoreCode {
  loaderUrl: string;
  modules: CoreCodeModule[];
  /** Counts first calls, so the page knows when `used` has changed. */
  useCount: Int32Array;
}

interface PartLoaderOptions {
  code: CoreCode;
  table: WebAssembly.Table;
  env: WebAssembly.ModuleImports;
  /** Hands a compiled part to the other cores. */
  share: (moduleIndex: number, part: number, module: WebAssembly.Module, byteLength: number) => void;
}

interface PartLoader {
  /** Takes a part that another core has compiled. */
  addShared(moduleIndex: number, part: number, module: WebAssembly.Module): void;
  /** Lets go of the parts that a new main module replaces. */
  dropParts(moduleIndex: number): void;
}

const READ_AHEAD_BYTES = 256 * 1024;

class ModuleParts {
  #code: CoreCodeModule;
  #reader = new FileReaderSync();
  #window: Uint8Array = new Uint8Array(0);
  #windowStart = 0;
  #helpers = new Map<number, Uint8Array>();
  // Both by the first function of the part
  #compiled = new Map<number, WebAssembly.Module>();
  #exports = new Map<number, WebAssembly.Exports>();

  constructor(code: CoreCodeModule) {
    this.#code = code;
  }

  get code(): CoreCodeModule {
    return this.#code;
  }

  indexOf(address: bigint): number {
    const { addresses } = this.#code;
    let low = 0;
    let high = addresses.length - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const found = addresses[middle]!;
      if (found === address) return middle;
      if (found < address) low = middle + 1;
      else high = middle - 1;
    }
    return -1;
  }

  addShared(part: number, module: WebAssembly.Module): void {
    if (!this.#compiled.has(part)) this.#compiled.set(part, module);
  }

  drop(): void {
    this.#compiled.clear();
    this.#exports.clear();
    this.#window = new Uint8Array(0);
  }

  #read(index: number): Uint8Array {
    const { layout, file } = this.#code;
    const start = layout.offsets[index]!;
    const end = layout.offsets[index + 1]!;
    if (start < this.#windowStart || end > this.#windowStart + this.#window.length) {
      const until = Math.min(file.size, Math.max(end, start + READ_AHEAD_BYTES));
      this.#window = new Uint8Array(this.#reader.readAsArrayBuffer(file.slice(start, until)));
      this.#windowStart = start;
    }
    return functionBody(this.#window, this.#windowStart, layout, index);
  }

  #readFunction(index: number): Uint8Array {
    if (index < this.#code.layout.guestCount) return this.#read(index);
    let body = this.#helpers.get(index);
    if (!body) {
      body = this.#read(index).slice();
      this.#helpers.set(index, body);
    }
    return body;
  }

  /** The code of guest function `index`. */
  load(
    index: number,
    env: WebAssembly.ModuleImports,
    share: (part: number, module: WebAssembly.Module, byteLength: number) => void,
  ): WebAssembly.ExportValue {
    const { layout, inMain, slots, tailCall } = this.#code;
    const [first, end] = partRange(layout, index);
    const members: number[] = [];
    for (let i = first; i < end; i += 1) {
      if (inMain[i] === 0) members.push(i);
    }
    let exports = this.#exports.get(first);
    if (!exports) {
      let module = this.#compiled.get(first);
      if (!module) {
        const bytes = buildPartModule(layout, members, (i) => this.#readFunction(i), slots, tailCall);
        module = new WebAssembly.Module(bytes);
        this.#compiled.set(first, module);
        share(first, module, bytes.length);
      }
      exports = new WebAssembly.Instance(module, { env }).exports;
      this.#exports.set(first, exports);
    }
    return exports[String(members.indexOf(index))]!;
  }
}

function createPartLoader({ code, table, env, share }: PartLoaderOptions): PartLoader {
  const modules = code.modules.map((module) => new ModuleParts(module));

  const load = (address: bigint): number => {
    for (let m = 0; m < modules.length; m += 1) {
      const parts = modules[m]!;
      const index = parts.indexOf(address);
      if (index < 0) continue;
      const { slots, used } = parts.code;
      const fn = parts.load(index, env, (part, module, byteLength) => share(m, part, module, byteLength));
      const slot = slots.firstLoader + index;
      table.set(slot, fn);
      table.set(slots.first + index, fn);
      if (used[index] === 0) {
        used[index] = 1;
        Atomics.add(code.useCount, 0, 1);
      }
      return slot;
    }
    throw new Error(`No code for guest address 0x${address.toString(16)}.`);
  };

  const loaderEnv = { ...env, resolve_pc: load };
  for (const { layout, slots, tailCall } of code.modules) {
    const module = new WebAssembly.Module(buildLoaderModule(layout, tailCall));
    const loader = new WebAssembly.Instance(module, { env: loaderEnv }).exports.load;
    for (let i = 0; i < layout.guestCount; i += 1) table.set(slots.firstLoader + i, loader);
  }

  return {
    addShared: (moduleIndex, part, module) => modules[moduleIndex]?.addShared(part, module),
    dropParts: (moduleIndex) => modules[moduleIndex]?.drop(),
  };
}

(globalThis as { __wasmnxCreatePartLoader?: typeof createPartLoader }).__wasmnxCreatePartLoader = createPartLoader;
