import assert from 'node:assert/strict';
import test from 'node:test';

import { buildMainModule, packCodeLayout, readCodeLayout, unpackCodeLayout } from '../src/runtime/code_parts.ts';

const I32 = 0x7f;
const I64 = 0x7e;
const CTX_PC = [0x80, 0x02];

const uleb = (value) => {
  const out = [];
  let rest = value;
  while (rest >= 0x80) {
    out.push((rest & 0x7f) | 0x80);
    rest >>>= 7;
  }
  return [...out, rest];
};
const vec = (items) => [...uleb(items.length), ...items.flat()];
const section = (id, content) => [id, ...uleb(content.length), ...content];
const text = (value) => vec([...value].map((c) => c.charCodeAt(0)));
const body = (...code) => {
  const content = [0, ...code, 0x0b];
  return [...uleb(content.length), ...content];
};

// Guest functions take (ctx, x) and return x. Function 0 returns f1(helper(x)), 1 returns x + 1, 2 tail
// calls 0, and 3 adds a constant that looks like a call instruction.
const IMPORTS = 2;
const GUESTS = 4;
const HELPER = IMPORTS + GUESTS;
const BASE = 0x8000000n;
const ADDRESSES = [0n, 0x40n, 0x80n, 0x100n].map((offset) => BASE + offset);

function sampleModule() {
  const types = [
    [0x60, ...vec([[I64], [I32]]), 0],
    [0x60, ...vec([[I64]]), ...vec([[I32]])],
    [0x60, ...vec([[I64], [I64]]), ...vec([[I64]])],
    [0x60, ...vec([[I64]]), 0],
    [0x60, ...vec([[I64]]), ...vec([[I64]])],
  ];
  const imports = [
    [...text('env'), ...text('svc'), 0, 0],
    [...text('env'), ...text('resolve_pc'), 0, 1],
    [...text('env'), ...text('ram'), 2, 0x07, 1, 1],
    [...text('env'), ...text('dispatch'), 1, 0x70, 0, 0],
  ];
  const exports = [
    ...ADDRESSES.map((_address, i) => [...text(`mv_${i}`), 0, IMPORTS + i]),
    [...text('run'), 0, HELPER + 1],
    [...text('call_fn'), 0, HELPER + 1],
  ];
  const code = [
    body(0x20, 0, 0x20, 1, 0x10, HELPER, 0x10, IMPORTS + 1),
    body(0x20, 1, 0x42, 1, 0x7c),
    body(0x20, 0, 0x20, 1, 0x12, IMPORTS),
    body(0x20, 1, 0x42, 0x90, 0x12, 0x7c),
    body(0x20, 0, 0x42, 2, 0x7e),
    body(),
  ];
  return new Uint8Array([
    ...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
    ...section(1, vec(types)),
    ...section(2, vec(imports)),
    ...section(3, vec([[2], [2], [2], [2], [4], [3]])),
    ...section(7, vec(exports)),
    ...section(10, vec(code)),
  ]);
}

const bytes = sampleModule();
const read = (start, end) => bytes.subarray(start, end);
const slots = { first: 3, firstLoader: 3 + GUESTS };

// Node has no FileReaderSync. The loader only reads slices of its file.
globalThis.FileReaderSync = class {
  readAsArrayBuffer({ start, end }) {
    return bytes.slice(start, end).buffer;
  }
};
const slicedFile = { size: bytes.length, slice: (start, end) => ({ start, end }) };
await import('../src/runtime/core_part_loader.ts');

function startCore(used) {
  const layout = readCodeLayout(bytes, GUESTS);
  const ram = new WebAssembly.Memory({ initial: 1n, maximum: 1n, shared: true, address: 'i64' });
  const table = new WebAssembly.Table({ initial: slots.first + GUESTS * 2, element: 'anyfunc' });
  const env = {
    svc: () => {},
    resolve_pc: () => assert.fail('Only the loader looks functions up'),
    ram,
    dispatch: table,
  };
  const shared = [];
  const code = {
    loaderUrl: '',
    useCount: new Int32Array(new SharedArrayBuffer(4)),
    modules: [{ file: slicedFile, layout, addresses: ADDRESSES, used, inMain: used.slice(), slots, tailCall: true }],
  };
  const loader = globalThis.__wasmnxCreatePartLoader({
    code,
    table,
    env,
    share: (moduleIndex, part, module) => shared.push({ moduleIndex, part, module }),
  });
  const install = (functions) => {
    const main = buildMainModule(read, layout, functions, ADDRESSES, slots, true);
    new WebAssembly.Instance(new WebAssembly.Module(main), { env });
    return main;
  };
  install(used);
  return { table, shared, loader, install, useCount: code.useCount, call: (i, x) => table.get(slots.first + i)(0n, x) };
}

test('translated code runs the same whether it is loaded at the start or on the first call', () => {
  for (const start of [[], [0], [1, 3], [0, 1, 2, 3]]) {
    const used = new Uint8Array(GUESTS);
    for (const i of start) used[i] = 1;
    const core = startCore(used);
    for (let round = 0; round < 2; round += 1) {
      assert.equal(core.call(2, 5n), 11n);
      assert.equal(core.call(0, 5n), 11n);
      assert.equal(core.call(1, 5n), 6n);
      assert.equal(core.call(3, 1n), 0x911n);
    }
    assert.deepEqual([...used], [1, 1, 1, 1]);
    assert.equal(core.useCount[0], GUESTS - start.length);
  }
});

test('only called functions are marked as used', () => {
  const used = new Uint8Array(GUESTS);
  const core = startCore(used);
  assert.equal(core.call(0, 1n), 3n);
  assert.deepEqual([...used], [1, 1, 0, 0]);
});

test('a new main module takes over from the parts', () => {
  const used = new Uint8Array(GUESTS);
  const core = startCore(used);
  core.call(0, 1n);
  const part = core.table.get(slots.first);
  core.install(used.slice());
  core.loader.dropParts(0);
  assert.notEqual(core.table.get(slots.first), part);
  assert.equal(core.table.get(slots.firstLoader), core.table.get(slots.first));
  assert.equal(core.call(2, 4n), 9n);
  assert.deepEqual([...used], [1, 1, 1, 0]);
});

test('a part from another core is not compiled again', () => {
  const first = startCore(new Uint8Array(GUESTS));
  first.call(3, 1n);
  assert.equal(first.shared.length, 1);
  const second = startCore(new Uint8Array(GUESTS));
  const { moduleIndex, part, module } = first.shared[0];
  second.loader.addShared(moduleIndex, part, module);
  assert.equal(second.call(0, 1n), 3n);
  assert.equal(second.shared.length, 0);
});

test('the main module only contains the code of used functions', () => {
  const core = startCore(new Uint8Array(GUESTS));
  const constant = '66,144,18,124';
  assert.ok(!core.install(new Uint8Array(GUESTS)).join().includes(constant));
  assert.ok(core.install(new Uint8Array([0, 0, 0, 1])).join().includes(constant));
});

test('the layout survives storage', () => {
  const layout = readCodeLayout(bytes, GUESTS);
  assert.deepEqual(unpackCodeLayout(packCodeLayout(layout).buffer), layout);
  assert.equal(unpackCodeLayout(new ArrayBuffer(8)), null);
});
