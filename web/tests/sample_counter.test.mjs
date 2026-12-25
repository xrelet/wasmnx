import assert from 'node:assert/strict';
import { test } from 'node:test';

globalThis.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, QUERY_RESOLVE: 512 };
globalThis.GPUMapMode ??= { READ: 1 };

const { SampleCounter } = await import('../src/gpu/sample_counter.ts');

/** A device whose queries return the numbers in `counts`, by index. */
function fakeDevice(counts) {
  return {
    createQuerySet: () => ({ destroy() {} }),
    createBuffer: () => ({
      mapAsync: async () => {},
      getMappedRange: (offset, size) => BigUint64Array.from(counts.slice(0, size / 8), BigInt).buffer,
      unmap() {},
      destroy() {},
    }),
  };
}

const encoder = { resolveQuerySet() {}, copyBufferToBuffer() {} };

function setup(counts, exact = true) {
  const delivered = [];
  const queries = [];
  const pass = {
    beginOcclusionQuery: (index) => queries.push(`begin ${index}`),
    endOcclusionQuery: () => queries.push('end'),
  };
  const counter = new SampleCounter(fakeDevice(counts), Promise.resolve(exact), (reports) =>
    delivered.push(...reports.map((r) => [Number(r.address), Number(r.samples), r.seq])),
  );
  const submit = async () => {
    counter.resolve(encoder);
    counter.submitted();
    await counter.settled();
  };
  return { counter, pass, queries, delivered, submit };
}

test('reports the samples drawn since the last reset', async () => {
  const { counter, pass, queries, delivered, submit } = setup([48, 7]);
  counter.countDraw(pass);
  counter.reset(pass);
  counter.countDraw(pass);
  counter.countDraw(pass);
  counter.report(pass, 0x100n, 999n, 1);
  counter.reset(pass);
  counter.countDraw(pass);
  counter.report(pass, 0x110n, 999n, 2);
  counter.reset(pass);
  counter.report(pass, 0x120n, 999n, 3);
  await submit();
  assert.deepEqual(queries, ['begin 0', 'end', 'begin 1', 'end']);
  assert.deepEqual(delivered, [
    [0x100, 48, 1],
    [0x110, 7, 2],
    [0x120, 0, 3],
  ]);
});

test('adds up a count that spans passes and submits', async () => {
  const { counter, pass, delivered, submit } = setup([10, 5]);
  counter.reset(null);
  counter.countDraw(pass);
  counter.pause(pass);
  counter.countDraw(pass);
  counter.pause(pass);
  await submit();
  assert.deepEqual(delivered, []);
  counter.countDraw(pass);
  counter.report(pass, 1n, 999n, 1);
  await submit();
  assert.deepEqual(delivered, [[1, 25, 1]]);
});

test('uses the estimate where the real count is unknown', async () => {
  const rough = setup([1, 0], false);
  for (const seq of [1, 2]) {
    rough.counter.reset(rough.pass);
    rough.counter.countDraw(rough.pass);
    rough.counter.report(rough.pass, 1n, 999n, seq);
  }
  await rough.submit();
  assert.deepEqual(rough.delivered, [
    [1, 999, 1],
    [1, 0, 2],
  ]);

  const skipped = setup([3]);
  skipped.counter.reset(skipped.pass);
  skipped.counter.countDraw(skipped.pass);
  skipped.counter.skipDraw();
  skipped.counter.report(skipped.pass, 1n, 999n, 1);
  await skipped.submit();
  assert.deepEqual(skipped.delivered, [[1, 999, 1]]);
});

test('keeps counting for games that never reset', async () => {
  const { counter, pass, delivered, submit } = setup([4, 6]);
  counter.reset(pass);
  counter.countDraw(pass);
  counter.report(pass, 1n, 999n, 1);
  counter.report(pass, 2n, 999n, 2);
  counter.countDraw(pass);
  counter.report(pass, 3n, 999n, 3);
  await submit();
  assert.deepEqual(delivered, [
    [1, 4, 1],
    [2, 4, 2],
    [3, 10, 3],
  ]);
});
