import assert from 'node:assert/strict';
import { test } from 'node:test';

globalThis.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, QUERY_RESOLVE: 512 };
globalThis.GPUMapMode ??= { READ: 1 };

const { TargetReader } = await import('../src/gpu/target_reader.ts');

/** Each copy fills its buffer with the number the source texture stands for. */
function setup({ mapDelays = [] } = {}) {
  const created = [];
  const delivered = [];
  const device = {
    createBuffer: ({ size }) => {
      const delay = mapDelays[created.length] ?? 0;
      const buffer = {
        size,
        bytes: new Uint8Array(size),
        destroyed: false,
        mapAsync: () =>
          delay < 0 ? Promise.reject(new Error('lost')) : new Promise((done) => setTimeout(done, delay)),
        getMappedRange: () => buffer.bytes.buffer,
        unmap() {},
        destroy() {
          buffer.destroyed = true;
        },
      };
      created.push(buffer);
      return buffer;
    },
  };
  const encoder = {
    copyTextureToBuffer: ({ texture }, { buffer, bytesPerRow }, [, height]) => {
      for (let row = 0; row < height; row += 1) buffer.bytes.fill(texture + row, row * bytesPerRow, (row + 1) * bytesPerRow);
    },
  };
  const reader = new TargetReader(device, ({ seq, pixels }) => delivered.push([seq, pixels && [...pixels]]));
  const read = (texture, seq, width = 2, height = 2) =>
    reader.read(encoder, { texture, width, height, bytesPerPixel: 1 }, seq);
  return { reader, read, created, delivered };
}

test('hands over the rows without padding', async () => {
  const { reader, read, delivered } = setup();
  read(5, 1);
  reader.submitted();
  await reader.settled();
  assert.deepEqual(delivered, [[1, [5, 5, 6, 6]]]);
});

test('keeps the order when a later copy is ready first', async () => {
  const { reader, read, delivered } = setup({ mapDelays: [15, 0] });
  read(1, 1, 1, 1);
  reader.submitted();
  read(2, 2, 1, 1);
  reader.submitted();
  reader.skip(3);
  await reader.settled();
  assert.deepEqual(delivered, [
    [1, [1]],
    [2, [2]],
    [3, null],
  ]);
});

test('answers a read whose buffer could not be mapped', async () => {
  const { reader, read, created, delivered } = setup({ mapDelays: [-1] });
  read(1, 1);
  reader.submitted();
  await reader.settled();
  assert.deepEqual(delivered, [[1, null]]);
  assert.equal(created[0].destroyed, true);
});

test('answers reads whose commands were never submitted', async () => {
  const { reader, read, created, delivered } = setup();
  read(1, 1);
  reader.dropped();
  reader.submitted();
  await reader.settled();
  assert.deepEqual(delivered, [[1, null]]);
  assert.equal(created[0].destroyed, true);
});

test('reuses buffers, and stays silent once destroyed', async () => {
  const { reader, read, created, delivered } = setup();
  for (let seq = 1; seq <= 3; seq += 1) {
    read(seq, seq);
    reader.submitted();
    await reader.settled();
  }
  assert.equal(created.length, 1);
  read(4, 4);
  reader.submitted();
  reader.destroy();
  await reader.settled();
  assert.equal(delivered.length, 3);
  assert.equal(created[0].destroyed, true);
});
