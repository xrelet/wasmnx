import assert from 'node:assert/strict';
import test from 'node:test';
import {
  SaveDataStore,
  inspectSaveArchive,
  makeSaveStorageKey,
  parseSaveStorageKey,
} from '../src/runtime/save_store.ts';

function buildWxSaveArchive(dirs, files) {
  const enc = new TextEncoder();
  const dirBytes = dirs.map((d) => enc.encode(d));
  const fileEntries = files.map(([path, payload]) => [enc.encode(path), payload]);

  let total = 8 + 4 + 4;
  for (const d of dirBytes) total += 4 + d.byteLength;
  for (const [p, data] of fileEntries) total += 4 + p.byteLength + 4 + data.byteLength;

  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out.set(enc.encode('WXSAVE01'), 0);
  let off = 8;
  dv.setUint32(off, dirBytes.length, true);
  off += 4;
  for (const d of dirBytes) {
    dv.setUint32(off, d.byteLength, true);
    off += 4;
    out.set(d, off);
    off += d.byteLength;
  }
  dv.setUint32(off, fileEntries.length, true);
  off += 4;
  for (const [p, data] of fileEntries) {
    dv.setUint32(off, p.byteLength, true);
    off += 4;
    out.set(p, off);
    off += p.byteLength;
    dv.setUint32(off, data.byteLength, true);
    off += 4;
    out.set(data, off);
    off += data.byteLength;
  }
  return out;
}

test('SaveDataStore inspects, persists, lists, and deletes WXSAVE01 archives', async () => {
  const archive = buildWxSaveArchive(
    ['/', '/slot0'],
    [
      ['/slot0/Profile.dat', new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])],
      ['/Settings.bin', new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd])],
    ],
  );

  const info = inspectSaveArchive(archive);
  assert.equal(info.fileCount, 2);
  assert.equal(info.totalBytes, 12);

  const store = new SaveDataStore();
  await store.init();
  assert.equal(await store.load('0100a55003b5c000'), null);

  const summary = await store.save(0x0100a55003b5c000n, archive);
  assert.equal(summary.titleId, '0100A55003B5C000');
  assert.equal(summary.fileCount, 2);
  assert.equal(summary.totalBytes, 12);

  const restored = await store.load('0x0100a55003b5c000');
  assert.ok(restored);
  assert.deepEqual(Array.from(restored), Array.from(archive));

  const list = await store.listSummaries();
  assert.equal(list.length, 1);
  assert.equal(list[0].titleId, '0100A55003B5C000');

  await store.remove('0100A55003B5C000');
  assert.equal(await store.load('0100A55003B5C000'), null);
  assert.equal((await store.listSummaries()).length, 0);
});

test('SaveDataStore scopes game saves per user UID and keeps system saves unscoped', async () => {
  const uidA = '01000000000000005741534D4E580001';
  const uidB = '02000000000000005741534D4E580002';
  const saveA = buildWxSaveArchive(['/'], [['/slot.dat', new Uint8Array([1, 1, 1])]]);
  const saveB = buildWxSaveArchive(['/'], [['/slot.dat', new Uint8Array([2, 2, 2, 2])]]);
  const sysSave = buildWxSaveArchive(['/'], [['/home.bin', new Uint8Array([9, 9])]]);

  assert.equal(makeSaveStorageKey('0100A55003B5C000', uidA), `0100A55003B5C000:${uidA}`);
  assert.equal(makeSaveStorageKey('0100000000001000', uidA), '0100000000001000');
  assert.deepEqual(parseSaveStorageKey(`0100A55003B5C000:${uidB}`), {
    storageKey: `0100A55003B5C000:${uidB}`,
    titleId: '0100A55003B5C000',
    accountUid: uidB,
  });

  const store = new SaveDataStore();
  await store.save('0100A55003B5C000', saveA, uidA);
  await store.save('0100A55003B5C000', saveB, uidB);
  await store.save('0100000000001000', sysSave, uidA);

  assert.deepEqual(Array.from(await store.load('0100A55003B5C000', uidA)), Array.from(saveA));
  assert.deepEqual(Array.from(await store.load('0100A55003B5C000', uidB)), Array.from(saveB));
  assert.equal(await store.load('0100A55003B5C000', '03000000000000005741534D4E580003'), null);
  assert.deepEqual(Array.from(await store.load('0100000000001000')), Array.from(sysSave));

  const summaries = await store.listSummaries();
  assert.equal(summaries.length, 3);
  assert.ok(summaries.some((s) => s.storageKey === `0100A55003B5C000:${uidA}` && s.accountUid === uidA));
  assert.ok(summaries.some((s) => s.storageKey === `0100A55003B5C000:${uidB}` && s.accountUid === uidB));
  assert.ok(summaries.some((s) => s.storageKey === '0100000000001000' && s.accountUid === null));
});
