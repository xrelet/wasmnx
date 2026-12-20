import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeCrc32,
  listZipEntryNames,
  readZipEntries,
  writeZipArchive,
} from '../src/runtime/zip_archive.ts';
import {
  FS_SAVE_TYPE_ACCOUNT,
  FS_SAVE_TYPE_DEVICE,
  FS_SAVE_TYPE_SYSTEM,
  NX_SAVE_META_FILENAME,
  NX_SAVE_META_MAGIC,
  NX_SAVE_META_SIZE,
  SaveImportTargetRequiredError,
  buildNxSaveMeta,
  createEmptySaveTree,
  decodeWxSave,
  encodeWxSave,
  exportAllSavesToJksvZip,
  exportWxSaveToJksvZip,
  importSaveFromEntries,
  importSaveFromZip,
  inspectSaveImportFromEntries,
  inspectSaveImportFromZip,
  parseNxSaveMeta,
  sniffZipKind,
} from '../src/runtime/save_archive.ts';

test('zip_archive round-trips Store + Deflate, empty directories, and UTF-8 entry names', async () => {
  const repeated = new Uint8Array(4096);
  for (let i = 0; i < repeated.byteLength; i += 1) {
    repeated[i] = (i % 7) + 65;
  }
  const tiny = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);

  const zip = await writeZipArchive([
    { name: 'empty_dir/', isDirectory: true },
    { name: 'sub/Pokémon_save.dat', data: repeated },
    { name: 'tiny.bin', data: tiny },
  ]);

  const names = listZipEntryNames(zip);
  assert.deepEqual(names, ['empty_dir/', 'sub/Pokémon_save.dat', 'tiny.bin']);

  const entries = await readZipEntries(zip);
  assert.equal(entries.length, 3);
  assert.equal(entries[0].isDirectory, true);
  assert.equal(entries[0].name, 'empty_dir/');
  assert.equal(entries[1].name, 'sub/Pokémon_save.dat');
  assert.equal(entries[1].method, 8); // compressible payload deflated
  assert.deepEqual(Array.from(entries[1].data), Array.from(repeated));
  assert.equal(entries[1].crc32, computeCrc32(repeated));
  assert.equal(entries[2].name, 'tiny.bin');
  assert.deepEqual(Array.from(entries[2].data), Array.from(tiny));
});

test('zip_archive rejects path traversal entries and bad CRC-32', async () => {
  await assert.rejects(
    () => writeZipArchive([{ name: '../evil.bin', data: new Uint8Array([1, 2, 3]) }]),
    /traversal/i,
  );

  const zip = await writeZipArchive([{ name: 'good.bin', data: new Uint8Array([1, 2, 3, 4]) }]);
  // Corrupt the stored payload byte (just after local header 30 + 8 = 38)
  zip[38] ^= 0xff;
  await assert.rejects(() => readZipEntries(zip), /CRC-32/i);
});

test('buildNxSaveMeta / parseNxSaveMeta match JKSV 86-byte binary layout and NACP fields', () => {
  const nacp = new Uint8Array(0x4000);
  const ndv = new DataView(nacp.buffer);
  ndv.setBigUint64(0x3078, 0x0100a55003b5c000n, true); // ownerID
  ndv.setBigInt64(0x3080, 32n * 1024n * 1024n, true); // account save size 32 MiB
  ndv.setBigInt64(0x3088, 8n * 1024n * 1024n, true); // account journal size 8 MiB
  ndv.setBigInt64(0x3090, 64n * 1024n * 1024n, true); // device save size 64 MiB
  ndv.setBigInt64(0x3098, 16n * 1024n * 1024n, true); // device journal size 16 MiB

  const raw = buildNxSaveMeta({
    titleId: 0x0100a55003b5c800n, // update ID -> normalized to base 0x...000
    saveDataType: FS_SAVE_TYPE_ACCOUNT,
    payloadBytes: 8192,
    nacpBytes: nacp,
    timestampSeconds: 1700000000n,
  });

  assert.equal(raw.byteLength, NX_SAVE_META_SIZE);
  const meta = parseNxSaveMeta(raw);
  assert.ok(meta);
  assert.equal(meta.magic, NX_SAVE_META_MAGIC);
  assert.equal(meta.revision, 1);
  assert.equal(meta.applicationId, 0x0100a55003b5c000n);
  assert.equal(meta.ownerId, 0x0100a55003b5c000n);
  assert.equal(meta.saveDataType, FS_SAVE_TYPE_ACCOUNT);
  assert.equal(meta.saveDataSize, 32n * 1024n * 1024n);
  assert.equal(meta.journalSize, 8n * 1024n * 1024n);
  assert.equal(meta.timestamp, 1700000000n);
  assert.equal(meta.saveDataSpaceId, 1);

  const devRaw = buildNxSaveMeta({
    titleId: 0x01006f8002326000n,
    saveDataType: FS_SAVE_TYPE_DEVICE,
    payloadBytes: 4096,
    nacpBytes: nacp,
  });
  const devMeta = parseNxSaveMeta(devRaw);
  assert.ok(devMeta);
  assert.equal(devMeta.saveDataType, FS_SAVE_TYPE_DEVICE);
  assert.equal(devMeta.saveDataSize, 64n * 1024n * 1024n);
  assert.equal(devMeta.journalSize, 16n * 1024n * 1024n);
  assert.ok(devMeta.accountId.every((b) => b === 0));
});

test('JKSV export and re-import round-trips Account save + preserves Device namespace', async () => {
  const tree = createEmptySaveTree();
  tree.dirs.add('/slot0');
  tree.dirs.add('/__device');
  tree.files.set('/slot0/Profile.dat', new Uint8Array([10, 20, 30, 40, 50]));
  tree.files.set('/Settings.bin', new Uint8Array([0x55, 0xaa]));
  tree.files.set('/__device/global.cfg', new Uint8Array([7, 8, 9]));
  const wxOriginal = encodeWxSave(tree);

  const exported = await exportWxSaveToJksvZip(wxOriginal, {
    titleId: '0100A55003B5C000',
    titleName: 'Cave Story+',
    nickname: 'Player1',
    now: new Date(2026, 11, 20, 19, 15, 30),
  });

  assert.equal(exported.fileName, 'Cave Story+ - Player1 - 2026-12-20_19-15-30.zip');
  assert.equal(exported.fileCount, 2);
  assert.equal(exported.totalBytes, 7);
  assert.equal(exported.saveDataType, FS_SAVE_TYPE_ACCOUNT);
  assert.equal(sniffZipKind(exported.bytes), 'jksv-save');

  const zipNames = listZipEntryNames(exported.bytes);
  assert.ok(zipNames.includes(NX_SAVE_META_FILENAME));
  assert.ok(zipNames.includes('slot0/Profile.dat'));
  assert.ok(zipNames.includes('Settings.bin'));
  assert.ok(!zipNames.some((n) => n.includes('__device')));

  // Re-import into existing WXSAVE01 (auto-detecting titleId from .nx_save_meta.bin!)
  const imported = await importSaveFromZip(exported.bytes, {
    existingWxSave: wxOriginal,
  });
  assert.equal(imported.titleId, '0100A55003B5C000');
  assert.equal(imported.fileCount, 2);
  assert.equal(imported.titleIdMismatchWarning, null);

  const restoredTree = decodeWxSave(imported.wxSaveBytes);
  assert.ok(!restoredTree.files.has('/.nx_save_meta.bin'));
  assert.deepEqual(Array.from(restoredTree.files.get('/slot0/Profile.dat')), [10, 20, 30, 40, 50]);
  assert.deepEqual(Array.from(restoredTree.files.get('/Settings.bin')), [0x55, 0xaa]);
  // Sibling /__device namespace preserved!
  assert.deepEqual(Array.from(restoredTree.files.get('/__device/global.cfg')), [7, 8, 9]);
});

test('Device-only save exports as saveDataType=3 and imports back under /__device', async () => {
  const tree = createEmptySaveTree();
  tree.files.set('/__device/main.dat', new Uint8Array([1, 3, 5, 7]));
  const exported = await exportWxSaveToJksvZip(encodeWxSave(tree), {
    titleId: '01006F8002326000',
    titleName: 'Island Save',
  });
  assert.equal(exported.saveDataType, FS_SAVE_TYPE_DEVICE);

  const imported = await importSaveFromZip(exported.bytes);
  assert.equal(imported.saveDataType, FS_SAVE_TYPE_DEVICE);
  const restored = decodeWxSave(imported.wxSaveBytes);
  assert.deepEqual(Array.from(restored.files.get('/__device/main.dat')), [1, 3, 5, 7]);
});

test('importSaveFromZip handles plain Ryujinx/Yuzu zips, safe wrapper unwrap, and OS junk', async () => {
  // 1. Plain zip with a real game subdirectory "slot0/" MUST NOT unwrap "slot0/"
  const plainGameSubdirZip = await writeZipArchive([
    { name: 'slot0/save.bin', data: new Uint8Array([9, 9, 9]) },
    { name: '__MACOSX/slot0/._save.bin', data: new Uint8Array([0]) },
    { name: '.DS_Store', data: new Uint8Array([0]) },
  ]);
  assert.equal(sniffZipKind(plainGameSubdirZip), 'unknown');

  // Without targetTitleId or embedded ID, throws SaveImportTargetRequiredError
  await assert.rejects(
    () => importSaveFromZip(plainGameSubdirZip, { sourceName: 'my_backup.zip' }),
    SaveImportTargetRequiredError,
  );

  // With explicit targetTitleId, keeps /slot0/save.bin intact and strips OS junk
  const plainRes = await importSaveFromZip(plainGameSubdirZip, {
    targetTitleId: '0100554023408000',
    sourceName: 'my_backup.zip',
  });
  const plainTree = decodeWxSave(plainRes.wxSaveBytes);
  assert.equal(plainTree.files.size, 1);
  assert.deepEqual(Array.from(plainTree.files.get('/slot0/save.bin')), [9, 9, 9]);

  // 2. Wrapped JKSV zip (single folder containing .nx_save_meta.bin) unwraps cleanly
  const meta = buildNxSaveMeta({
    titleId: 0x0100554023408000n,
    saveDataType: FS_SAVE_TYPE_ACCOUNT,
    payloadBytes: 4,
  });
  const wrappedZip = await writeZipArchive([
    { name: 'FireRedBackup/.nx_save_meta.bin', data: meta },
    { name: 'FireRedBackup/savedata.bin', data: new Uint8Array([4, 3, 2, 1]) },
  ]);
  assert.equal(sniffZipKind(wrappedZip), 'jksv-save');
  const wrappedRes = await importSaveFromZip(wrappedZip);
  assert.equal(wrappedRes.titleId, '0100554023408000');
  const wrappedTree = decodeWxSave(wrappedRes.wxSaveBytes);
  assert.deepEqual(Array.from(wrappedTree.files.get('/savedata.bin')), [4, 3, 2, 1]);

  // 3. Firmware zip sniffing
  const fwZip = await writeZipArchive([
    { name: '0100000000001000.nca', data: new Uint8Array([1, 2, 3, 4]) },
  ]);
  assert.equal(sniffZipKind(fwZip), 'firmware');
});

test('importSaveFromEntries reports mismatch warning when target overrides .nx_save_meta.bin', () => {
  const meta = buildNxSaveMeta({
    titleId: 0x0100a55003b5c000n,
    saveDataType: FS_SAVE_TYPE_ACCOUNT,
    payloadBytes: 2,
  });
  const res = importSaveFromEntries(
    [
      { path: NX_SAVE_META_FILENAME, data: meta },
      { path: 'data.sav', data: new Uint8Array([1, 2]) },
    ],
    { targetTitleId: '0100554023408000' },
  );
  assert.equal(res.titleId, '0100554023408000');
  assert.ok(res.titleIdMismatchWarning && res.titleIdMismatchWarning.includes('0100A55003B5C000'));
});

test('exportAllSavesToJksvZip packs multiple per-user and system saves into one master ZIP', async () => {
  const tree1 = createEmptySaveTree();
  tree1.files.set('/Profile.dat', new Uint8Array([1, 2, 3]));
  const tree2 = createEmptySaveTree();
  tree2.files.set('/slot0/save.bin', new Uint8Array([4, 5, 6, 7]));

  const bulk = await exportAllSavesToJksvZip(
    [
      {
        titleId: '0100A55003B5C000',
        titleName: 'Cave Story+',
        nickname: 'WasmNX',
        accountUidHex: '01000000000000005741534D4E580001',
        wxSaveBytes: encodeWxSave(tree1),
      },
      {
        titleId: '0100A55003B5C000',
        titleName: 'Cave Story+',
        nickname: 'Link',
        accountUidHex: '02000000000000005741534D4E580002',
        wxSaveBytes: encodeWxSave(tree2),
      },
    ],
    new Date(2026, 11, 20, 20, 30, 0),
  );

  assert.equal(bulk.fileName, 'WasmNX_AllSaves_2026-12-20_20-30-00.zip');
  assert.equal(bulk.saveCount, 2);
  assert.equal(bulk.fileCount, 2);
  assert.equal(bulk.totalBytes, 7);

  const names = listZipEntryNames(bulk.bytes);
  assert.ok(names.includes('WasmNX/Cave Story+ [0100A55003B5C000]/.nx_save_meta.bin'));
  assert.ok(names.includes('WasmNX/Cave Story+ [0100A55003B5C000]/Profile.dat'));
  assert.ok(names.includes('Link/Cave Story+ [0100A55003B5C000]/.nx_save_meta.bin'));
  assert.ok(names.includes('Link/Cave Story+ [0100A55003B5C000]/slot0/save.bin'));
});

test('System save (0100000000001013 with /__sys_80000000000000d1/data.bin) preserves titleId and round-trips cleanly', async () => {
  const tree = createEmptySaveTree();
  const payload = new Uint8Array([0x53, 0x59, 0x53, 0x01, 0x02, 0x03]);
  tree.dirs.add('/__sys_80000000000000d1');
  tree.files.set('/__sys_80000000000000d1/data.bin', payload);

  const exported = await exportWxSaveToJksvZip(encodeWxSave(tree), {
    titleId: '0100000000001013',
    titleName: 'My Page',
    now: new Date(2026, 11, 20, 21, 0, 0),
  });

  assert.equal(exported.saveDataType, FS_SAVE_TYPE_SYSTEM);
  assert.equal(exported.fileCount, 1);
  assert.equal(exported.totalBytes, payload.byteLength);

  const preview = await inspectSaveImportFromZip(exported.bytes, exported.fileName);
  assert.equal(preview.isJksv, true);
  assert.equal(preview.isRawWxSave, false);
  assert.equal(preview.detectedTitleId, '0100000000001013');
  assert.equal(preview.detectedAccountUid, null);
  assert.equal(preview.saveDataType, FS_SAVE_TYPE_SYSTEM);
  assert.equal(preview.fileCount, 1);
  assert.equal(preview.totalBytes, payload.byteLength);

  const imported = await importSaveFromZip(exported.bytes);
  assert.equal(imported.titleId, '0100000000001013');
  assert.equal(imported.saveDataType, FS_SAVE_TYPE_SYSTEM);
  assert.equal(imported.fileCount, 1);
  assert.equal(imported.totalBytes, payload.byteLength);

  const restored = decodeWxSave(imported.wxSaveBytes);
  assert.deepEqual(
    Array.from(restored.files.get('/__sys_80000000000000d1/data.bin') ?? []),
    Array.from(payload),
  );
});

test('inspectSaveImportFromZip detects JKSV metadata vs plain ZIPs and raw WXSAVE01', async () => {
  const accountId = new Uint8Array([
    0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44,
    0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xfe, 0xdc,
  ]);
  const tree = createEmptySaveTree();
  tree.files.set('/slot0/save.dat', new Uint8Array([1, 2, 3, 4, 5]));
  tree.files.set('/config.bin', new Uint8Array([9, 8]));
  const wxBytes = encodeWxSave(tree);

  const jksv = await exportWxSaveToJksvZip(wxBytes, {
    titleId: '0100A55003B5C000',
    titleName: 'Cave Story+',
    nickname: 'Tester',
    accountId,
  });
  const jksvPreview = await inspectSaveImportFromZip(jksv.bytes, jksv.fileName);
  assert.equal(jksvPreview.sourceName, jksv.fileName);
  assert.equal(jksvPreview.isJksv, true);
  assert.equal(jksvPreview.isRawWxSave, false);
  assert.equal(jksvPreview.detectedTitleId, '0100A55003B5C000');
  assert.equal(jksvPreview.detectedAccountUid, 'AABBCCDD11223344556677889900FEDC');
  assert.equal(jksvPreview.saveDataType, FS_SAVE_TYPE_ACCOUNT);
  assert.equal(jksvPreview.fileCount, 2);
  assert.equal(jksvPreview.totalBytes, 7);

  // Plain ZIP without metadata or Title ID in filename returns detectedTitleId: null
  const plainZip = await writeZipArchive([
    { name: 'slot0/save.bin', data: new Uint8Array([10, 20, 30]) },
    { name: '.DS_Store', data: new Uint8Array([0]) },
  ]);
  const plainPreview = await inspectSaveImportFromZip(plainZip, 'my_plain_backup.zip');
  assert.equal(plainPreview.sourceName, 'my_plain_backup.zip');
  assert.equal(plainPreview.isJksv, false);
  assert.equal(plainPreview.isRawWxSave, false);
  assert.equal(plainPreview.detectedTitleId, null);
  assert.equal(plainPreview.detectedAccountUid, null);
  assert.equal(plainPreview.saveDataType, FS_SAVE_TYPE_ACCOUNT);
  assert.equal(plainPreview.fileCount, 1);
  assert.equal(plainPreview.totalBytes, 3);

  // Folder entries preview via inspectSaveImportFromEntries
  const entriesPreview = inspectSaveImportFromEntries(
    [{ path: '0100554023408000/savedata.bin', data: new Uint8Array([1, 2, 3, 4]) }],
    '0100554023408000',
  );
  assert.equal(entriesPreview.isJksv, false);
  assert.equal(entriesPreview.detectedTitleId, '0100554023408000');
  assert.equal(entriesPreview.fileCount, 1);
  assert.equal(entriesPreview.totalBytes, 4);

  // Raw WXSAVE01 binary preview
  const rawPreview = await inspectSaveImportFromZip(wxBytes, 'raw_save.bin');
  assert.equal(rawPreview.isJksv, false);
  assert.equal(rawPreview.isRawWxSave, true);
  assert.equal(rawPreview.detectedTitleId, null);
  assert.equal(rawPreview.detectedAccountUid, null);
  assert.equal(rawPreview.fileCount, 2);
  assert.equal(rawPreview.totalBytes, 7);
});
