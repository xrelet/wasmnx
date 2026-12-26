import assert from 'node:assert/strict';
import test from 'node:test';

import { base64ToBytes, bytesToBase64 } from '../src/runtime/base64.ts';
import { combinedFileName } from '../src/runtime/game_combiner.ts';
import {
  COMBINED_MARKER,
  TitleLibrary,
  buildMetadataPfs0Slice,
  parseNspFileNameHint,
  parsePfs0Header,
  readPfs0HeaderFromBlob,
} from '../src/runtime/title_library.ts';

function buildSyntheticPfs0(entries, omitPayload = false) {
  const encoder = new TextEncoder();
  const encodedNames = entries.map((e) => encoder.encode(e.name));
  let stringTableSize = 0;
  for (const n of encodedNames) {
    stringTableSize += n.byteLength + 1;
  }
  const entryTableOffset = 16;
  const stringTableOffset = entryTableOffset + entries.length * 24;
  const dataOffset = stringTableOffset + stringTableSize;

  let payloadSize = 0;
  for (const e of entries) {
    payloadSize += e.declaredSize ?? e.data.byteLength;
  }

  const totalBytes = omitPayload ? dataOffset : dataOffset + payloadSize;
  const buf = new Uint8Array(totalBytes);
  const view = new DataView(buf.buffer);

  // "PFS0" magic
  view.setUint32(0, 0x30534650, true);
  view.setUint32(4, entries.length, true);
  view.setUint32(8, stringTableSize, true);
  view.setUint32(12, 0, true);

  let strCursor = 0;
  let relOffset = 0;
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const nameBytes = encodedNames[i];
    const size = e.declaredSize ?? e.data.byteLength;
    const base = entryTableOffset + i * 24;
    view.setBigUint64(base, BigInt(relOffset), true);
    view.setBigUint64(base + 8, BigInt(size), true);
    view.setUint32(base + 16, strCursor, true);
    view.setUint32(base + 20, 0, true);

    buf.set(nameBytes, stringTableOffset + strCursor);
    buf[stringTableOffset + strCursor + nameBytes.byteLength] = 0;
    strCursor += nameBytes.byteLength + 1;

    if (!omitPayload && e.data.byteLength > 0) {
      buf.set(e.data, dataOffset + relOffset);
    }
    relOffset += size;
  }

  return { bytes: buf, dataOffset, stringTableSize };
}

function makeRawCnmt(titleIdHex, version, metaType = 0x80) {
  const bytes = new Uint8Array(0x40);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0x00, BigInt(`0x${titleIdHex}`), true);
  view.setUint32(0x08, version >>> 0, true);
  bytes[0x0c] = metaType;
  return bytes;
}

function makeFakeFile(name, bytes, relativePath = '') {
  const file = new File([bytes], name, { type: 'application/octet-stream' });
  if (relativePath) {
    Object.defineProperty(file, 'webkitRelativePath', {
      value: relativePath,
      configurable: true,
    });
  }
  return file;
}

function makeMockDirectoryHandle(name, files, permissionState = 'granted') {
  return {
    kind: 'directory',
    name,
    async queryPermission() {
      return permissionState;
    },
    async requestPermission() {
      permissionState = 'granted';
      return 'granted';
    },
    async *values() {
      for (const file of files) {
        yield {
          kind: 'file',
          name: file.name,
          async getFile() {
            return file;
          },
        };
      }
    },
  };
}

test('parsePfs0Header parses synthetic PFS0 entry tables without reading large payloads', () => {
  const tikBytes = new Uint8Array([0x01, 0x02, 0x03, 0x04]);
  const cnmtBytes = makeRawCnmt('01009AA000FAA000', 0);
  const hugeProgramSize = 250 * 1024 * 1024; // 250 MiB declared payload

  // Build header-only buffer simulating a 64 KiB header read of a 250 MiB NSP
  const { bytes, dataOffset, stringTableSize } = buildSyntheticPfs0(
    [
      { name: '01009aa000faa0000000000000000000.tik', data: tikBytes, declaredSize: 0x2c0 },
      { name: 'app.cnmt', data: cnmtBytes, declaredSize: cnmtBytes.byteLength },
      { name: 'program.nca', data: new Uint8Array(0), declaredSize: hugeProgramSize },
    ],
    true,
  );

  const parsed = parsePfs0Header(bytes);
  assert.ok(parsed);
  assert.equal(parsed.fileCount, 3);
  assert.equal(parsed.stringTableSize, stringTableSize);
  assert.equal(parsed.dataOffset, dataOffset);
  assert.equal(parsed.entries.length, 3);

  assert.equal(parsed.entries[0].name, '01009aa000faa0000000000000000000.tik');
  assert.equal(parsed.entries[0].relativeOffset, 0);
  assert.equal(parsed.entries[0].offset, dataOffset);
  assert.equal(parsed.entries[0].size, 0x2c0);

  assert.equal(parsed.entries[1].name, 'app.cnmt');
  assert.equal(parsed.entries[1].relativeOffset, 0x2c0);
  assert.equal(parsed.entries[1].offset, dataOffset + 0x2c0);
  assert.equal(parsed.entries[1].size, cnmtBytes.byteLength);

  assert.equal(parsed.entries[2].name, 'program.nca');
  assert.equal(parsed.entries[2].size, hugeProgramSize);

  // Reject invalid magic and truncated buffers
  const badMagic = bytes.slice();
  badMagic[0] = 0x00;
  assert.equal(parsePfs0Header(badMagic), null);
  assert.equal(parsePfs0Header(bytes.subarray(0, 12)), null);
  assert.equal(parsePfs0Header(bytes.subarray(0, dataOffset - 4)), null);
});

test('parseNspFileNameHint separates Base, Update, and DLC with 64-bit Title IDs', () => {
  const base = parseNspFileNameHint('Mario Kart 8 Deluxe [0100152000022000][v0][Base].nsp');
  assert.equal(base.rawTitleId, '0100152000022000');
  assert.equal(base.baseTitleId, '0100152000022000');
  assert.equal(base.isUpdate, false);
  assert.equal(base.isDlc, false);
  assert.equal(base.version, 0);
  assert.equal(base.name, 'Mario Kart 8 Deluxe');

  const update = parseNspFileNameHint('Mario Kart 8 Deluxe [0100152000022800][v196608][UPD].nsp');
  assert.equal(update.rawTitleId, '0100152000022800');
  assert.equal(update.baseTitleId, '0100152000022000');
  assert.equal(update.isUpdate, true);
  assert.equal(update.isDlc, false);
  assert.equal(update.version, 196608);
  assert.equal(update.name, 'Mario Kart 8 Deluxe');

  // Verify 64-bit BigInt bitmasking preserves upper 32 bits cleanly
  const highBitUpd = parseNspFileNameHint('Sample Title [01009AA000FAA800][v65536].nsp');
  assert.equal(highBitUpd.baseTitleId, '01009AA000FAA000');
  assert.equal(highBitUpd.isUpdate, true);
  assert.equal(highBitUpd.isDlc, false);

  const dlc = parseNspFileNameHint('Sample Title [01009AA000FAB001][v0][DLC].nsp');
  assert.equal(dlc.isDlc, true);
  assert.equal(dlc.isUpdate, false);

  const underscoreName = parseNspFileNameHint('Hollow_Knight_(0100633007D48000)_v0.nsp');
  assert.equal(underscoreName.baseTitleId, '0100633007D48000');
  assert.equal(underscoreName.isUpdate, false);
  assert.equal(underscoreName.name, 'Hollow Knight');
});

test('TitleLibrary transitions VGCs between inserted and ejected while preserving cached .cnmt, nacp, and icon', async () => {
  const lib = new TitleLibrary();
  await lib.init();

  const tidA = '01009AA000FAA000';
  const tidAUpd = '01009AA000FAA800';
  const tidB = '0100633007D48000';

  const cnmtA = makeRawCnmt(tidA, 0, 0x80);
  const cnmtAUpd = makeRawCnmt(tidAUpd, 131072, 0x81);
  const cnmtB = makeRawCnmt(tidB, 0, 0x80);

  const nacpA = new Uint8Array(0x4000).fill(0x41);
  const iconA = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0xaa, 0xbb, 0xff, 0xd9]);
  const nacpB = new Uint8Array(0x4000).fill(0x42);
  const iconB = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0xcc, 0xdd, 0xff, 0xd9]);

  const fileABase = makeFakeFile(
    `Alpha Quest [${tidA}][v0][Base].nsp`,
    buildSyntheticPfs0([{ name: 'base.cnmt', data: cnmtA }]).bytes,
    `SwitchGames/Alpha Quest [${tidA}][v0][Base].nsp`,
  );
  const fileAUpd = makeFakeFile(
    `Alpha Quest [${tidAUpd}][v131072][UPD].nsp`,
    buildSyntheticPfs0([{ name: 'upd.cnmt', data: cnmtAUpd }]).bytes,
    `SwitchGames/Alpha Quest [${tidAUpd}][v131072][UPD].nsp`,
  );
  const fileBBase = makeFakeFile(
    `Beta Runner [${tidB}][v0][Base].nsp`,
    buildSyntheticPfs0([{ name: 'beta.cnmt', data: cnmtB }]).bytes,
    `SwitchGames/Beta Runner [${tidB}][v0][Base].nsp`,
  );

  let extractCalls = 0;
  const mockExtractor = async (_bytes, fileName) => {
    extractCalls += 1;
    if (fileName.includes(tidAUpd)) {
      return {
        titleId: tidAUpd,
        version: 131072,
        name: 'Alpha Quest DX',
        author: 'Studio Alpha',
        displayVersion: '1.2.0',
        cnmtBytes: cnmtAUpd,
        nacpBytes: nacpA,
        iconBytes: iconA,
      };
    }
    if (fileName.includes(tidA)) {
      return {
        titleId: tidA,
        version: 0,
        name: 'Alpha Quest',
        author: 'Studio Alpha',
        displayVersion: '1.0.0',
        cnmtBytes: cnmtA,
        nacpBytes: nacpA,
        iconBytes: iconA,
      };
    }
    if (fileName.includes(tidB)) {
      return {
        titleId: tidB,
        version: 0,
        name: 'Beta Runner',
        author: 'Studio Beta',
        displayVersion: '1.0.4',
        cnmtBytes: cnmtB,
        nacpBytes: nacpB,
        iconBytes: iconB,
      };
    }
    return null;
  };

  // Step 1: Mount folder with both games (Game A Base+Update, Game B Base)
  const mount1 = await lib.mountFileList([fileABase, fileAUpd, fileBBase], undefined, mockExtractor);
  assert.equal(mount1.mounted, true);
  assert.equal(mount1.folderName, 'SwitchGames');
  assert.equal(mount1.insertedCount, 2);
  assert.equal(mount1.ejectedCount, 0);
  assert.equal(lib.getMountedFolderName(), 'SwitchGames');

  const recA1 = lib.getTitle(tidA);
  const recB1 = lib.getTitle(tidB);
  assert.ok(recA1 && recB1);
  assert.equal(recA1.status, 'inserted');
  assert.equal(recA1.name, 'Alpha Quest DX');
  assert.equal(recA1.author, 'Studio Alpha');
  assert.equal(recA1.displayVersion, '1.2.0');
  assert.equal(recA1.version, 131072);
  assert.equal(recA1.fileName, fileABase.name);
  assert.equal(recA1.updateFileName, fileAUpd.name);
  assert.equal(recA1.cnmtBase64, bytesToBase64(cnmtAUpd));
  assert.equal(recA1.nacpBase64, bytesToBase64(nacpA));
  assert.equal(recA1.iconBase64, bytesToBase64(iconA));

  assert.equal(recB1.status, 'inserted');
  assert.equal(recB1.name, 'Beta Runner');
  assert.equal(recB1.updateFileName, null);
  assert.deepEqual(base64ToBytes(recB1.iconBase64), iconB);

  const pairA = await lib.readMountedNspPair(tidA);
  assert.ok(pairA);
  assert.equal(pairA.baseFile.name, fileABase.name);
  assert.equal(pairA.updateFile?.name, fileAUpd.name);

  // Step 2: Remove Game B from folder -> Game B becomes 'ejected' while preserving cached .cnmt/nacp/icon!
  const mount2 = await lib.mountFileList([fileABase, fileAUpd], 'SwitchGames', mockExtractor);
  assert.equal(mount2.insertedCount, 1);
  assert.equal(mount2.ejectedCount, 1);

  const recA2 = lib.getTitle(tidA);
  const recB2 = lib.getTitle(tidB);
  assert.equal(recA2?.status, 'inserted');
  assert.equal(recB2?.status, 'ejected');
  assert.equal(recB2?.name, 'Beta Runner');
  assert.equal(recB2?.author, 'Studio Beta');
  assert.equal(recB2?.displayVersion, '1.0.4');
  assert.equal(recB2?.cnmtBase64, bytesToBase64(cnmtB));
  assert.equal(recB2?.nacpBase64, bytesToBase64(nacpB));
  assert.equal(recB2?.iconBase64, bytesToBase64(iconB));
  assert.equal(await lib.readMountedNspPair(tidB), null);

  // Step 3: Unmount folder -> ALL titles become 'ejected' while preserving cached metadata
  await lib.unmountFolder();
  assert.equal(lib.getMountedFolderName(), null);
  assert.equal(lib.getTitle(tidA)?.status, 'ejected');
  assert.equal(lib.getTitle(tidB)?.status, 'ejected');
  assert.equal(lib.getTitle(tidA)?.nacpBase64, bytesToBase64(nacpA));
  assert.equal(lib.getTitle(tidB)?.iconBase64, bytesToBase64(iconB));
  assert.equal(await lib.readMountedNspPair(tidA), null);

  // Step 4: Re-mount via directory handle with both games -> both return to 'inserted' without re-extracting!
  const callsBeforeRemount = extractCalls;
  const mockHandle = makeMockDirectoryHandle('SwitchGames', [fileABase, fileAUpd, fileBBase]);
  const mount3 = await lib.mountDirectoryHandle(mockHandle, mockExtractor);
  assert.equal(mount3.insertedCount, 2);
  assert.equal(mount3.ejectedCount, 0);
  assert.equal(lib.getTitle(tidA)?.status, 'inserted');
  assert.equal(lib.getTitle(tidB)?.status, 'inserted');
  assert.equal(extractCalls, callsBeforeRemount); // Cache hit skipped re-extraction!

  const pairB = await lib.readMountedNspPair(tidB);
  assert.ok(pairB);
  assert.equal(pairB.baseFile.name, fileBBase.name);
  assert.equal(pairB.updateFile, null);

  // Step 5: Register an individual loaded NSP -> inserted alongside folder titles
  const tidC = '01002B30028F6000';
  const fileC = makeFakeFile(
    `Celeste [${tidC}][v0].nsp`,
    buildSyntheticPfs0([{ name: `${tidC.toLowerCase()}0000000000000000.tik`, data: new Uint8Array(16) }]).bytes,
  );
  const regC = await lib.registerSingleLoadedNsp(fileC);
  assert.ok(regC);
  assert.equal(regC.titleId, tidC);
  assert.equal(regC.status, 'inserted');
  assert.equal(lib.getTitles().length, 3);
  assert.equal((await lib.readMountedNspPair(tidC))?.baseFile.name, fileC.name);

  // Step 6: Clear library resets all titles and folder metadata
  await lib.clear();
  assert.equal(lib.getTitles().length, 0);
  assert.equal(lib.getMountedFolderName(), null);
  assert.equal(lib.hasSavedFolderHandle(), false);
});

test('TitleLibrary discovers Title ID from PFS0 .tik / .cnmt entries when filename has no ID', async () => {
  const lib = new TitleLibrary();
  await lib.init();

  const tid = '0100ABC001234000';
  const cnmt = makeRawCnmt(tid, 65536, 0x80);
  const unnamedFile = makeFakeFile(
    'mystery_game.nsp',
    buildSyntheticPfs0([
      { name: `${tid.toLowerCase()}0000000000000000.tik`, data: new Uint8Array(8) },
      { name: 'meta.cnmt', data: cnmt },
    ]).bytes,
  );

  const res = await lib.mountFileList([unnamedFile], 'LocalNSPs');
  assert.equal(res.insertedCount, 1);
  const rec = lib.getTitle(tid);
  assert.ok(rec);
  assert.equal(rec.titleId, tid);
  assert.equal(rec.version, 65536);
  assert.equal(rec.status, 'inserted');
  assert.equal(rec.cnmtBase64, bytesToBase64(cnmt));
});

test('TitleLibrary rejects update-only and DLC-only NSPs from single registration and folder listing', async () => {
  const lib = new TitleLibrary();
  await lib.init();

  const updTid = '0100A55003B5C800';
  const dlcTid = '0100A55003B5C001';
  const updFile = makeFakeFile(
    `Cave Story+ [${updTid}][v65536][UPD].nsp`,
    buildSyntheticPfs0([{ name: 'patch.cnmt', data: makeRawCnmt(updTid, 65536, 0x81) }]).bytes,
  );
  const dlcFile = makeFakeFile(
    `Cave Story+ DLC [${dlcTid}][v0].nsp`,
    buildSyntheticPfs0([{ name: 'dlc.cnmt', data: makeRawCnmt(dlcTid, 0, 0x82) }]).bytes,
  );
  // Update NSP whose filename has NO [UPD] / 800 hint, only detected by encrypted .cnmt extractor
  const disguisedUpdFile = makeFakeFile(
    'mystery_patch.nsp',
    buildSyntheticPfs0([{ name: 'opaque.nca', data: new Uint8Array(16) }]).bytes,
  );

  const inspUpd = await lib.inspectSingleNspFile(updFile);
  assert.equal(inspUpd.isUpdate, true);
  assert.equal(inspUpd.isDlc, false);
  assert.equal(inspUpd.baseTitleId, '0100A55003B5C000');

  const inspDlc = await lib.inspectSingleNspFile(dlcFile);
  assert.equal(inspDlc.isUpdate, false);
  assert.equal(inspDlc.isDlc, true);

  // registerSingleLoadedNsp must reject update-only & DLC-only NSPs
  assert.equal(await lib.registerSingleLoadedNsp(updFile), null);
  assert.equal(await lib.registerSingleLoadedNsp(dlcFile), null);
  assert.equal(
    await lib.registerSingleLoadedNsp(disguisedUpdFile, null, async () => ({
      titleId: '0100A55003B5C000',
      rawTitleId: updTid,
      isUpdate: true,
      isDlc: false,
      version: 65536,
    })),
    null,
  );
  assert.equal(lib.getTitles().length, 0);

  // Mounting a folder containing only update + DLC (including disguised update) produces 0 inserted VGCs
  const res = await lib.mountFileList([updFile, dlcFile, disguisedUpdFile], 'UpdatesOnly', async () => ({
    titleId: '0100A55003B5C000',
    rawTitleId: updTid,
    isUpdate: true,
    isDlc: false,
    version: 65536,
  }));
  assert.equal(res.insertedCount, 0);
  assert.equal(lib.getTitles().length, 0);
});

function buildSyntheticHfs0(entries) {
  const encoder = new TextEncoder();
  const encodedNames = entries.map((e) => encoder.encode(e.name));
  let stringTableSize = 0;
  for (const n of encodedNames) {
    stringTableSize += n.byteLength + 1;
  }
  while (stringTableSize % 16 !== 0) stringTableSize += 1;
  const entryTableOffset = 16;
  const stringTableOffset = entryTableOffset + entries.length * 64;
  const dataOffset = stringTableOffset + stringTableSize;
  let payloadSize = 0;
  for (const e of entries) payloadSize += e.data.byteLength;
  const buf = new Uint8Array(dataOffset + payloadSize);
  const view = new DataView(buf.buffer);
  view.setUint32(0, 0x30534648, true); // "HFS0"
  view.setUint32(4, entries.length, true);
  view.setUint32(8, stringTableSize, true);
  let strCursor = 0;
  let relCursor = 0;
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const nameBytes = encodedNames[i];
    const base = entryTableOffset + i * 64;
    view.setBigUint64(base, BigInt(relCursor), true);
    view.setBigUint64(base + 8, BigInt(e.data.byteLength), true);
    view.setUint32(base + 16, strCursor, true);
    buf.set(nameBytes, stringTableOffset + strCursor);
    buf[stringTableOffset + strCursor + nameBytes.byteLength] = 0;
    strCursor += nameBytes.byteLength + 1;
    buf.set(e.data, dataOffset + relCursor);
    relCursor += e.data.byteLength;
  }
  return buf;
}

function buildSyntheticXci(secureEntries, keyAreaPrefix = 0) {
  const secureHfs0 = buildSyntheticHfs0(secureEntries);
  const rootHfs0 = buildSyntheticHfs0([
    { name: 'update', data: new Uint8Array(16) },
    { name: 'normal', data: new Uint8Array(16) },
    { name: 'secure', data: secureHfs0 },
  ]);
  const hfs0Offset = 0xf000;
  const buf = new Uint8Array(keyAreaPrefix + hfs0Offset + rootHfs0.byteLength);
  const view = new DataView(buf.buffer);
  view.setUint32(keyAreaPrefix + 0x100, 0x44414548, true); // "HEAD"
  view.setBigUint64(keyAreaPrefix + 0x130, BigInt(hfs0Offset), true);
  view.setBigUint64(keyAreaPrefix + 0x138, BigInt(256), true);
  buf.set(rootHfs0, keyAreaPrefix + hfs0Offset);
  return buf;
}

test('XCI header parsing, KeyArea prefix, filename hints, and VGC pairing with update NSP work cleanly', async () => {
  const tid = '0100000000010000';
  const updTid = '0100000000010800';
  const hint = parseNspFileNameHint(`Super Mario Odyssey [${tid}][v0].xci`);
  assert.equal(hint.baseTitleId, tid);
  assert.equal(hint.isUpdate, false);
  assert.equal(hint.name, 'Super Mario Odyssey');

  const cnmtBytes = makeRawCnmt(tid, 0, 0x80);
  const ncaBytes = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04]);

  for (const prefix of [0, 0x1000]) {
    const xciBytes = buildSyntheticXci(
      [
        { name: 'Application_0100000000010000.cnmt', data: cnmtBytes },
        { name: '0123456789abcdef0123456789abcdef.nca', data: ncaBytes },
      ],
      prefix,
    );
    const xciFile = makeFakeFile(`Super Mario Odyssey [${tid}][v0].xci`, xciBytes);
    const hdr = await readPfs0HeaderFromBlob(xciFile);
    assert.ok(hdr);
    assert.equal(hdr.entries.length, 2);
    const ncaEntry = hdr.entries.find((e) => e.name.endsWith('.nca'));
    assert.ok(ncaEntry);
    const slicedNca = new Uint8Array(await xciFile.slice(ncaEntry.offset, ncaEntry.offset + ncaEntry.size).arrayBuffer());
    assert.deepEqual(slicedNca, ncaBytes);

    const sliceBytes = await buildMetadataPfs0Slice(xciFile, hdr);
    assert.ok(sliceBytes && sliceBytes.byteLength > 0);
  }

  // Mount base .xci + update .nsp together in VGC library
  const lib = new TitleLibrary();
  await lib.init();
  const xciBase = makeFakeFile(
    `Super Mario Odyssey [${tid}][v0].xci`,
    buildSyntheticXci([{ name: 'app.cnmt', data: cnmtBytes }]),
    'Games/Super Mario Odyssey [0100000000010000][v0].xci',
  );
  const nspUpd = makeFakeFile(
    `Super Mario Odyssey [${updTid}][v196608][UPD].nsp`,
    buildSyntheticPfs0([{ name: 'upd.cnmt', data: makeRawCnmt(updTid, 196608, 0x81) }]).bytes,
    'Games/Super Mario Odyssey [0100000000010800][v196608][UPD].nsp',
  );
  const mounted = await lib.mountFileList([xciBase, nspUpd], 'Games');
  assert.equal(mounted.insertedCount, 1);
  const rec = lib.getTitle(tid);
  assert.ok(rec);
  assert.equal(rec.fileName, xciBase.name);
  assert.equal(rec.updateFileName, nspUpd.name);
  const pair = await lib.readMountedNspPair(tid);
  assert.equal(pair?.baseFile.name, xciBase.name);
  assert.equal(pair?.updateFile?.name, nspUpd.name);
});

test('TitleLibrary orders titles by most recently launched first', async () => {
  const lib = new TitleLibrary();
  await lib.init();
  const tidA = '0100111000AAA000';
  const tidB = '0100222000BBB000';
  const tidC = '0100333000CCC000';
  const fileA = makeFakeFile(`Alpha [${tidA}][v0].nsp`, buildSyntheticPfs0([{ name: 'a.cnmt', data: makeRawCnmt(tidA, 0, 0x80) }]).bytes);
  const fileB = makeFakeFile(`Beta [${tidB}][v0].nsp`, buildSyntheticPfs0([{ name: 'b.cnmt', data: makeRawCnmt(tidB, 0, 0x80) }]).bytes);
  const fileC = makeFakeFile(`Gamma [${tidC}][v0].nsp`, buildSyntheticPfs0([{ name: 'c.cnmt', data: makeRawCnmt(tidC, 0, 0x80) }]).bytes);

  await lib.mountFileList([fileA, fileB, fileC], 'Games');
  assert.deepEqual(lib.getTitles().map((t) => t.titleId), [tidA, tidB, tidC]);

  await lib.recordTitlePlayed(tidC, 1000);
  await lib.recordTitlePlayed(tidB, 2000);
  assert.deepEqual(lib.getTitles().map((t) => t.titleId), [tidB, tidC, tidA]);
});

function gameFile(name, entries = []) {
  return new File([buildSyntheticPfs0([{ name: 'a.nca', data: new Uint8Array(16) }, ...entries]).bytes], name);
}

function versionedLibrary(files, choices = new Map()) {
  let extractions = 0;
  const extractor = async (_bytes, fileName) => {
    extractions += 1;
    const { version, isUpdate } = parseNspFileNameHint(fileName);
    return { version, isUpdate, name: 'Game', displayVersion: `1.${version >> 16}.0`, nacpBytes: new Uint8Array([version >> 16]) };
  };
  const library = new TitleLibrary((titleId) => choices.get(titleId));
  return {
    library,
    choices,
    extractor,
    mount: () => library.mountFileList(files, 'Games', extractor),
    extractions: () => extractions,
  };
}

const GAME = '0100AAAA00000000';
const UPDATE = '0100AAAA00000800';
const originalGame = gameFile(`Game [${GAME}][v0].nsp`);
const firstUpdate = gameFile(`Game [${UPDATE}][v65536].nsp`);
const secondUpdate = gameFile(`Game [${UPDATE}][v131072].nsp`);
const combinedGame = gameFile(`Game [${GAME}][v131072][Combined].nsp`, [
  { name: COMBINED_MARKER, data: new Uint8Array(4) },
]);

test('every version in the folder is listed and the newest one starts', async () => {
  const { library, mount } = versionedLibrary([secondUpdate, originalGame, firstUpdate]);
  await mount();
  assert.deepEqual(
    library.getVersions(GAME).map(({ version, displayVersion, updateFileName }) => [version, displayVersion, updateFileName]),
    [
      [131072, '1.2.0', secondUpdate.name],
      [65536, '1.1.0', firstUpdate.name],
      [0, '1.0.0', null],
    ],
  );
  assert.equal(library.getTitle(GAME).displayVersion, '1.2.0');
  assert.equal((await library.readMountedNspPair(GAME)).updateFile.name, secondUpdate.name);
});

test('a chosen version replaces the newest one until it is gone', async () => {
  const { library, mount, choices, extractor } = versionedLibrary([originalGame, firstUpdate, secondUpdate]);
  await mount();
  choices.set(GAME, 65536);
  assert.equal(await library.applyChosenVersions(extractor), true);
  assert.equal(await library.applyChosenVersions(extractor), false);
  assert.equal(library.getTitle(GAME).displayVersion, '1.1.0');
  assert.equal(library.getTitle(GAME).version, 65536);
  assert.equal((await library.readMountedNspPair(GAME)).updateFile.name, firstUpdate.name);

  choices.set(GAME, 0);
  await library.applyChosenVersions(extractor);
  assert.equal(library.getTitle(GAME).displayVersion, '1.0.0');
  assert.equal((await library.readMountedNspPair(GAME)).updateFile, null);

  choices.set(GAME, 999);
  await library.applyChosenVersions(extractor);
  assert.equal(library.getTitle(GAME).version, 131072);
});

test('files are examined again only when they change', async () => {
  const { library, mount, extractions } = versionedLibrary([originalGame, firstUpdate, secondUpdate]);
  await mount();
  const first = extractions();
  await mount();
  await library.rescanMountedDirectory();
  assert.equal(extractions(), first);
  assert.equal(library.getVersions(GAME).length, 3);
});

test('a combined file is preferred, but updates only go on the original game', async () => {
  const thirdUpdate = gameFile(`Game [${UPDATE}][v196608].nsp`);
  const { library, mount } = versionedLibrary([originalGame, secondUpdate, combinedGame]);
  await mount();
  const [newest, oldest] = library.getVersions(GAME);
  assert.equal(newest.isCombined, true);
  assert.equal(newest.updateFileName, null);
  assert.equal(oldest.fileName, originalGame.name);
  assert.equal((await library.readOriginalFile(GAME)).name, originalGame.name);

  const alone = versionedLibrary([combinedGame, secondUpdate, thirdUpdate]);
  await alone.mount();
  assert.equal(alone.library.getVersions(GAME).length, 1);
  assert.equal(await alone.library.readOriginalFile(GAME), null);
  assert.deepEqual(
    alone.library.getUnusedUpdates().map(({ fileName, needsOriginal }) => [fileName, needsOriginal]),
    [[thirdUpdate.name, true]],
  );
});

test('an update without its game is reported', async () => {
  const { library, mount } = versionedLibrary([firstUpdate]);
  const { insertedCount } = await mount();
  assert.equal(insertedCount, 0);
  assert.deepEqual(library.getUnusedUpdates(), [
    { titleId: GAME, name: 'Game', fileName: firstUpdate.name, needsOriginal: false },
  ]);
  await library.unmountFolder();
  assert.deepEqual(library.getUnusedUpdates(), []);
});

test('the suggested name of a combined file says what it holds', () => {
  const name = combinedFileName('Game: Part 1/2', GAME, 131072);
  assert.equal(name, `Game Part 1 2 [${GAME}][v131072][Combined].nsp`);
  const hint = parseNspFileNameHint(name);
  assert.equal(hint.rawTitleId, GAME);
  assert.equal(hint.version, 131072);
  assert.equal(hint.isUpdate, false);
});

test('a combined file is recognized as a game after it was renamed', async () => {
  const ticket = `${UPDATE.toLowerCase()}0000000000000004.tik`;
  const renamed = gameFile('my game.nsp', [
    { name: ticket, data: new Uint8Array(4) },
    { name: COMBINED_MARKER, data: new Uint8Array(4) },
  ]);
  const info = await new TitleLibrary().inspectSingleNspFile(renamed);
  assert.equal(info.isUpdate, false);
  assert.equal(info.rawTitleId, GAME);
  assert.equal(info.isCombined, true);
});
