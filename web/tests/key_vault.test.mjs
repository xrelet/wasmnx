import assert from 'node:assert/strict';
import test from 'node:test';

import {
  KeyVault,
  LIBHAC_DERIVATION_SOURCES,
  compactProdKeysText,
  isLikelyTitleKeysText,
  parseTitleKeysText,
} from '../src/runtime/key_vault.ts';

function fakeHex(byteLen, seed) {
  let out = '';
  for (let i = 0; i < byteLen; i += 1) {
    out += ((seed * 29 + i * 7 + 1) & 0xff).toString(16).padStart(2, '0');
  }
  return out;
}

test('compactProdKeysText collapses a full 180-line synthetic prod.keys down to 9 root keys', () => {
  const lines = [
    '# Synthetic 180-entry prod.keys fixture (non-secret)',
    `header_key = ${fakeHex(32, 1)}`,
    `aes_kek_generation_source = ${fakeHex(16, 2)}`,
    `aes_key_generation_source = ${fakeHex(16, 3)}`,
    `header_kek_source = ${fakeHex(16, 4)}`,
    `header_key_source = ${fakeHex(32, 5)}`,
    `titlekek_source = ${fakeHex(16, 6)}`,
    `key_area_key_application_source = ${fakeHex(16, 7)}`,
    `key_area_key_ocean_source = ${fakeHex(16, 8)}`,
    `key_area_key_system_source = ${fakeHex(16, 9)}`,
  ];

  // Add 23 generations (0x00..0x16) of master_key, titlekek, key_area_key_{app,ocean,system}, package1/2, etc.
  for (let g = 0; g <= 0x16; g += 1) {
    const hex = g.toString(16).padStart(2, '0');
    lines.push(`master_key_${hex} = ${fakeHex(16, 20 + g)}`);
    lines.push(`titlekek_${hex} = ${fakeHex(16, 50 + g)}`);
    lines.push(`key_area_key_application_${hex} = ${fakeHex(16, 80 + g)}`);
    lines.push(`key_area_key_ocean_${hex} = ${fakeHex(16, 110 + g)}`);
    lines.push(`key_area_key_system_${hex} = ${fakeHex(16, 140 + g)}`);
    lines.push(`package2_key_${hex} = ${fakeHex(16, 170 + g)}`);
    lines.push(`keyblob_${hex} = ${fakeHex(32, 200 + g)}`);
  }
  // Extra console/misc keys bringing total past 180 lines
  for (let k = 0; k < 20; k += 1) {
    lines.push(`misc_unused_key_${k} = ${fakeHex(16, 220 + k)}`);
  }

  const res = compactProdKeysText(lines.join('\n'));
  assert.equal(res.compacted, true);
  assert.ok(res.inputKeyCount >= 180);
  assert.equal(res.rootKeyCount, 9);
  assert.equal(res.highestMasterKeyGen, 0x16);
  assert.equal(res.derivedGenerationsEstimate, 23);
  assert.deepEqual(res.rootKeyNames, [...LIBHAC_DERIVATION_SOURCES, 'master_key_16']);

  // Verify compactedText contains only the 9 kept entries and drops master_key_00..15, header_key, titlekek_*, etc.
  const outLines = res.compactedText.trim().split('\n');
  assert.equal(outLines.length, 9);
  assert.ok(!res.compactedText.includes('master_key_00'));
  assert.ok(!res.compactedText.includes('master_key_15'));
  assert.ok(!res.compactedText.includes('titlekek_00'));
  assert.ok(!res.compactedText.includes('misc_unused_key_0'));
  assert.ok(res.compactedText.includes('master_key_16 ='));
});

test('compactProdKeysText keeps master_key_17+ and xci_header_key alongside the 9 roots', () => {
  const lines = [
    ...LIBHAC_DERIVATION_SOURCES.map((name, i) => `${name} = ${fakeHex(name === 'header_key_source' ? 32 : 16, i + 1)}`),
    `master_key_00 = ${fakeHex(16, 30)}`,
    `master_key_16 = ${fakeHex(16, 31)}`,
    `master_key_17 = ${fakeHex(16, 32)}`,
    `xci_header_key = ${fakeHex(16, 33)}`,
    `bis_key_00 = ${fakeHex(32, 34)}`,
  ];

  const res = compactProdKeysText(lines.join('\n'));
  assert.equal(res.compacted, true);
  assert.equal(res.rootKeyCount, 11);
  assert.equal(res.highestMasterKeyGen, 0x17);
  assert.equal(res.derivedGenerationsEstimate, 24);
  assert.deepEqual(res.rootKeyNames, [
    ...LIBHAC_DERIVATION_SOURCES,
    'master_key_16',
    'master_key_17',
    'xci_header_key',
  ]);
});

test('compactProdKeysText preserves eticket_rsa_keypair (or extended kek fallback) for personalized tickets', () => {
  const withKeypair = [
    ...LIBHAC_DERIVATION_SOURCES.map((name, i) => `${name} = ${fakeHex(name === 'header_key_source' ? 32 : 16, i + 1)}`),
    `master_key_16 = ${fakeHex(16, 40)}`,
    `eticket_rsa_keypair = ${fakeHex(528, 41)}`,
    `eticket_extended_kek = ${fakeHex(576, 42)}`,
    `eticket_rsa_kek = ${fakeHex(16, 43)}`,
  ].join('\n');

  const resKp = compactProdKeysText(withKeypair);
  assert.equal(resKp.compacted, true);
  assert.ok(resKp.rootKeyNames.includes('eticket_rsa_keypair'));
  assert.ok(!resKp.rootKeyNames.includes('eticket_extended_kek'));

  const withExtKek = [
    ...LIBHAC_DERIVATION_SOURCES.map((name, i) => `${name} = ${fakeHex(name === 'header_key_source' ? 32 : 16, i + 1)}`),
    `master_key_16 = ${fakeHex(16, 40)}`,
    `eticket_extended_kek = ${fakeHex(576, 42)}`,
    `eticket_rsa_kek = ${fakeHex(16, 43)}`,
  ].join('\n');

  const resExt = compactProdKeysText(withExtKek);
  assert.equal(resExt.compacted, true);
  assert.ok(resExt.rootKeyNames.includes('eticket_extended_kek'));
  assert.ok(resExt.rootKeyNames.includes('eticket_rsa_kek'));
});

test('KeyVault merges multiple console prod.keys dumps, keeping all unique eticket_rsa_keypairs and highest master_key', async () => {
  const vault = new KeyVault();
  await vault.init();

  const makeConsoleDump = (maxGen, seed) => [
    ...LIBHAC_DERIVATION_SOURCES.map((name, i) => `${name} = ${fakeHex(name === 'header_key_source' ? 32 : 16, i + 1)}`),
    `master_key_${maxGen.toString(16).padStart(2, '0')} = ${fakeHex(16, 100 + maxGen)}`,
    `eticket_rsa_keypair = ${fakeHex(528, seed)}`,
  ].join('\n');

  const r1 = await vault.saveProdKeys('switch_v1.keys', makeConsoleDump(0x10, 11));
  assert.equal(r1.consoleKeypairCount, 1);
  assert.equal(r1.addedConsoleKeypairs, 1);
  assert.equal(r1.highestMasterKeyGen, 0x10);

  const r2 = await vault.saveProdKeys('switch_oled.keys', makeConsoleDump(0x16, 22));
  assert.equal(r2.consoleKeypairCount, 2);
  assert.equal(r2.addedConsoleKeypairs, 1);
  assert.equal(r2.highestMasterKeyGen, 0x16);

  const r3 = await vault.saveProdKeys('switch_lite.keys', makeConsoleDump(0x12, 33));
  assert.equal(r3.consoleKeypairCount, 3);
  assert.equal(r3.addedConsoleKeypairs, 1);
  assert.equal(r3.highestMasterKeyGen, 0x16);

  // Duplicate console dump deduplicates cleanly
  const rDup = await vault.saveProdKeys('switch_v1_copy.keys', makeConsoleDump(0x10, 11));
  assert.equal(rDup.consoleKeypairCount, 3);
  assert.equal(rDup.addedConsoleKeypairs, 0);

  const r4 = await vault.saveProdKeys('switch_4.keys', makeConsoleDump(0x14, 44));
  assert.equal(r4.consoleKeypairCount, 4);
  assert.equal(r4.addedConsoleKeypairs, 1);
  assert.ok(r4.compactedText.includes('eticket_rsa_keypair ='));
  assert.ok(r4.compactedText.includes('eticket_rsa_keypair_01 ='));
  assert.ok(r4.compactedText.includes('eticket_rsa_keypair_02 ='));
  assert.ok(r4.compactedText.includes('eticket_rsa_keypair_03 ='));

  const hydrated = await vault.loadHydrated();
  assert.equal(hydrated.summary.consoleKeypairCount, 4);
  assert.equal(hydrated.summary.highestMasterKeyGen, 0x16);
  assert.equal(hydrated.summary.prodKeysFileNames.length, 5);
});

test('compactProdKeysText preserves explicit keys for stripped/partial keyfiles missing derivation sources', () => {
  const raw = [
    `header_key = ${fakeHex(32, 1)}`,
    `master_key_00 = ${fakeHex(16, 2)}`,
    `master_key_05 = ${fakeHex(16, 3)}`,
    `titlekek_00 = ${fakeHex(16, 4)}`,
    `key_area_key_application_00 = ${fakeHex(16, 5)}`,
    `key_area_key_application_05 = ${fakeHex(16, 6)}`,
    `xci_header_key = ${fakeHex(16, 7)}`,
    `unused_noise_key = ${fakeHex(16, 8)}`,
  ].join('\n');

  const res = compactProdKeysText(raw);
  assert.equal(res.compacted, false);
  assert.equal(res.rootKeyCount, 7);
  assert.equal(res.highestMasterKeyGen, 5);
  assert.equal(res.derivedGenerationsEstimate, 6);
  assert.ok(res.rootKeyNames.includes('header_key'));
  assert.ok(res.rootKeyNames.includes('master_key_00'));
  assert.ok(res.rootKeyNames.includes('master_key_05'));
  assert.ok(res.rootKeyNames.includes('titlekek_00'));
  assert.ok(res.rootKeyNames.includes('key_area_key_application_00'));
  assert.ok(res.rootKeyNames.includes('key_area_key_application_05'));
  assert.ok(res.rootKeyNames.includes('xci_header_key'));
  assert.ok(!res.rootKeyNames.includes('unused_noise_key'));
});

test('parseTitleKeysText parses, normalizes, and deduplicates rights_id = title_key lines', () => {
  const ridA = fakeHex(16, 10);
  const ridB = fakeHex(16, 11);
  const keyA1 = fakeHex(16, 12);
  const keyA2 = fakeHex(16, 13);
  const keyB = fakeHex(16, 14);

  const raw = [
    '# title.keys',
    `${ridA.toUpperCase()} = ${keyA1.toUpperCase()} # comment`,
    `${ridB} = ${keyB}`,
    `${ridA} = ${keyA2}`,
    'not_a_rights_id = deadbeef',
  ].join('\n');

  const parsed = parseTitleKeysText(raw);
  assert.equal(parsed.size, 2);
  assert.equal(parsed.get(ridA), keyA2);
  assert.equal(parsed.get(ridB), keyB);
  assert.equal(isLikelyTitleKeysText(`${ridA} = ${keyA2}\n`), true);
  assert.equal(isLikelyTitleKeysText(`header_key = ${fakeHex(32, 1)}\n`), false);
});

test('KeyVault persists compacted prod.keys, incremental title.keys, and firmware via memory fallback', async () => {
  const vault = new KeyVault();
  await vault.init();

  const prodText = [
    ...LIBHAC_DERIVATION_SOURCES.map((name, i) => `${name} = ${fakeHex(name === 'header_key_source' ? 32 : 16, i + 40)}`),
    `master_key_00 = ${fakeHex(16, 60)}`,
    `master_key_0a = ${fakeHex(16, 61)}`,
    `titlekek_00 = ${fakeHex(16, 62)}`,
  ].join('\n');

  const prodRes = await vault.saveProdKeys('prod.keys', prodText);
  assert.equal(prodRes.rootKeyCount, 9);
  assert.equal(prodRes.highestMasterKeyGen, 0x0a);

  const rid1 = fakeHex(16, 70);
  const rid2 = fakeHex(16, 71);
  const tk1 = await vault.saveTitleKeys('title.keys', `${rid1} = ${fakeHex(16, 72)}\n`);
  assert.equal(tk1.addedCount, 1);
  assert.equal(tk1.totalCount, 1);

  const tk2 = await vault.saveTitleKeys(
    'more.keys',
    `${rid1} = ${fakeHex(16, 73)}\n${rid2} = ${fakeHex(16, 74)}\n`,
  );
  assert.equal(tk2.addedCount, 2);
  assert.equal(tk2.totalCount, 2);

  const fwPayload = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 1, 2, 3, 4]);
  await vault.saveFirmware('Firmware.23.6.0.zip', new Blob([fwPayload]), {
    displayTitle: 'NintendoSDK Firmware for NX 23.6.0-1.0',
    displayVersion: '23.6.0',
  });

  const hydrated = await vault.loadHydrated();
  assert.equal(hydrated.summary.keysPersisted, true);
  assert.equal(hydrated.summary.rootKeyCount, 9);
  assert.equal(hydrated.summary.highestMasterKeyGen, 0x0a);
  assert.equal(hydrated.summary.titleKeyCount, 2);
  assert.equal(hydrated.summary.firmwarePersisted, true);
  assert.equal(hydrated.summary.firmwareFileName, 'Firmware.23.6.0.zip');
  assert.equal(hydrated.summary.firmwareDisplayTitle, 'NintendoSDK Firmware for NX 23.6.0-1.0');
  assert.equal(hydrated.summary.firmwareDisplayVersion, '23.6.0');
  assert.equal(hydrated.summary.firmwareByteLength, fwPayload.byteLength);
  assert.deepEqual(new Uint8Array(await hydrated.firmware.arrayBuffer()), fwPayload);
  assert.equal(hydrated.prodKeysText, prodRes.compactedText);
  assert.equal(parseTitleKeysText(hydrated.titleKeysText).size, 2);
  assert.equal(parseTitleKeysText(hydrated.titleKeysText).get(rid1), fakeHex(16, 73));

  await vault.updateFirmwareMetadata('NintendoSDK Firmware for NX 23.6.1-1.0', '23.6.1');
  const updated = await vault.loadHydrated();
  assert.equal(updated.summary.firmwareDisplayTitle, 'NintendoSDK Firmware for NX 23.6.1-1.0');
  assert.equal(updated.summary.firmwareDisplayVersion, '23.6.1');

  // Verify summary never leaks raw hex values in rootKeyNames
  for (const name of hydrated.summary.rootKeyNames) {
    assert.ok(!/^[0-9a-f]{32,}$/i.test(name));
  }

  await vault.clearKeys();
  const afterClearKeys = await vault.loadHydrated();
  assert.equal(afterClearKeys.summary.keysPersisted, false);
  assert.equal(afterClearKeys.summary.titleKeyCount, 0);
  assert.equal(afterClearKeys.summary.firmwarePersisted, true);

  await vault.clearFirmware();
  const afterClearFw = await vault.loadHydrated();
  assert.equal(afterClearFw.summary.firmwarePersisted, false);
  assert.equal(afterClearFw.summary.firmwareDisplayTitle, null);
  assert.equal(afterClearFw.summary.firmwareDisplayVersion, null);
  assert.equal(afterClearFw.firmware, null);
});
