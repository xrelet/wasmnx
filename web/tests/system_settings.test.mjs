import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEFAULT_ACCOUNT_BG_COLOR_ID,
  DEFAULT_ACCOUNT_UID_HEX,
  MAX_USER_ACCOUNTS,
  SYSTEM_SETTINGS_STORAGE_KEY,
  SystemSettingsStore,
  computeTimezoneOffsetSeconds,
  getAccountColorHex,
  inferSwitchRegion,
  mapBrowserLocaleToSwitchLanguage,
  normalizeAccountBgColorId,
} from '../src/runtime/system_settings.ts';
import { getSystemTitleInfo, isWebKitAppletProgramId } from '../src/runtime/system_titles.ts';
import { buildWebCommonReturnValue, parseWebAppletInData } from '../src/runtime/web_applet.ts';

test('mapBrowserLocaleToSwitchLanguage maps common BCP-47 tags to Switch codes', () => {
  assert.equal(mapBrowserLocaleToSwitchLanguage('en-US'), 'en-US');
  assert.equal(mapBrowserLocaleToSwitchLanguage('en-GB'), 'en-GB');
  assert.equal(mapBrowserLocaleToSwitchLanguage('en-AU'), 'en-GB');
  assert.equal(mapBrowserLocaleToSwitchLanguage('ja-JP'), 'ja');
  assert.equal(mapBrowserLocaleToSwitchLanguage('fr-FR'), 'fr');
  assert.equal(mapBrowserLocaleToSwitchLanguage('fr-CA'), 'fr-CA');
  assert.equal(mapBrowserLocaleToSwitchLanguage('de-DE'), 'de');
  assert.equal(mapBrowserLocaleToSwitchLanguage('es-ES'), 'es');
  assert.equal(mapBrowserLocaleToSwitchLanguage('es-MX'), 'es-419');
  assert.equal(mapBrowserLocaleToSwitchLanguage('pt-BR'), 'pt-BR');
  assert.equal(mapBrowserLocaleToSwitchLanguage('pt-PT'), 'pt');
  assert.equal(mapBrowserLocaleToSwitchLanguage('zh-CN'), 'zh-Hans');
  assert.equal(mapBrowserLocaleToSwitchLanguage('zh-TW'), 'zh-Hant');
  assert.equal(mapBrowserLocaleToSwitchLanguage('ko-KR'), 'ko');
  assert.equal(mapBrowserLocaleToSwitchLanguage('pl-PL'), 'en-US');
});

test('computeTimezoneOffsetSeconds returns accurate UTC offsets', () => {
  const winterDate = new Date('2026-01-15T12:00:00Z');
  assert.equal(computeTimezoneOffsetSeconds('UTC', winterDate), 0);
  assert.equal(computeTimezoneOffsetSeconds('Asia/Tokyo', winterDate), 9 * 3600);
  assert.equal(computeTimezoneOffsetSeconds('Europe/Warsaw', winterDate), 1 * 3600);
  assert.equal(computeTimezoneOffsetSeconds('America/New_York', winterDate), -5 * 3600);
});

test('inferSwitchRegion maps language and timezone cleanly', () => {
  assert.equal(inferSwitchRegion('ja', 'Asia/Tokyo'), 0);
  assert.equal(inferSwitchRegion('en-US', 'America/New_York'), 1);
  assert.equal(inferSwitchRegion('de', 'Europe/Berlin'), 2);
  assert.equal(inferSwitchRegion('en-GB', 'Australia/Sydney'), 3);
  assert.equal(inferSwitchRegion('ko', 'Asia/Seoul'), 4);
});

test('SystemSettingsStore persists updates and applies guest JSON changes', () => {
  const backing = new Map();
  const prevWindow = globalThis.window;
  globalThis.window = {
    localStorage: {
      getItem: (k) => (backing.has(k) ? backing.get(k) : null),
      setItem: (k, v) => {
        backing.set(k, String(v));
      },
      removeItem: (k) => {
        backing.delete(k);
      },
    },
    matchMedia: () => ({
      matches: true,
      addEventListener: () => {},
      removeEventListener: () => {},
    }),
  };

  try {
    const store = new SystemSettingsStore();
    assert.equal(store.getSnapshot().resolved.colorSetId, 1);
    assert.equal(store.getSnapshot().resolved.skipAccountSelection, true);

    store.update({
      languageMode: 'ja',
      themeMode: 'light',
      nickname: 'TestSwitch',
      timezoneMode: 'Asia/Tokyo',
      rtcMode: 'custom',
      rtcOffsetSeconds: 3600,
      skipAccountSelection: false,
    });
    assert.ok(backing.has(SYSTEM_SETTINGS_STORAGE_KEY));

    const reloaded = new SystemSettingsStore();
    const snap = reloaded.getSnapshot();
    assert.equal(snap.resolved.language, 'ja');
    assert.equal(snap.resolved.colorSetId, 0);
    assert.equal(snap.resolved.nickname, 'TestSwitch');
    assert.equal(snap.resolved.timezone, 'Asia/Tokyo');
    assert.equal(snap.resolved.utcOffsetSeconds, 9 * 3600);
    assert.equal(snap.resolved.rtcOffsetSeconds, 3600);
    assert.equal(snap.resolved.autoTimeCorrection, false);
    assert.equal(snap.resolved.skipAccountSelection, false);

    // Guest System Settings changes theme to Dark, language to German, and re-enables Skip Account Selection
    const changed = reloaded.applyFromGuestJson(
      JSON.stringify({
        language: 'de',
        colorSetId: 1,
        nickname: 'GuestRenamed',
        batteryPercent: false,
        skipAccountSelection: true,
      }),
    );
    assert.equal(changed, true);

    const afterGuest = new SystemSettingsStore().getSnapshot();
    assert.equal(afterGuest.resolved.language, 'de');
    assert.equal(afterGuest.resolved.colorSetId, 1);
    assert.equal(afterGuest.resolved.nickname, 'GuestRenamed');
    assert.equal(afterGuest.resolved.batteryPercent, false);
    assert.equal(afterGuest.resolved.skipAccountSelection, true);

    // Verify operationMode (Docked/Handheld) and lowEndMode persistence + numeric runtime JSON
    const updatedMode = reloaded.update({ operationMode: 'handheld', lowEndMode: true });
    assert.equal(updatedMode.resolved.operationMode, 'handheld');
    assert.equal(updatedMode.resolved.lowEndMode, true);
    const runtimeJson = JSON.parse(reloaded.toRuntimeJson());
    assert.equal(runtimeJson.operationMode, 0);
    const dockedJson = JSON.parse(reloaded.update({ operationMode: 'docked' }) && reloaded.toRuntimeJson());
    assert.equal(dockedJson.operationMode, 1);

    // Verify multi-account creation, rename, switch, delete, and guest JSON sync
    const p2 = reloaded.addAccount('Link', 3);
    assert.ok(p2);
    assert.equal(reloaded.getSnapshot().resolved.accounts.length, 2);
    assert.equal(reloaded.setActiveAccount(p2.uid), true);
    assert.equal(reloaded.getSnapshot().resolved.activeAccountUid, p2.uid);
    assert.equal(reloaded.updateAccount(p2.uid, { nickname: 'Zelda', bgColorId: 5 }), true);
    const rtWithAcc = JSON.parse(reloaded.toRuntimeJson());
    assert.equal(rtWithAcc.activeUserUid, p2.uid);
    assert.equal(rtWithAcc.accounts.length, 2);
    assert.equal(rtWithAcc.accounts[1].nickname, 'Zelda');

    // Guest starter completes initial setup and updates initialLaunchFlags
    reloaded.update({ initialLaunchFlags: 0 });
    assert.equal(reloaded.getSnapshot().resolved.initialLaunchFlags, 0);
    assert.equal(
      reloaded.applyFromGuestJson(
        JSON.stringify({
          initialLaunchFlags: 0x00010101,
          activeUserUid: DEFAULT_ACCOUNT_UID_HEX,
        }),
      ),
      true,
    );
    assert.equal(reloaded.getSnapshot().resolved.initialLaunchFlags, 0x00010101);
    assert.equal(reloaded.getSnapshot().resolved.activeAccountUid, DEFAULT_ACCOUNT_UID_HEX);

    // Miis saved by one program survive a reload and reach the others
    assert.equal(reloaded.applyFromGuestJson(JSON.stringify({ miis: 'AAAA' })), true);
    assert.equal(reloaded.applyFromGuestJson(JSON.stringify({ miis: 'AAAA' })), false);
    assert.equal(JSON.parse(new SystemSettingsStore().toRuntimeJson()).miis, 'AAAA');

    // Fill up to MAX_USER_ACCOUNTS and verify cap + deleting down to 0 enforces Initial Setup
    while (reloaded.getSnapshot().resolved.accounts.length < MAX_USER_ACCOUNTS) {
      assert.ok(reloaded.addAccount('Extra'));
    }
    assert.equal(reloaded.addAccount('Overflow'), null);
    for (const acc of reloaded.getSnapshot().resolved.accounts.slice(1)) {
      assert.equal(reloaded.deleteAccount(acc.uid), true);
    }
    assert.equal(reloaded.getSnapshot().resolved.accounts.length, 1);

    // Avatar JPEG and full 32-bit Switch bgColorId round-trip across runtime JSON and guest JSON sync
    const lastUid = reloaded.getSnapshot().resolved.accounts[0].uid;
    assert.equal(normalizeAccountBgColorId(1), 0x1000002a);
    assert.equal(normalizeAccountBgColorId(0x10000039), 0x10000039);
    assert.equal(getAccountColorHex(DEFAULT_ACCOUNT_BG_COLOR_ID), '#0051BD');
    assert.equal(getAccountColorHex(0x10000039), '#FF73D4');
    assert.equal(
      reloaded.applyFromGuestJson(
        JSON.stringify({
          accounts: [
            {
              uid: lastUid,
              nickname: 'IconUser',
              iconId: 7,
              bgColorId: 0x10000039,
              lastEditTimestamp: 1700000123,
              avatarJpegBase64: '/9j/4AAQSkZJRg==',
            },
          ],
          activeUserUid: lastUid,
        }),
      ),
      true,
    );
    const rtWithAvatar = JSON.parse(reloaded.toRuntimeJson());
    assert.equal(rtWithAvatar.accounts[0].avatarJpegBase64, '/9j/4AAQSkZJRg==');
    assert.equal(rtWithAvatar.accounts[0].bgColorId, 0x10000039);

    // Deleting the last user succeeds and enforces initialLaunchFlags = 0 (OOBE/starter)
    assert.equal(reloaded.deleteAccount(lastUid), true);
    assert.equal(reloaded.getSnapshot().resolved.accounts.length, 0);
    assert.equal(reloaded.getSnapshot().resolved.activeAccountUid, '');
    assert.equal(reloaded.getSnapshot().resolved.initialLaunchFlags, 0);
    // Attempting to mark OOBE complete with 0 users is rejected (still enforced to 0)
    reloaded.update({ initialLaunchFlags: 0x00010101 });
    assert.equal(reloaded.getSnapshot().resolved.initialLaunchFlags, 0);

    store.destroy();
    reloaded.destroy();
  } finally {
    globalThis.window = prevWindow;
  }
});

test('system_titles maps Atmosphere applet IDs and web_applet parses TLV + encodes return value', () => {
  assert.equal(getSystemTitleInfo('0100000000001000')?.name, 'Home Menu');
  assert.equal(getSystemTitleInfo('0100000000001012')?.shortName, 'starter');
  assert.equal(getSystemTitleInfo('0100000000001048')?.shortName, 'splay');
  assert.equal(isWebKitAppletProgramId(0x010000000000100an), true);
  assert.equal(isWebKitAppletProgramId(0x0100000000001003n), false);

  const enc = new TextEncoder();
  const urlBytes = enc.encode('https://switch.example/page\0');
  const cbBytes = enc.encode('https://switch.example/done\0');
  const buf = new Uint8Array(8 + 8 + urlBytes.length + 8 + cbBytes.length);
  const dv = new DataView(buf.buffer);
  dv.setUint16(0, 2, true);
  dv.setUint32(4, 5, true);
  let off = 8;
  dv.setUint16(off, 0x01, true);
  dv.setUint16(off + 2, urlBytes.length, true);
  off += 8;
  buf.set(urlBytes, off);
  off += urlBytes.length;
  dv.setUint16(off, 0x03, true);
  dv.setUint16(off + 2, cbBytes.length, true);
  off += 8;
  buf.set(cbBytes, off);

  const session = parseWebAppletInData(1, 0x010000000000100an, 'Web Browser', 'qlaunch', [
    new Uint8Array(0x20),
    buf,
  ]);
  assert.equal(session.initialUrl, 'https://switch.example/page');
  assert.equal(session.callbackUrl, 'https://switch.example/done');
  assert.equal(session.shimName, 'Web Browser');

  const ret = buildWebCommonReturnValue(3, 'https://switch.example/done');
  assert.equal(ret.byteLength, 0x1010);
  const rdv = new DataView(ret.buffer);
  assert.equal(rdv.getUint32(0, true), 3);
  assert.equal(rdv.getBigUint64(0x1008, true), BigInt('https://switch.example/done'.length));
});
