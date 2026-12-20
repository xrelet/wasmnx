import assert from 'node:assert/strict';
import test from 'node:test';

import {
  SYSTEM_SETTINGS_STORAGE_KEY,
  SystemSettingsStore,
  computeTimezoneOffsetSeconds,
  inferSwitchRegion,
  mapBrowserLocaleToSwitchLanguage,
} from '../src/runtime/system_settings.ts';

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

    store.destroy();
    reloaded.destroy();
  } finally {
    globalThis.window = prevWindow;
  }
});
