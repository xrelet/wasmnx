export const SYSTEM_SETTINGS_STORAGE_KEY = 'wasmnx-system-settings-v1';

export type SwitchLanguageCode =
  | 'ja'
  | 'en-US'
  | 'fr'
  | 'de'
  | 'it'
  | 'es'
  | 'zh-CN'
  | 'ko'
  | 'nl'
  | 'pt'
  | 'ru'
  | 'zh-TW'
  | 'en-GB'
  | 'fr-CA'
  | 'es-419'
  | 'zh-Hans'
  | 'zh-Hant'
  | 'pt-BR';

export interface SwitchLanguageOption {
  code: SwitchLanguageCode;
  label: string;
}

export const SWITCH_LANGUAGES: readonly SwitchLanguageOption[] = [
  { code: 'en-US', label: 'English (US)' },
  { code: 'en-GB', label: 'English (UK)' },
  { code: 'ja', label: 'Japanese' },
  { code: 'fr', label: 'French' },
  { code: 'fr-CA', label: 'French (Canada)' },
  { code: 'de', label: 'German' },
  { code: 'es', label: 'Spanish' },
  { code: 'es-419', label: 'Spanish (Latin America)' },
  { code: 'it', label: 'Italian' },
  { code: 'nl', label: 'Dutch' },
  { code: 'pt', label: 'Portuguese' },
  { code: 'pt-BR', label: 'Portuguese (Brazil)' },
  { code: 'ru', label: 'Russian' },
  { code: 'ko', label: 'Korean' },
  { code: 'zh-Hans', label: 'Chinese (Simplified)' },
  { code: 'zh-Hant', label: 'Chinese (Traditional)' },
] as const;

export interface SwitchRegionOption {
  code: number;
  label: string;
}

export const SWITCH_REGIONS: readonly SwitchRegionOption[] = [
  { code: 0, label: 'Japan' },
  { code: 1, label: 'The Americas' },
  { code: 2, label: 'Europe' },
  { code: 3, label: 'Australia / New Zealand' },
  { code: 4, label: 'Hong Kong / Taiwan / Korea' },
  { code: 5, label: 'Taiwan' },
] as const;

export const COMMON_TIMEZONES: readonly string[] = [
  'UTC',
  'America/New_York',
  'America/Chicago',
  'America/Denver',
  'America/Los_Angeles',
  'America/Sao_Paulo',
  'Europe/London',
  'Europe/Paris',
  'Europe/Berlin',
  'Europe/Warsaw',
  'Europe/Moscow',
  'Asia/Tokyo',
  'Asia/Seoul',
  'Asia/Shanghai',
  'Asia/Taipei',
  'Asia/Singapore',
  'Australia/Sydney',
  'Pacific/Auckland',
] as const;

export type ThemeModeSetting = 'auto' | 'light' | 'dark';
export type RtcModeSetting = 'auto' | 'custom';
export type OperationModeSetting = 'docked' | 'handheld';

export interface StoredSystemSettings {
  languageMode: 'auto' | SwitchLanguageCode;
  themeMode: ThemeModeSetting;
  regionMode: 'auto' | number;
  nickname: string;
  timezoneMode: 'auto' | string;
  rtcMode: RtcModeSetting;
  rtcOffsetSeconds: number;
  batteryPercent: boolean;
  wirelessLan: boolean;
  bluetooth: boolean;
  nfc: boolean;
  autoUpdate: boolean;
  skipAccountSelection: boolean;
  operationMode: OperationModeSetting;
  lowEndMode: boolean;
}

export interface ResolvedSystemSettings {
  language: SwitchLanguageCode;
  colorSetId: 0 | 1;
  regionCode: number;
  nickname: string;
  timezone: string;
  utcOffsetSeconds: number;
  rtcOffsetSeconds: number;
  autoTimeCorrection: boolean;
  batteryPercent: boolean;
  wirelessLan: boolean;
  bluetooth: boolean;
  nfc: boolean;
  autoUpdate: boolean;
  skipAccountSelection: boolean;
  operationMode: OperationModeSetting;
  lowEndMode: boolean;
}

export interface SystemSettingsSnapshot {
  stored: StoredSystemSettings;
  resolved: ResolvedSystemSettings;
  browserDetected: {
    language: SwitchLanguageCode;
    colorSetId: 0 | 1;
    regionCode: number;
    timezone: string;
  };
}

export type SystemSettingsPatch = Partial<StoredSystemSettings>;

const VALID_LANGUAGE_SET = new Set<string>([
  'ja',
  'en-US',
  'fr',
  'de',
  'it',
  'es',
  'zh-CN',
  'ko',
  'nl',
  'pt',
  'ru',
  'zh-TW',
  'en-GB',
  'fr-CA',
  'es-419',
  'zh-Hans',
  'zh-Hant',
  'pt-BR',
]);

export function mapBrowserLocaleToSwitchLanguage(locale: string | undefined | null): SwitchLanguageCode {
  if (!locale) {
    return 'en-US';
  }
  const norm = locale.trim().replace(/_/g, '-');
  const lower = norm.toLowerCase();

  if (lower.startsWith('ja')) return 'ja';
  if (lower.startsWith('ko')) return 'ko';
  if (lower.startsWith('de')) return 'de';
  if (lower.startsWith('it')) return 'it';
  if (lower.startsWith('nl')) return 'nl';
  if (lower.startsWith('ru')) return 'ru';
  if (lower.startsWith('fr')) {
    return lower.includes('-ca') ? 'fr-CA' : 'fr';
  }
  if (lower.startsWith('pt')) {
    return lower.includes('-br') ? 'pt-BR' : 'pt';
  }
  if (lower.startsWith('es')) {
    if (
      lower.includes('-419') ||
      lower.includes('-mx') ||
      lower.includes('-ar') ||
      lower.includes('-co') ||
      lower.includes('-cl') ||
      lower.includes('-pe') ||
      lower.includes('-us')
    ) {
      return 'es-419';
    }
    return 'es';
  }
  if (lower.startsWith('zh')) {
    if (lower.includes('hant') || lower.includes('-tw') || lower.includes('-hk') || lower.includes('-mo')) {
      return 'zh-Hant';
    }
    return 'zh-Hans';
  }
  if (lower.startsWith('en')) {
    if (lower.includes('-gb') || lower.includes('-uk') || lower.includes('-au') || lower.includes('-nz')) {
      return 'en-GB';
    }
    return 'en-US';
  }
  return 'en-US';
}

export function detectBrowserSwitchLanguage(): SwitchLanguageCode {
  if (typeof navigator === 'undefined') {
    return 'en-US';
  }
  const candidates: string[] = [];
  if (Array.isArray(navigator.languages)) {
    for (const lang of navigator.languages) {
      if (typeof lang === 'string' && lang.trim()) {
        candidates.push(lang);
      }
    }
  }
  if (typeof navigator.language === 'string' && navigator.language.trim()) {
    candidates.push(navigator.language);
  }
  for (const cand of candidates) {
    const mapped = mapBrowserLocaleToSwitchLanguage(cand);
    if (mapped !== 'en-US' || cand.toLowerCase().startsWith('en')) {
      return mapped;
    }
  }
  return 'en-US';
}

export function detectBrowserColorSetId(): 0 | 1 {
  try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      return window.matchMedia('(prefers-color-scheme: dark)').matches ? 1 : 0;
    }
  } catch {
    // Ignore matchMedia failures.
  }
  return 1;
}

export function detectBrowserTimezone(): string {
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    if (typeof tz === 'string' && tz.trim().length > 0 && tz.length <= 35) {
      return tz.trim();
    }
  } catch {
    // Ignore Intl errors.
  }
  return 'UTC';
}

export function inferSwitchRegion(language: SwitchLanguageCode, timezone: string): number {
  if (language === 'ja' || timezone === 'Asia/Tokyo') return 0;
  if (timezone.startsWith('Australia/') || timezone.startsWith('Pacific/Auckland')) return 3;
  if (language === 'ko' || language === 'zh-Hant' || language === 'zh-TW' || language === 'zh-Hans' || language === 'zh-CN') {
    return 4;
  }
  if (timezone.startsWith('Europe/')) return 2;
  if (
    language === 'en-GB' ||
    language === 'de' ||
    language === 'fr' ||
    language === 'it' ||
    language === 'es' ||
    language === 'nl' ||
    language === 'pt' ||
    language === 'ru'
  ) {
    return 2;
  }
  return 1;
}

export function computeTimezoneOffsetSeconds(timezone: string, referenceDate = new Date()): number {
  const cleanTz = timezone.trim();
  if (!cleanTz || cleanTz.toUpperCase() === 'UTC' || cleanTz === 'Etc/UTC') {
    return 0;
  }
  try {
    const fmt = new Intl.DateTimeFormat('en-US', {
      timeZone: cleanTz,
      hour12: false,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    const parts = fmt.formatToParts(referenceDate);
    const getNum = (type: string): number => {
      const p = parts.find((item) => item.type === type);
      return p ? Number.parseInt(p.value, 10) : 0;
    };
    const year = getNum('year');
    const month = getNum('month');
    const day = getNum('day');
    let hour = getNum('hour');
    if (hour === 24) hour = 0;
    const minute = getNum('minute');
    const second = getNum('second');
    if (year > 0 && month >= 1 && day >= 1) {
      const asUtcMs = Date.UTC(year, month - 1, day, hour, minute, second);
      const refUtcMs = Date.UTC(
        referenceDate.getUTCFullYear(),
        referenceDate.getUTCMonth(),
        referenceDate.getUTCDate(),
        referenceDate.getUTCHours(),
        referenceDate.getUTCMinutes(),
        referenceDate.getUTCSeconds(),
      );
      return Math.round((asUtcMs - refUtcMs) / 1000);
    }
  } catch {
    // Fallback to host timezone offset if cleanTz matches host timezone, else 0.
  }
  if (cleanTz === detectBrowserTimezone()) {
    return -referenceDate.getTimezoneOffset() * 60;
  }
  return 0;
}

export function createDefaultStoredSettings(): StoredSystemSettings {
  return {
    languageMode: 'auto',
    themeMode: 'auto',
    regionMode: 'auto',
    nickname: 'WasmNX',
    timezoneMode: 'auto',
    rtcMode: 'auto',
    rtcOffsetSeconds: 0,
    batteryPercent: true,
    wirelessLan: true,
    bluetooth: true,
    nfc: true,
    autoUpdate: false,
    skipAccountSelection: true,
    operationMode: 'docked',
    lowEndMode: false,
  };
}

function sanitizeNickname(value: unknown): string {
  if (typeof value !== 'string') return 'WasmNX';
  const trimmed = value.replace(/[\r\n\0]/g, '').trim().slice(0, 32);
  return trimmed.length > 0 ? trimmed : 'WasmNX';
}

function sanitizeStoredSettings(raw: unknown): StoredSystemSettings {
  const def = createDefaultStoredSettings();
  if (!raw || typeof raw !== 'object') {
    return def;
  }
  const obj = raw as Record<string, unknown>;
  const languageMode =
    obj.languageMode === 'auto'
      ? 'auto'
      : typeof obj.languageMode === 'string' && VALID_LANGUAGE_SET.has(obj.languageMode)
        ? (obj.languageMode as SwitchLanguageCode)
        : def.languageMode;
  const themeMode: ThemeModeSetting =
    obj.themeMode === 'auto' || obj.themeMode === 'light' || obj.themeMode === 'dark'
      ? obj.themeMode
      : def.themeMode;
  const regionMode: 'auto' | number =
    obj.regionMode === 'auto'
      ? 'auto'
      : typeof obj.regionMode === 'number' &&
          Number.isInteger(obj.regionMode) &&
          obj.regionMode >= 0 &&
          obj.regionMode <= 5
        ? obj.regionMode
        : def.regionMode;
  const timezoneMode: 'auto' | string =
    obj.timezoneMode === 'auto'
      ? 'auto'
      : typeof obj.timezoneMode === 'string' &&
          obj.timezoneMode.trim().length > 0 &&
          obj.timezoneMode.trim().length <= 35
        ? obj.timezoneMode.trim()
        : def.timezoneMode;
  const rtcMode: RtcModeSetting =
    obj.rtcMode === 'auto' || obj.rtcMode === 'custom' ? obj.rtcMode : def.rtcMode;
  const rtcOffsetSeconds =
    typeof obj.rtcOffsetSeconds === 'number' && Number.isFinite(obj.rtcOffsetSeconds)
      ? Math.trunc(obj.rtcOffsetSeconds)
      : 0;

  return {
    languageMode,
    themeMode,
    regionMode,
    nickname: sanitizeNickname(obj.nickname),
    timezoneMode,
    rtcMode,
    rtcOffsetSeconds: rtcMode === 'auto' ? 0 : rtcOffsetSeconds,
    batteryPercent: typeof obj.batteryPercent === 'boolean' ? obj.batteryPercent : def.batteryPercent,
    wirelessLan: typeof obj.wirelessLan === 'boolean' ? obj.wirelessLan : def.wirelessLan,
    bluetooth: typeof obj.bluetooth === 'boolean' ? obj.bluetooth : def.bluetooth,
    nfc: typeof obj.nfc === 'boolean' ? obj.nfc : def.nfc,
    autoUpdate: typeof obj.autoUpdate === 'boolean' ? obj.autoUpdate : def.autoUpdate,
    skipAccountSelection:
      typeof obj.skipAccountSelection === 'boolean'
        ? obj.skipAccountSelection
        : def.skipAccountSelection,
    operationMode:
      obj.operationMode === 'handheld' || obj.operationMode === 'docked'
        ? obj.operationMode
        : def.operationMode,
    lowEndMode: typeof obj.lowEndMode === 'boolean' ? obj.lowEndMode : def.lowEndMode,
  };
}

export class SystemSettingsStore {
  #stored: StoredSystemSettings;
  #mediaQuery: MediaQueryList | null = null;
  #mediaHandler: (() => void) | null = null;
  #listeners = new Set<(snap: SystemSettingsSnapshot) => void>();

  constructor() {
    this.#stored = this.#loadFromStorage();
    this.#attachColorSchemeListener();
  }

  #loadFromStorage(): StoredSystemSettings {
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        const text = window.localStorage.getItem(SYSTEM_SETTINGS_STORAGE_KEY);
        if (text) {
          return sanitizeStoredSettings(JSON.parse(text));
        }
      }
    } catch {
      // Ignore storage/parse errors.
    }
    return createDefaultStoredSettings();
  }

  #saveToStorage(): void {
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.setItem(SYSTEM_SETTINGS_STORAGE_KEY, JSON.stringify(this.#stored));
      }
    } catch {
      // Ignore storage write errors.
    }
  }

  #attachColorSchemeListener(): void {
    try {
      if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
        const mq = window.matchMedia('(prefers-color-scheme: dark)');
        this.#mediaQuery = mq;
        this.#mediaHandler = () => {
          if (this.#stored.themeMode === 'auto') {
            this.#notify();
          }
        };
        if (typeof mq.addEventListener === 'function') {
          mq.addEventListener('change', this.#mediaHandler);
        }
      }
    } catch {
      // Ignore matchMedia issues.
    }
  }

  #notify(): void {
    const snap = this.getSnapshot();
    for (const cb of this.#listeners) {
      cb(snap);
    }
  }

  subscribe(listener: (snap: SystemSettingsSnapshot) => void): () => void {
    this.#listeners.add(listener);
    listener(this.getSnapshot());
    return () => {
      this.#listeners.delete(listener);
    };
  }

  getSnapshot(): SystemSettingsSnapshot {
    const browserLanguage = detectBrowserSwitchLanguage();
    const browserColorSetId = detectBrowserColorSetId();
    const browserTimezone = detectBrowserTimezone();
    const browserRegion = inferSwitchRegion(browserLanguage, browserTimezone);

    const language: SwitchLanguageCode =
      this.#stored.languageMode === 'auto' ? browserLanguage : this.#stored.languageMode;
    const colorSetId: 0 | 1 =
      this.#stored.themeMode === 'auto'
        ? browserColorSetId
        : this.#stored.themeMode === 'dark'
          ? 1
          : 0;
    const timezone =
      this.#stored.timezoneMode === 'auto' ? browserTimezone : this.#stored.timezoneMode;
    const regionCode =
      this.#stored.regionMode === 'auto'
        ? inferSwitchRegion(language, timezone)
        : this.#stored.regionMode;
    const rtcOffsetSeconds = this.#stored.rtcMode === 'auto' ? 0 : this.#stored.rtcOffsetSeconds;
    const refDate = new Date(Date.now() + rtcOffsetSeconds * 1000);
    const utcOffsetSeconds = computeTimezoneOffsetSeconds(timezone, refDate);

    return {
      stored: { ...this.#stored },
      resolved: {
        language,
        colorSetId,
        regionCode,
        nickname: this.#stored.nickname,
        timezone,
        utcOffsetSeconds,
        rtcOffsetSeconds,
        autoTimeCorrection: this.#stored.rtcMode === 'auto',
        batteryPercent: this.#stored.batteryPercent,
        wirelessLan: this.#stored.wirelessLan,
        bluetooth: this.#stored.bluetooth,
        nfc: this.#stored.nfc,
        autoUpdate: this.#stored.autoUpdate,
        skipAccountSelection: this.#stored.skipAccountSelection,
        operationMode: this.#stored.operationMode,
        lowEndMode: this.#stored.lowEndMode,
      },
      browserDetected: {
        language: browserLanguage,
        colorSetId: browserColorSetId,
        regionCode: browserRegion,
        timezone: browserTimezone,
      },
    };
  }

  toRuntimeJson(): string {
    const resolved = this.getSnapshot().resolved;
    return JSON.stringify({
      ...resolved,
      operationMode: resolved.operationMode === 'docked' ? 1 : 0,
    });
  }

  update(patch: SystemSettingsPatch): SystemSettingsSnapshot {
    const next = sanitizeStoredSettings({ ...this.#stored, ...patch });
    this.#stored = next;
    this.#saveToStorage();
    this.#notify();
    return this.getSnapshot();
  }

  resetToBrowserDefaults(): SystemSettingsSnapshot {
    this.#stored = createDefaultStoredSettings();
    this.#saveToStorage();
    this.#notify();
    return this.getSnapshot();
  }

  applyFromGuestJson(rawJson: string): boolean {
    if (!rawJson) return false;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawJson) as Record<string, unknown>;
    } catch {
      return false;
    }

    const before = this.getSnapshot().resolved;
    const next: StoredSystemSettings = { ...this.#stored };
    let changed = false;

    if (
      typeof parsed.language === 'string' &&
      VALID_LANGUAGE_SET.has(parsed.language) &&
      parsed.language !== before.language
    ) {
      next.languageMode = parsed.language as SwitchLanguageCode;
      changed = true;
    }
    if (
      (parsed.colorSetId === 0 || parsed.colorSetId === 1) &&
      parsed.colorSetId !== before.colorSetId
    ) {
      next.themeMode = parsed.colorSetId === 1 ? 'dark' : 'light';
      changed = true;
    }
    if (
      typeof parsed.regionCode === 'number' &&
      Number.isInteger(parsed.regionCode) &&
      parsed.regionCode >= 0 &&
      parsed.regionCode <= 5 &&
      parsed.regionCode !== before.regionCode
    ) {
      next.regionMode = parsed.regionCode;
      changed = true;
    }
    if (typeof parsed.nickname === 'string') {
      const clean = sanitizeNickname(parsed.nickname);
      if (clean !== before.nickname) {
        next.nickname = clean;
        changed = true;
      }
    }
    if (
      typeof parsed.timezone === 'string' &&
      parsed.timezone.trim().length > 0 &&
      parsed.timezone.trim().length <= 35 &&
      parsed.timezone.trim() !== before.timezone
    ) {
      next.timezoneMode = parsed.timezone.trim();
      changed = true;
    }
    if (typeof parsed.autoTimeCorrection === 'boolean' && parsed.autoTimeCorrection !== before.autoTimeCorrection) {
      next.rtcMode = parsed.autoTimeCorrection ? 'auto' : 'custom';
      if (parsed.autoTimeCorrection) {
        next.rtcOffsetSeconds = 0;
      }
      changed = true;
    }
    if (
      typeof parsed.rtcOffsetSeconds === 'number' &&
      Number.isFinite(parsed.rtcOffsetSeconds) &&
      Math.abs(Math.trunc(parsed.rtcOffsetSeconds) - before.rtcOffsetSeconds) >= 2
    ) {
      next.rtcMode = 'custom';
      next.rtcOffsetSeconds = Math.trunc(parsed.rtcOffsetSeconds);
      changed = true;
    }
    if (typeof parsed.batteryPercent === 'boolean' && parsed.batteryPercent !== before.batteryPercent) {
      next.batteryPercent = parsed.batteryPercent;
      changed = true;
    }
    if (typeof parsed.wirelessLan === 'boolean' && parsed.wirelessLan !== before.wirelessLan) {
      next.wirelessLan = parsed.wirelessLan;
      changed = true;
    }
    if (typeof parsed.bluetooth === 'boolean' && parsed.bluetooth !== before.bluetooth) {
      next.bluetooth = parsed.bluetooth;
      changed = true;
    }
    if (typeof parsed.nfc === 'boolean' && parsed.nfc !== before.nfc) {
      next.nfc = parsed.nfc;
      changed = true;
    }
    if (typeof parsed.autoUpdate === 'boolean' && parsed.autoUpdate !== before.autoUpdate) {
      next.autoUpdate = parsed.autoUpdate;
      changed = true;
    }
    if (
      typeof parsed.skipAccountSelection === 'boolean' &&
      parsed.skipAccountSelection !== before.skipAccountSelection
    ) {
      next.skipAccountSelection = parsed.skipAccountSelection;
      changed = true;
    }

    if (changed) {
      this.#stored = sanitizeStoredSettings(next);
      this.#saveToStorage();
      this.#notify();
    }
    return changed;
  }

  destroy(): void {
    if (this.#mediaQuery && this.#mediaHandler && typeof this.#mediaQuery.removeEventListener === 'function') {
      this.#mediaQuery.removeEventListener('change', this.#mediaHandler);
    }
    this.#mediaQuery = null;
    this.#mediaHandler = null;
    this.#listeners.clear();
  }
}
