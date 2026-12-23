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
export type AstcRecompressionSetting = 'bc7' | 'bc3' | 'off';

export const DEFAULT_ACCOUNT_UID_HEX = '01000000000000005741534D4E580001';
export const DEFAULT_ACCOUNT_ICON_ID = 1;
export const DEFAULT_ACCOUNT_BG_COLOR_ID = 0x1000002f; // Switch AvatarImage Royal Blue (#0051BD)
export const SWITCH_BG_COLOR_ID_MIN = 0x10000001;
export const SWITCH_BG_COLOR_ID_MAX = 0x10000048;
export const MAX_USER_ACCOUNTS = 8;
export const INITIAL_LAUNCH_COMPLETED_FLAGS = 0x00010101;

export interface AccountColorOption {
  id: number;
  name: string;
  hex: string;
}

// Canonical Nintendo Switch AvatarImage (010000000000080A:/bg/table.bin) 72 background colors.
const SWITCH_BG_COLOR_HEX: readonly string[] = [
  '#FFCCCC', '#FF9999', '#FF6969', '#FF0000', '#C80A0A', '#6F1010',
  '#FFE3CC', '#FFC399', '#FFB066', '#FF8400', '#C17F3A', '#6E4722',
  '#FFFF99', '#FFFF00', '#FFE600', '#FFB600', '#BFA645', '#7E6C0F',
  '#F0FF99', '#E6FF31', '#D3F025', '#C6D600', '#A1B026', '#67730F',
  '#D4F9C7', '#B4F49C', '#86E66C', '#34D70D', '#4FA31D', '#247519',
  '#BFEFE1', '#91E3CE', '#65E6C3', '#00DBA1', '#2EAC8B', '#0F7358',
  '#C0E4F0', '#91DCF2', '#5ED6EB', '#13BEED', '#3496C1', '#165E72',
  '#AED5F7', '#80BDFF', '#479BFF', '#314FFF', '#0051BD', '#1C3D68',
  '#E4CCFF', '#D2A8FF', '#B66BFF', '#8C19FF', '#711DBD', '#451278',
  '#FFCCF9', '#FFA6E4', '#FF73D4', '#FF19DF', '#BF0ABC', '#691579',
  '#F5F5F5', '#D9D9D9', '#B3B3B3', '#808080', '#474B55', '#282828',
  '#EBF0F7', '#C3CAD9', '#99A0B3', '#666C80', '#3C4459', '#131D45',
] as const;

export const ACCOUNT_BG_PALETTE: readonly AccountColorOption[] = [
  { id: 0x10000005, name: 'Switch Red', hex: '#C80A0A' },
  { id: 0x1000002a, name: 'Horizon Teal', hex: '#165E72' },
  { id: 0x1000002f, name: 'Cobalt Blue', hex: '#0051BD' },
  { id: 0x1000001e, name: 'Forest Green', hex: '#247519' },
  { id: 0x10000035, name: 'Amethyst', hex: '#711DBD' },
  { id: 0x1000000a, name: 'Burnt Orange', hex: '#FF8400' },
  { id: 0x1000003b, name: 'Berry', hex: '#BF0ABC' },
  { id: 0x10000041, name: 'Slate', hex: '#474B55' },
] as const;

export function normalizeAccountBgColorId(raw: unknown, fallbackIndex = 2): number {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const intVal = Math.trunc(raw);
    if (intVal >= SWITCH_BG_COLOR_ID_MIN && intVal <= SWITCH_BG_COLOR_ID_MAX) {
      return intVal;
    }
    if (intVal >= 0 && intVal < ACCOUNT_BG_PALETTE.length) {
      return ACCOUNT_BG_PALETTE[intVal]!.id;
    }
    return ACCOUNT_BG_PALETTE[Math.abs(intVal) % ACCOUNT_BG_PALETTE.length]!.id;
  }
  return ACCOUNT_BG_PALETTE[Math.abs(fallbackIndex) % ACCOUNT_BG_PALETTE.length]!.id;
}

export interface UserAccountProfile {
  uid: string; // 32 uppercase hex chars (16 bytes)
  nickname: string;
  iconId: number;
  bgColorId: number;
  lastEditTimestamp: number;
  avatarJpegBase64?: string;
  userDataBase64?: string;
}

export function normalizeAccountUidHex(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().replace(/^0x/i, '').replace(/-/g, '').toUpperCase();
  if (!/^[0-9A-F]{32}$/.test(cleaned) || /^0+$/.test(cleaned)) {
    return null;
  }
  return cleaned;
}

export function uidHexToBytes(uidHex: string): Uint8Array {
  const norm = normalizeAccountUidHex(uidHex) ?? DEFAULT_ACCOUNT_UID_HEX;
  const out = new Uint8Array(16);
  for (let i = 0; i < 16; i += 1) {
    out[i] = Number.parseInt(norm.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToUidHex(bytes: Uint8Array): string {
  if (bytes.byteLength < 16) return DEFAULT_ACCOUNT_UID_HEX;
  let hex = '';
  for (let i = 0; i < 16; i += 1) {
    hex += bytes[i]!.toString(16).toUpperCase().padStart(2, '0');
  }
  return hex;
}

export function generateSwitchAccountUid(): string {
  const bytes = new Uint8Array(16);
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  // Ensure non-zero high/low 64-bit halves
  bytes[0] = (bytes[0]! | 0x01) & 0xff;
  bytes[8] = (bytes[8]! | 0x01) & 0xff;
  return bytesToUidHex(bytes);
}

/** The picture shown for a user, given their own one as a base64 JPEG if they chose one. */
export function accountPictureUrl(jpegBase64: string | null | undefined): string {
  return jpegBase64 ? `data:image/jpeg;base64,${jpegBase64}` : '/icons/icon-maskable.svg';
}

export function getAccountColorHex(bgColorId: number): string {
  const normalized = normalizeAccountBgColorId(bgColorId);
  const idx = normalized - SWITCH_BG_COLOR_ID_MIN;
  if (idx >= 0 && idx < SWITCH_BG_COLOR_HEX.length) {
    return SWITCH_BG_COLOR_HEX[idx]!;
  }
  return ACCOUNT_BG_PALETTE[2]!.hex;
}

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
  astcRecompression: AstcRecompressionSetting;
  lowEndMode: boolean;
  initialLaunchFlags: number;
  setupWizardCompleted: boolean;
  activeAccountUid: string;
  accounts: UserAccountProfile[];
  /** Saved Miis, packed the way the console stores them (base64). */
  miis: string;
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
  astcRecompression: AstcRecompressionSetting;
  lowEndMode: boolean;
  initialLaunchFlags: number;
  setupWizardCompleted: boolean;
  activeAccountUid: string;
  accounts: readonly UserAccountProfile[];
  miis: string;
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

// Telemetry asks for the offset several times a second, and a formatter is slow to create.
const timezoneFormats = new Map<string, Intl.DateTimeFormat>();

function getTimezoneFormat(timeZone: string): Intl.DateTimeFormat {
  let format = timezoneFormats.get(timeZone);
  if (!format) {
    format = new Intl.DateTimeFormat('en-US', {
      timeZone,
      hour12: false,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    timezoneFormats.set(timeZone, format);
  }
  return format;
}

export function computeTimezoneOffsetSeconds(timezone: string, referenceDate = new Date()): number {
  const cleanTz = timezone.trim();
  if (!cleanTz || cleanTz.toUpperCase() === 'UTC' || cleanTz === 'Etc/UTC') {
    return 0;
  }
  try {
    const parts = getTimezoneFormat(cleanTz).formatToParts(referenceDate);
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

export function createDefaultAccount(nickname = 'WasmNX'): UserAccountProfile {
  return {
    uid: DEFAULT_ACCOUNT_UID_HEX,
    nickname,
    iconId: DEFAULT_ACCOUNT_ICON_ID,
    bgColorId: DEFAULT_ACCOUNT_BG_COLOR_ID,
    lastEditTimestamp: Math.floor(Date.now() / 1000),
  };
}

// 100 Miis of 68 bytes.
const MAX_MII_BASE64_LENGTH = 9068;

export function createDefaultStoredSettings(): StoredSystemSettings {
  const defaultAccount = createDefaultAccount('WasmNX');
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
    astcRecompression: 'bc7',
    lowEndMode: false,
    initialLaunchFlags: INITIAL_LAUNCH_COMPLETED_FLAGS,
    setupWizardCompleted: false,
    activeAccountUid: defaultAccount.uid,
    accounts: [defaultAccount],
    miis: '',
  };
}

function sanitizeNickname(value: unknown, fallback = 'WasmNX'): string {
  if (typeof value !== 'string') return fallback;
  const trimmed = value.replace(/[\r\n\0]/g, '').trim().slice(0, 32);
  return trimmed.length > 0 ? trimmed : fallback;
}

function sanitizeAccountList(
  raw: unknown,
  fallbackNickname: string,
  allowEmpty: boolean,
): UserAccountProfile[] {
  const seen = new Set<string>();
  const out: UserAccountProfile[] = [];
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (out.length >= MAX_USER_ACCOUNTS) break;
      if (!item || typeof item !== 'object') continue;
      const obj = item as Record<string, unknown>;
      const uid = normalizeAccountUidHex(obj.uid);
      if (!uid || seen.has(uid)) continue;
      seen.add(uid);
      const bgRaw = normalizeAccountBgColorId(obj.bgColorId, out.length + 2);
      const iconRaw =
        typeof obj.iconId === 'number' && Number.isInteger(obj.iconId) && obj.iconId >= 0
          ? obj.iconId
          : DEFAULT_ACCOUNT_ICON_ID;
      const ts =
        typeof obj.lastEditTimestamp === 'number' && Number.isFinite(obj.lastEditTimestamp)
          ? Math.max(0, Math.trunc(obj.lastEditTimestamp))
          : Math.floor(Date.now() / 1000);
      const avatarJpegBase64 =
        typeof obj.avatarJpegBase64 === 'string' &&
        obj.avatarJpegBase64.length > 0 &&
        obj.avatarJpegBase64.length <= 512 * 1024
          ? obj.avatarJpegBase64
          : undefined;
      const userDataBase64 =
        typeof obj.userDataBase64 === 'string' &&
        obj.userDataBase64.length > 0 &&
        obj.userDataBase64.length <= 512
          ? obj.userDataBase64
          : undefined;
      out.push({
        uid,
        nickname: sanitizeNickname(obj.nickname, `Player ${out.length + 1}`),
        iconId: iconRaw,
        bgColorId: bgRaw,
        lastEditTimestamp: ts,
        ...(avatarJpegBase64 ? { avatarJpegBase64 } : {}),
        ...(userDataBase64 ? { userDataBase64 } : {}),
      });
    }
  }
  if (out.length === 0 && !allowEmpty) {
    out.push(createDefaultAccount(fallbackNickname));
  }
  return out;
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

  const nickname = sanitizeNickname(obj.nickname);
  const rawInitialLaunchFlags =
    typeof obj.initialLaunchFlags === 'number' && Number.isFinite(obj.initialLaunchFlags)
      ? obj.initialLaunchFlags >>> 0
      : def.initialLaunchFlags;
  const allowEmptyAccounts = Array.isArray(obj.accounts);
  const accounts = sanitizeAccountList(obj.accounts, nickname, allowEmptyAccounts);
  // 0 user profiles always enforces Nintendo Switch Initial Setup (starter via qlaunch).
  const initialLaunchFlags = accounts.length === 0 ? 0 : rawInitialLaunchFlags;
  const candidateActive = normalizeAccountUidHex(obj.activeAccountUid);
  const activeAccountUid =
    candidateActive && accounts.some((a) => a.uid === candidateActive)
      ? candidateActive
      : (accounts[0]?.uid ?? '');

  return {
    languageMode,
    themeMode,
    regionMode,
    nickname,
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
    astcRecompression:
      obj.astcRecompression === 'bc7' ||
      obj.astcRecompression === 'bc3' ||
      obj.astcRecompression === 'off'
        ? obj.astcRecompression
        : def.astcRecompression,
    lowEndMode: typeof obj.lowEndMode === 'boolean' ? obj.lowEndMode : def.lowEndMode,
    initialLaunchFlags,
    setupWizardCompleted:
      typeof obj.setupWizardCompleted === 'boolean'
        ? obj.setupWizardCompleted
        : def.setupWizardCompleted,
    activeAccountUid,
    accounts,
    miis: typeof obj.miis === 'string' && obj.miis.length <= MAX_MII_BASE64_LENGTH ? obj.miis : def.miis,
  };
}

export class SystemSettingsStore {
  #stored: StoredSystemSettings;
  #gameOperationMode: OperationModeSetting | null = null;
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
      stored: {
        ...this.#stored,
        accounts: this.#stored.accounts.map((a) => ({ ...a })),
      },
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
        operationMode: this.#gameOperationMode ?? this.#stored.operationMode,
        astcRecompression: this.#stored.astcRecompression,
        lowEndMode: this.#stored.lowEndMode,
        initialLaunchFlags: this.#stored.initialLaunchFlags,
        setupWizardCompleted: this.#stored.setupWizardCompleted,
        activeAccountUid: this.#stored.activeAccountUid,
        accounts: this.#stored.accounts.map((a) => ({ ...a })),
        miis: this.#stored.miis,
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
      activeUserUid: resolved.activeAccountUid,
      accounts: resolved.accounts.map((a) => ({
        uid: a.uid,
        nickname: a.nickname,
        iconId: a.iconId,
        bgColorId: a.bgColorId,
        lastEditTimestamp: a.lastEditTimestamp,
        avatarJpegBase64: a.avatarJpegBase64 ?? '',
        ...(a.userDataBase64 ? { userDataBase64: a.userDataBase64 } : {}),
      })),
    });
  }

  addAccount(nickname: string, bgColorId?: number): UserAccountProfile | null {
    if (this.#stored.accounts.length >= MAX_USER_ACCOUNTS) {
      return null;
    }
    const cleanNick = sanitizeNickname(
      nickname,
      `Player ${this.#stored.accounts.length + 1}`,
    );
    const colorId = normalizeAccountBgColorId(bgColorId, this.#stored.accounts.length + 2);
    const profile: UserAccountProfile = {
      uid: generateSwitchAccountUid(),
      nickname: cleanNick,
      iconId: DEFAULT_ACCOUNT_ICON_ID,
      bgColorId: colorId,
      lastEditTimestamp: Math.floor(Date.now() / 1000),
    };
    const accounts = [...this.#stored.accounts, profile];
    const activeAccountUid = this.#stored.activeAccountUid || profile.uid;
    this.update({ accounts, activeAccountUid });
    return profile;
  }

  updateAccount(
    uid: string,
    patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
  ): boolean {
    const norm = normalizeAccountUidHex(uid);
    if (!norm) return false;
    let found = false;
    const accounts = this.#stored.accounts.map((acc) => {
      if (acc.uid !== norm) return acc;
      found = true;
      const nextAvatar =
        patch.avatarJpegBase64 !== undefined
          ? patch.avatarJpegBase64 || undefined
          : acc.avatarJpegBase64;
      return {
        ...acc,
        nickname:
          patch.nickname !== undefined ? sanitizeNickname(patch.nickname, acc.nickname) : acc.nickname,
        bgColorId:
          patch.bgColorId !== undefined
            ? normalizeAccountBgColorId(patch.bgColorId, 2)
            : acc.bgColorId,
        iconId:
          patch.iconId !== undefined && Number.isInteger(patch.iconId) && patch.iconId >= 0
            ? patch.iconId
            : acc.iconId,
        ...(nextAvatar ? { avatarJpegBase64: nextAvatar } : {}),
        lastEditTimestamp: Math.floor(Date.now() / 1000),
      };
    });
    if (!found) return false;
    this.update({ accounts });
    return true;
  }

  deleteAccount(uid: string): boolean {
    const norm = normalizeAccountUidHex(uid);
    if (!norm) return false;
    const accounts = this.#stored.accounts.filter((a) => a.uid !== norm);
    if (accounts.length === this.#stored.accounts.length) {
      return false;
    }
    const activeAccountUid =
      this.#stored.activeAccountUid === norm
        ? (accounts[0]?.uid ?? '')
        : this.#stored.activeAccountUid;
    const initialLaunchFlags = accounts.length === 0 ? 0 : this.#stored.initialLaunchFlags;
    this.update({ accounts, activeAccountUid, initialLaunchFlags });
    return true;
  }

  setActiveAccount(uid: string): boolean {
    const norm = normalizeAccountUidHex(uid);
    if (!norm) return false;
    if (!this.#stored.accounts.some((a) => a.uid === norm)) {
      return false;
    }
    if (this.#stored.activeAccountUid === norm) {
      return true;
    }
    this.update({ activeAccountUid: norm });
    return true;
  }

  update(patch: SystemSettingsPatch): SystemSettingsSnapshot {
    const next = sanitizeStoredSettings({ ...this.#stored, ...patch });
    this.#stored = next;
    this.#saveToStorage();
    this.#notify();
    return this.getSnapshot();
  }

  /** Console mode of the running game, or null to use the stored one. */
  setGameOperationMode(mode: OperationModeSetting | null): void {
    if (mode === this.#gameOperationMode) return;
    this.#gameOperationMode = mode;
    this.#notify();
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
    if (
      typeof parsed.initialLaunchFlags === 'number' &&
      Number.isFinite(parsed.initialLaunchFlags) &&
      (parsed.initialLaunchFlags >>> 0) !== before.initialLaunchFlags
    ) {
      next.initialLaunchFlags = parsed.initialLaunchFlags >>> 0;
      changed = true;
    }
    if (Array.isArray(parsed.accounts)) {
      const incoming = sanitizeAccountList(parsed.accounts, next.nickname, true);
      const prevSig = JSON.stringify(before.accounts);
      const nextSig = JSON.stringify(incoming);
      if (prevSig !== nextSig) {
        next.accounts = incoming;
        if (incoming.length === 0) {
          next.initialLaunchFlags = 0;
          next.activeAccountUid = '';
        }
        changed = true;
      }
    }
    if (typeof parsed.miis === 'string' && parsed.miis !== before.miis) {
      next.miis = parsed.miis;
      changed = true;
    }
    const incomingActive = normalizeAccountUidHex(parsed.activeUserUid ?? parsed.activeAccountUid);
    if (
      incomingActive &&
      next.accounts.some((a) => a.uid === incomingActive) &&
      incomingActive !== before.activeAccountUid
    ) {
      next.activeAccountUid = incomingActive;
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
