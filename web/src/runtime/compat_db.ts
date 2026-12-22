import { COMPAT_LIST, WEBGL2_COMPAT_LIST } from './compat_list.js';

export type CompatStatus = keyof typeof COMPAT_LIST;

// What the library badge shows. `webgl2` is a playable title that also runs on the WebGL2 backend.
export type CompatBadge = CompatStatus | 'webgl2';

export interface CompatEntry {
  readonly status: CompatStatus;
  readonly label: string;
  readonly description: string;
}

export const COMPAT_META: Readonly<Record<CompatStatus, CompatEntry>> = {
  playable: {
    status: 'playable',
    label: 'Playable',
    description: 'Playable at full speed with no graphical issues',
  },
  glitches: {
    status: 'glitches',
    label: 'Playable with glitches',
    description: 'Playable with graphical glitches',
  },
  broken: {
    status: 'broken',
    label: 'Broken',
    description: 'Broken or does not reach gameplay',
  },
};

export const COMPAT_BADGES: Readonly<Record<CompatBadge, string>> = {
  webgl2: 'Playable with WebGPU and WebGL2',
  playable: 'Playable with WebGPU',
  glitches: COMPAT_META.glitches.description,
  broken: COMPAT_META.broken.description,
};

function normalizeTitleId(titleId: string): string {
  return titleId.trim().replace(/^0x/i, '').toUpperCase();
}

const WEBGL2_TITLE_IDS = new Set(WEBGL2_COMPAT_LIST.map(normalizeTitleId));

const COMPAT_BY_TITLE_ID = new Map<string, CompatStatus>();
for (const status of Object.keys(COMPAT_LIST) as CompatStatus[]) {
  for (const tid of COMPAT_LIST[status]) {
    COMPAT_BY_TITLE_ID.set(normalizeTitleId(tid), status);
  }
}

export function lookupTitleCompat(titleId: string | null | undefined): CompatEntry | null {
  if (!titleId) return null;
  const status = COMPAT_BY_TITLE_ID.get(normalizeTitleId(titleId));
  return status ? COMPAT_META[status] : null;
}

export function isWebgl2Compatible(titleId: string | null | undefined): boolean {
  return Boolean(titleId) && WEBGL2_TITLE_IDS.has(normalizeTitleId(titleId as string));
}

export function lookupCompatBadge(titleId: string | null | undefined): CompatBadge | null {
  const status = lookupTitleCompat(titleId)?.status ?? null;
  if (status === 'glitches' || status === 'broken') return status;
  return isWebgl2Compatible(titleId) ? 'webgl2' : status;
}
