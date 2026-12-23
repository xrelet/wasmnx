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

export interface CompatDb {
  lookupTitleCompat(titleId: string | null | undefined): CompatEntry | null;
  isWebgl2Compatible(titleId: string | null | undefined): boolean;
  lookupCompatBadge(titleId: string | null | undefined): CompatBadge | null;
}

export function createCompatDb(
  list: Readonly<Record<CompatStatus, readonly string[]>>,
  webgl2List: readonly string[],
): CompatDb {
  const webgl2Ids = new Set(webgl2List.map(normalizeTitleId));
  const statusById = new Map<string, CompatStatus>();
  for (const status of Object.keys(list) as CompatStatus[]) {
    for (const tid of list[status]) {
      statusById.set(normalizeTitleId(tid), status);
    }
  }

  const lookupTitleCompat: CompatDb['lookupTitleCompat'] = (titleId) => {
    if (!titleId) return null;
    const status = statusById.get(normalizeTitleId(titleId));
    return status ? COMPAT_META[status] : null;
  };
  const isWebgl2Compatible: CompatDb['isWebgl2Compatible'] = (titleId) =>
    Boolean(titleId) && webgl2Ids.has(normalizeTitleId(titleId as string));
  const lookupCompatBadge: CompatDb['lookupCompatBadge'] = (titleId) => {
    const status = lookupTitleCompat(titleId)?.status ?? null;
    if (status === 'glitches' || status === 'broken') return status;
    return isWebgl2Compatible(titleId) ? 'webgl2' : status;
  };
  return { lookupTitleCompat, isWebgl2Compatible, lookupCompatBadge };
}

export const { lookupTitleCompat, isWebgl2Compatible, lookupCompatBadge } = createCompatDb(
  COMPAT_LIST,
  WEBGL2_COMPAT_LIST,
);
