import { COMPAT_LIST } from './compat_list.js';

export type CompatStatus = keyof typeof COMPAT_LIST;

export interface CompatEntry {
  readonly status: CompatStatus;
  readonly label: string;
  readonly description: string;
}

const COMPAT_META: Readonly<Record<CompatStatus, CompatEntry>> = {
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

const COMPAT_BY_TITLE_ID = new Map<string, CompatStatus>();
for (const status of Object.keys(COMPAT_LIST) as CompatStatus[]) {
  for (const tid of COMPAT_LIST[status]) {
    COMPAT_BY_TITLE_ID.set(tid.trim().replace(/^0x/i, '').toUpperCase(), status);
  }
}

export function lookupTitleCompat(titleId: string | null | undefined): CompatEntry | null {
  if (!titleId) return null;
  const normalized = titleId.trim().replace(/^0x/i, '').toUpperCase();
  const status = COMPAT_BY_TITLE_ID.get(normalized);
  return status ? COMPAT_META[status] : null;
}
