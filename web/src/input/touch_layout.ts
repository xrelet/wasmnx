// Where the player moved the on-screen controls. Offsets from the standard position are
// fractions of the control area, so a layout still fits when the screen size changes.
// Portrait and landscape have separate layouts.

export const TOUCH_GROUPS = [
  'left-shoulders',
  'right-shoulders',
  'left-stick',
  'dpad',
  'face',
  'right-stick',
  'system',
] as const;
export type TouchGroup = (typeof TOUCH_GROUPS)[number];

export type TouchOrientation = 'portrait' | 'landscape';

export interface TouchOffset {
  readonly x: number;
  readonly y: number;
}

export type TouchLayout = Readonly<Partial<Record<TouchGroup, TouchOffset>>>;
export type TouchLayouts = Readonly<Record<TouchOrientation, TouchLayout>>;

export interface Box {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

type LayoutStorage = Pick<Storage, 'getItem' | 'setItem'>;

const STORAGE_KEY = 'wasmnx.touchLayout';

function isFraction(value: unknown): value is number {
  return typeof value === 'number' && Math.abs(value) <= 1;
}

function parseLayout(value: unknown): TouchLayout {
  const layout: Partial<Record<TouchGroup, TouchOffset>> = {};
  if (typeof value !== 'object' || value === null) return layout;
  for (const group of TOUCH_GROUPS) {
    const offset = (value as Record<string, Partial<TouchOffset> | null | undefined>)[group];
    if (isFraction(offset?.x) && isFraction(offset?.y)) layout[group] = { x: offset.x, y: offset.y };
  }
  return layout;
}

export function loadTouchLayouts(storage: LayoutStorage | null): TouchLayouts {
  try {
    const saved: unknown = JSON.parse(storage?.getItem(STORAGE_KEY) ?? '{}');
    const layouts = (saved ?? {}) as Partial<Record<TouchOrientation, unknown>>;
    return { portrait: parseLayout(layouts.portrait), landscape: parseLayout(layouts.landscape) };
  } catch {
    return { portrait: {}, landscape: {} };
  }
}

export function saveTouchLayouts(storage: LayoutStorage | null, layouts: TouchLayouts): void {
  try {
    storage?.setItem(STORAGE_KEY, JSON.stringify(layouts));
  } catch {
    // Storage is optional.
  }
}

/** Keeps a control, given its standard position, inside an area. Offsets are in pixels. */
export function clampTouchOffset(offset: TouchOffset, box: Box, areaWidth: number, areaHeight: number): TouchOffset {
  const clamp = (value: number, start: number, size: number, area: number): number =>
    Math.max(-start, Math.min(value, area - size - start));
  return {
    x: clamp(offset.x, box.left, box.width, areaWidth),
    y: clamp(offset.y, box.top, box.height, areaHeight),
  };
}
