// The tour points out where things are. Someone who already took it only sees steps added since:
// give a new step a new id and it is shown once to everyone.
export type TourSection = 'library' | 'controls' | 'settings' | 'about';

export interface TourStep {
  readonly id: string;
  readonly title: string;
  readonly text: string;
  readonly section: TourSection;
  /** Selectors for the element to highlight. The first one on the page is used. */
  readonly targets: readonly string[];
}

export const TOUR_STEPS: readonly TourStep[] = [
  {
    id: 'console-mode',
    title: 'Docked or Handheld',
    text: 'Click here to switch between TV and handheld mode, even in the middle of a game. The same switch is in Controls.',
    section: 'library',
    targets: ['#status-opmode'],
  },
  {
    id: 'controls',
    title: 'Set Up Your Controller',
    text: 'Pick a keyboard, gamepad, or Joy-Con here, choose which controller games see, and test your buttons. Mappings are further down.',
    section: 'controls',
    targets: ['.ctl-sources'],
  },
  {
    id: 'tabs-in-game',
    title: 'Settings While You Play',
    text: 'This button opens the same pages on top of a running game. The game gets no input until you close them.',
    section: 'library',
    targets: ['#btn-topbar-settings'],
  },
  {
    id: 'game-settings',
    title: 'Settings for One Game',
    text: 'The gear on a game sets its own CPU cores, console mode, and controls.',
    section: 'library',
    targets: ['.sys-vgc-gear'],
  },
  {
    id: 'local-wireless',
    title: 'Play Local Wireless Online',
    text: 'Friends can join your local wireless games from their own browsers. Enable experimental options at the bottom of About, then turn on Local Wireless Play.',
    section: 'about',
    targets: ['#btn-enable-experimental', '#sysnav-experimental'],
  },
];

const STORAGE_KEY = 'wasmnx.tour';

type TourStorage = Pick<Storage, 'getItem' | 'setItem'>;

function readSeen(storage: TourStorage | null): Set<string> {
  try {
    const saved: unknown = JSON.parse(storage?.getItem(STORAGE_KEY) ?? '[]');
    return new Set(Array.isArray(saved) ? saved.filter((id) => typeof id === 'string') : []);
  } catch {
    return new Set();
  }
}

export function unseenTourSteps(
  storage: TourStorage | null,
  steps: readonly TourStep[] = TOUR_STEPS,
): readonly TourStep[] {
  const seen = readSeen(storage);
  return steps.filter((step) => !seen.has(step.id));
}

export function markTourSeen(
  storage: TourStorage | null,
  steps: readonly TourStep[] = TOUR_STEPS,
): void {
  try {
    storage?.setItem(STORAGE_KEY, JSON.stringify(steps.map((step) => step.id)));
  } catch {
    // Storage is optional.
  }
}
