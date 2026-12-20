/**
 * Authoritative Nintendo Switch System Applet & System Title name mappings
 * for Horizon OS system applets and system data archives.
 */

export interface SystemTitleDescriptor {
  titleId: string;
  programId: bigint;
  name: string;
  shortName: string;
  category: 'system-applet' | 'library-applet' | 'overlay' | 'system-app' | 'web';
  launchable: boolean;
}

export const SYSTEM_TITLE_CATALOG: readonly SystemTitleDescriptor[] = [
  {
    titleId: '0100000000001000',
    programId: 0x0100000000001000n,
    name: 'Home Menu',
    shortName: 'qlaunch',
    category: 'system-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001001',
    programId: 0x0100000000001001n,
    name: 'Authentication',
    shortName: 'auth',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '0100000000001002',
    programId: 0x0100000000001002n,
    name: 'amiibo Settings',
    shortName: 'cabinet',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001003',
    programId: 0x0100000000001003n,
    name: 'Controllers',
    shortName: 'controller',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001004',
    programId: 0x0100000000001004n,
    name: 'Data Erase',
    shortName: 'dataErase',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '0100000000001005',
    programId: 0x0100000000001005n,
    name: 'Error Viewer',
    shortName: 'error',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001006',
    programId: 0x0100000000001006n,
    name: 'Internet Settings',
    shortName: 'netConnect',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001007',
    programId: 0x0100000000001007n,
    name: 'Player Select',
    shortName: 'playerSelect',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001008',
    programId: 0x0100000000001008n,
    name: 'Keyboard (swkbd)',
    shortName: 'swkbd',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001009',
    programId: 0x0100000000001009n,
    name: 'Mii Editor',
    shortName: 'miiEdit',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '010000000000100A',
    programId: 0x010000000000100an,
    name: 'Web Browser',
    shortName: 'web',
    category: 'web',
    launchable: true,
  },
  {
    titleId: '010000000000100B',
    programId: 0x010000000000100bn,
    name: 'Nintendo eShop',
    shortName: 'shop',
    category: 'web',
    launchable: false,
  },
  {
    titleId: '010000000000100C',
    programId: 0x010000000000100cn,
    name: 'Quick Settings',
    shortName: 'overlayDisp',
    category: 'overlay',
    launchable: false,
  },
  {
    titleId: '010000000000100D',
    programId: 0x010000000000100dn,
    name: 'Album',
    shortName: 'photoViewer',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '010000000000100E',
    programId: 0x010000000000100en,
    name: 'System Settings',
    shortName: 'set',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '010000000000100F',
    programId: 0x010000000000100fn,
    name: 'Offline Web',
    shortName: 'offlineWeb',
    category: 'web',
    launchable: true,
  },
  {
    titleId: '0100000000001010',
    programId: 0x0100000000001010n,
    name: 'Login & Share',
    shortName: 'loginShare',
    category: 'web',
    launchable: false,
  },
  {
    titleId: '0100000000001011',
    programId: 0x0100000000001011n,
    name: 'Wi-Fi Web Auth',
    shortName: 'wifiWebAuth',
    category: 'web',
    launchable: false,
  },
  {
    titleId: '0100000000001012',
    programId: 0x0100000000001012n,
    name: 'Initial Setup',
    shortName: 'starter',
    category: 'system-app',
    launchable: true,
  },
  {
    titleId: '0100000000001013',
    programId: 0x0100000000001013n,
    name: 'My Page',
    shortName: 'myPage',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001014',
    programId: 0x0100000000001014n,
    name: 'Play Report',
    shortName: 'playReport',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '0100000000001015',
    programId: 0x0100000000001015n,
    name: 'Maintenance Mode',
    shortName: 'maintenance',
    category: 'system-applet',
    launchable: true,
  },
  {
    titleId: '010000000000101A',
    programId: 0x010000000000101an,
    name: 'Gift',
    shortName: 'gift',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '010000000000101B',
    programId: 0x010000000000101bn,
    name: 'Dummy Shop',
    shortName: 'dummyShop',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '010000000000101C',
    programId: 0x010000000000101cn,
    name: 'User Transfer',
    shortName: 'userMigration',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '010000000000101D',
    programId: 0x010000000000101dn,
    name: 'Encounter',
    shortName: 'encounter',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '0100000000001020',
    programId: 0x0100000000001020n,
    name: 'Story',
    shortName: 'story',
    category: 'library-applet',
    launchable: false,
  },
  {
    titleId: '0100000000001042',
    programId: 0x0100000000001042n,
    name: 'System Web',
    shortName: 'systemWeb',
    category: 'web',
    launchable: true,
  },
  {
    titleId: '0100000000001043',
    programId: 0x0100000000001043n,
    name: 'Open Web',
    shortName: 'openWeb',
    category: 'web',
    launchable: true,
  },
  {
    titleId: '0100000000001048',
    programId: 0x0100000000001048n,
    name: 'GameShare (StreamPlay)',
    shortName: 'splay',
    category: 'library-applet',
    launchable: true,
  },
  {
    titleId: '0100000000001054',
    programId: 0x0100000000001054n,
    name: 'GameShare (StreamPlay)',
    shortName: 'splay',
    category: 'library-applet',
    launchable: false,
  },
] as const;

const SYSTEM_TITLE_BY_ID = new Map<string, SystemTitleDescriptor>(
  SYSTEM_TITLE_CATALOG.map((entry) => [entry.titleId.toUpperCase(), entry]),
);

export function getSystemTitleInfo(titleId: string | bigint): SystemTitleDescriptor | null {
  const key =
    typeof titleId === 'bigint'
      ? titleId.toString(16).toUpperCase().padStart(16, '0')
      : titleId.trim().replace(/^0x/i, '').toUpperCase().padStart(16, '0');
  return SYSTEM_TITLE_BY_ID.get(key) ?? null;
}

export function isWebKitAppletProgramId(programId: bigint): boolean {
  return (
    programId === 0x010000000000100an ||
    programId === 0x010000000000100bn ||
    programId === 0x010000000000100fn ||
    programId === 0x0100000000001010n ||
    programId === 0x0100000000001011n ||
    programId === 0x0100000000001042n ||
    programId === 0x0100000000001043n
  );
}
