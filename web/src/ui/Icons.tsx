import type { JSX } from 'preact';

interface IconProps {
  size?: number;
  class?: string;
}

function Svg({
  size = 20,
  class: className,
  children,
}: IconProps & { children: JSX.Element | JSX.Element[] }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      class={className}
    >
      {children}
    </svg>
  );
}

// Switch game card silhouette with notched corner
export function IconOpenFile(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M5 3.5h10.5L19 7v13.5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-17Z"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="round"
      />
      <path d="M12 10.5v6M9 13.5h6" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

// Folder for Virtual Game Cards / Game Library
export function IconFolder(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M3 6.5a1.5 1.5 0 0 1 1.5-1.5h4.8l2 2H19.5A1.5 1.5 0 0 1 21 8.5v9.5a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18V6.5Z"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="round"
      />
    </Svg>
  );
}

// Home button glyph path
export const SWITCH_HOME_ICON_PATH =
  'M531 85l445 379q15 12 15 26q0 26 -35 26h-57q-30 0 -30 30v359q0 29 -29 29h-656q-29 0 -29 -29v-359q0 -30 -30 -30h-57q-34 0 -34 -26q0 -15 14 -26l446 -379q10 -8 19 -8q8 0 18 8zM632 546h-239q-29 0 -29 29v179q0 29 29 29h239q30 0 30 -29v-180q0 -28 -30 -28z';

// Horizon OS solid house silhouette (authentic Nintendo Switch HOME glyph)
export function IconHome({ size = 20, class: className }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="-10 0 1034 1024"
      fill="none"
      aria-hidden="true"
      class={className}
    >
      <path d={SWITCH_HOME_ICON_PATH} fill="currentColor" />
    </svg>
  );
}

// Square Switch-style cover art tile for the Home Menu system entry
export function HomeMenuCoverArt({ class: className }: { class?: string }) {
  return (
    <svg
      viewBox="0 0 256 256"
      fill="none"
      aria-hidden="true"
      class={className}
      style={{ width: '100%', height: '100%', display: 'block' }}
    >
      <rect width="256" height="256" fill="#E60012" />
      <rect
        x="14"
        y="14"
        width="228"
        height="228"
        rx="14"
        stroke="rgba(255, 255, 255, 0.24)"
        stroke-width="2.5"
      />
      <g transform="translate(56.25, 57.25) scale(0.14)">
        <path d={SWITCH_HOME_ICON_PATH} fill="#FFFFFF" />
      </g>
    </svg>
  );
}

// Switch Quick Settings overlay panel glyph
export function IconQuickSettings(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" stroke-width="2" />
      <path d="M14.5 4v16" stroke="currentColor" stroke-width="2" />
      <path d="M17.2 8.5h1.6M17.2 12h1.6M17.2 15.5h1.6" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconPause(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="6" y="4.5" width="4" height="15" rx="0.8" fill="currentColor" />
      <rect x="14" y="4.5" width="4" height="15" rx="0.8" fill="currentColor" />
    </Svg>
  );
}

export function IconPlay(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M6.5 4.5 19.5 12l-13 7.5v-15Z" fill="currentColor" />
    </Svg>
  );
}

export function IconReset(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M4.5 12a7.5 7.5 0 1 1 2.2 5.3"
        stroke="currentColor"
        stroke-width="2.1"
        stroke-linecap="square"
      />
      <path d="M4.5 6.5v5.5H10" stroke="currentColor" stroke-width="2.1" stroke-linecap="square" stroke-linejoin="miter" />
    </Svg>
  );
}

export function IconVolume(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M4 9.5h4l5-4.5v14l-5-4.5H4v-5Z" fill="currentColor" />
      <path d="M16.5 8.5a4.8 4.8 0 0 1 0 7" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <path d="M19 6a8.2 8.2 0 0 1 0 12" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconVolumeMuted(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M4 9.5h4l5-4.5v14l-5-4.5H4v-5Z" fill="currentColor" />
      <path d="m16 9 5 6m0-6-5 6" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconFullscreen(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="square"
      />
    </Svg>
  );
}

export function IconShrinkPicture(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M8 8h8v8H8zM4 5v14M20 5v14" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconMove(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="square"
      />
    </Svg>
  );
}

export function IconExitFullscreen(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="square"
      />
    </Svg>
  );
}

// Horizon OS 8-tooth System Settings gear
export function IconSettings(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        fill-rule="evenodd"
        clip-rule="evenodd"
        d="M10.4 2.5h3.2l.6 2.4c.6.2 1.2.4 1.7.8l2.2-1.2 2.2 2.2-1.2 2.2c.3.5.6 1.1.8 1.7l2.4.6v3.2l-2.4.6c-.2.6-.4 1.2-.8 1.7l1.2 2.2-2.2 2.2-2.2-1.2c-.5.3-1.1.6-1.7.8l-.6 2.4h-3.2l-.6-2.4a7.3 7.3 0 0 1-1.7-.8l-2.2 1.2-2.2-2.2 1.2-2.2a7.3 7.3 0 0 1-.8-1.7l-2.4-.6v-3.2l2.4-.6c.2-.6.4-1.2.8-1.7L3.7 6.7l2.2-2.2 2.2 1.2c.5-.3 1.1-.6 1.7-.8l.6-2.4ZM12 8.7a3.3 3.3 0 1 0 0 6.6 3.3 3.3 0 0 0 0-6.6Z"
        fill="currentColor"
      />
    </Svg>
  );
}

// Keys & Firmware glyph
export function IconKeys(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="8.5" cy="12" r="4" stroke="currentColor" stroke-width="2" />
      <path d="M12.5 12H21M18 12v3M15.5 12v2.5" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

// Save Data microSD / memory card glyph
export function IconSaves(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M5 4h11l3 3v13H5V4Z"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="miter"
      />
      <rect x="8" y="4" width="6" height="5" fill="currentColor" />
      <rect x="8" y="13" width="8" height="7" stroke="currentColor" stroke-width="1.8" />
    </Svg>
  );
}

export function IconSun(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="12" cy="12" r="4" fill="currentColor" />
      <path
        d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M18.7 5.3l-1.8 1.8M7.1 16.9l-1.8 1.8"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="square"
      />
    </Svg>
  );
}

export function IconMoon(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M19.5 14.5A7.8 7.8 0 0 1 9.5 4.5a7.8 7.8 0 1 0 10 10Z"
        fill="currentColor"
      />
    </Svg>
  );
}

// Nintendo Switch Handheld silhouette (matches qlaunch bottom-left icon)
export function IconHandheld(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="2" y="6.5" width="3.5" height="11" rx="1.75" fill="currentColor" />
      <rect x="18.5" y="6.5" width="3.5" height="11" rx="1.75" fill="currentColor" />
      <rect x="6.5" y="6.5" width="11" height="11" rx="0.8" stroke="currentColor" stroke-width="1.8" />
    </Svg>
  );
}

// Nintendo Switch Docked / TV display silhouette
export function IconDocked(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="3" y="4.5" width="18" height="12" rx="1.2" stroke="currentColor" stroke-width="2" />
      <path d="M9 19.5h6M12 16.5v3" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

// Controller / Controls icon
export function IconGamepad(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M6 7.5h12l2 8.5a2.2 2.2 0 0 1-3.8 1.7l-1.8-2.2H9.6l-1.8 2.2A2.2 2.2 0 0 1 4 16l2-8.5Z"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="round"
      />
      <path d="M8.5 10.5v3M7 12h3" stroke="currentColor" stroke-width="1.8" stroke-linecap="square" />
      <circle cx="15.5" cy="11.2" r="0.9" fill="currentColor" />
      <circle cx="17.2" cy="12.8" r="0.9" fill="currentColor" />
    </Svg>
  );
}

export function IconKeyboard(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="2.5" y="6" width="19" height="12" rx="1.5" stroke="currentColor" stroke-width="2" />
      <path d="M6.5 10h.01M10 10h.01M14 10h.01M17.5 10h.01M8 14h8" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconTouch(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M9.5 13V6a1.75 1.75 0 0 1 3.5 0v5l4.2 1a2 2 0 0 1 1.5 2.3L18 20H10.5L6.5 15a1.6 1.6 0 0 1 2.4-2.1L9.5 13Z"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="round"
      />
    </Svg>
  );
}

// Technical Inspector / Diagnostics console icon
export function IconInspector(props: IconProps) {
  return (
    <Svg {...props}>
      <rect x="3" y="4.5" width="18" height="15" rx="1.5" stroke="currentColor" stroke-width="2" />
      <path d="m7 9.5 3 2.5-3 2.5M12 14.5h5" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

// Horizon circular profile avatar silhouette
export function IconUser(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="12" cy="9" r="3.6" fill="currentColor" />
      <path d="M5.5 19.5a6.5 6.5 0 0 1 13 0" fill="currentColor" />
    </Svg>
  );
}

export function IconClose(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="m6 6 12 12M18 6 6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconExport(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M12 4v11m0 0-4-4m4 4 4-4" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <path d="M4.5 16.5v3h15v-3" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconImport(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M12 15V4m0 0-4 4m4-4 4 4" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <path d="M4.5 16.5v3h15v-3" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconFlask(props: IconProps) {
  return (
    <Svg {...props}>
      <path
        d="M9.5 4v5.5L4.8 18a1.7 1.7 0 0 0 1.5 2.5h11.4a1.7 1.7 0 0 0 1.5-2.5L14.5 9.5V4"
        stroke="currentColor"
        stroke-width="2"
        stroke-linejoin="round"
      />
      <path d="M8 4h8M7.5 15h9" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconInfo(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="12" cy="12" r="8.5" stroke="currentColor" stroke-width="2" />
      <circle cx="12" cy="8.2" r="1.15" fill="currentColor" />
      <path d="M12 11.2v5.3" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconExternalLink(props: IconProps) {
  return (
    <Svg {...props}>
      <path d="M14 4.5h5.5V10" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <path d="M19 5 11.5 12.5" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <path d="M16.5 13.5v5h-11v-11h5" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconCheckCircle(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="12" cy="12" r="8.5" stroke="currentColor" stroke-width="2" />
      <path d="m8.2 12.2 2.5 2.5 5.2-5.4" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
    </Svg>
  );
}

export function IconAlertCircle(props: IconProps) {
  return (
    <Svg {...props}>
      <circle cx="12" cy="12" r="8.5" stroke="currentColor" stroke-width="2" />
      <path d="M12 7.5v5.5" stroke="currentColor" stroke-width="2" stroke-linecap="square" />
      <circle cx="12" cy="16" r="1.15" fill="currentColor" />
    </Svg>
  );
}
