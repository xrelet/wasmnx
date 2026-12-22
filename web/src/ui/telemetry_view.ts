import { useEffect, useState } from 'preact/hooks';
import type { EmulatorHost, TelemetrySnapshot } from '../runtime/emulator_host';

/**
 * Whether two snapshots look the same outside the inspector. The host reports twice a second, and
 * apart from the counters listed here a running game changes nothing on the page.
 */
export function sameVisibleTelemetry(a: TelemetrySnapshot, b: TelemetrySnapshot): boolean {
  if (
    a.gpu.initialized !== b.gpu.initialized ||
    a.gpu.adapterDescription !== b.gpu.adapterDescription ||
    a.audio.running !== b.audio.running ||
    a.audio.sampleRate !== b.audio.sampleRate ||
    a.hid.gamepadConnected !== b.hid.gamepadConnected
  ) {
    return false;
  }
  for (const key of Object.keys(b) as Array<keyof TelemetrySnapshot>) {
    switch (key) {
      case 'fps':
      case 'activeThreads':
      case 'dev':
      case 'gpu':
      case 'audio':
      case 'hid':
        continue;
      default:
        if (!deepEqual(a[key], b[key])) return false;
    }
  }
  return true;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  if (Array.isArray(a)) {
    const other = b as unknown[];
    return a.length === other.length && a.every((item, i) => deepEqual(item, other[i]));
  }
  // Anything that is not plain data (dates, typed arrays, handles) only equals itself.
  if (Object.getPrototypeOf(a) !== Object.prototype) return false;
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left);
  return (
    keys.length === Object.keys(right).length &&
    keys.every((key) => key in right && deepEqual(left[key], right[key]))
  );
}

/** One value out of the telemetry, rerendering only the calling component and only when it changes. */
export function useTelemetryValue(
  host: EmulatorHost,
  select: (telemetry: TelemetrySnapshot) => number,
): number {
  const [value, setValue] = useState(() => select(host.getTelemetry()));
  useEffect(() => host.subscribeTelemetry((snap) => setValue(select(snap))), [host, select]);
  return value;
}
