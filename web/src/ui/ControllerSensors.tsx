import { useEffect, useRef, useState } from 'preact/hooks';
import type { ControllerSettings } from '../input/controller_settings';
import { hasDeviceMotion } from '../input/device_motion';
import type { HidDriver } from '../input/hid_driver';
import { MotionWord } from '../input/motion';
import type { RumbleTest } from '../input/rumble';

const AXES = ['X', 'Y', 'Z'] as const;

/** CSS transform that turns a flat box the way the controller points. */
function orientationTransform(state: Float32Array): string {
  const d = MotionWord.Direction;
  // CSS has y pointing down and z towards the viewer. The box's own y runs towards the player.
  const column = (at: number, sign: number): string =>
    [state[at]! * sign, -state[at + 2]! * sign, -state[at + 1]! * sign, 0]
      .map((value) => value.toFixed(4))
      .join(',');
  return `matrix3d(${column(d, 1)},${column(d + 3, -1)},${column(d + 6, 1)},0,0,0,1)`;
}

function MotionView({ driver }: { driver: HidDriver }) {
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Like the button test, this draws straight to the page every frame.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const box = root.querySelector<HTMLElement>('.ctl-motion-box')!;
    const cells = [...root.querySelectorAll<HTMLElement>('[data-motion]')];
    const { motion } = driver;
    let raf = 0;
    const draw = (): void => {
      raf = requestAnimationFrame(draw);
      const active = motion.active;
      root.toggleAttribute('data-active', active);
      if (!active) return;
      const { state } = motion.sensor;
      box.style.transform = orientationTransform(state);
      cells.forEach((cell, i) => {
        const text = i < 3 ? state[i]!.toFixed(2) : (state[i]! * 360).toFixed(0);
        if (cell.textContent !== text) cell.textContent = text;
      });
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [driver]);

  const row = (label: string, unit: string) => (
    <tr>
      <th scope="row">{label}</th>
      {AXES.map((axis) => (
        <td key={axis} class="mono-val" data-motion>
          0
        </td>
      ))}
      <td class="sys-field-desc">{unit}</td>
    </tr>
  );

  return (
    <div class="ctl-motion" id="ctl-motion" ref={rootRef}>
      <div class="ctl-motion-stage" role="img" aria-label="Controller orientation">
        <div class="ctl-motion-camera">
          <div class="ctl-motion-box" />
        </div>
      </div>
      <table class="ctl-motion-values">
        <thead>
          <tr>
            <td />
            {AXES.map((axis) => (
              <th key={axis} scope="col">
                {axis}
              </th>
            ))}
            <td />
          </tr>
        </thead>
        <tbody>
          {row('Acceleration', 'g')}
          {row('Rotation', '°/s')}
        </tbody>
      </table>
    </div>
  );
}

export function MotionCard({
  driver,
  settings,
}: {
  driver: HidDriver;
  settings: ControllerSettings;
}) {
  const [blocked, setBlocked] = useState(false);
  const usesWebHid = settings.source === 'webhid';
  const hasDevice = hasDeviceMotion();
  if (!usesWebHid && !hasDevice) {
    return (
      <div class="sys-card" id="ctl-motion-card">
        <h3 class="sys-heading">Motion Controls</h3>
        <p class="sys-note">
          Browsers only share motion sensors through WebHID. Choose WebHID above to use the ones in a
          Joy-Con or Pro Controller.
        </p>
      </div>
    );
  }

  const enabled =
    (usesWebHid && settings.controllerMotion) || (hasDevice && settings.deviceMotion);

  const setDeviceMotion = async (on: boolean): Promise<void> => {
    // Safari only asks for permission while a tap is being handled.
    const allowed = !on || (await driver.deviceMotion.start());
    setBlocked(!allowed);
    driver.settings.update({ deviceMotion: on && allowed });
  };

  return (
    <div class="sys-card" id="ctl-motion-card">
      <div class="sys-row-head">
        <h3 class="sys-heading">Motion Controls</h3>
        {enabled && (
          <button
            type="button"
            class="btn"
            id="btn-ctl-recenter"
            onClick={() => driver.motion.sensor.reset()}
          >
            Recenter
          </button>
        )}
      </div>
      <div class="sys-field-list">
        {usesWebHid && (
          <label class="sys-toggle-row" htmlFor="ctl-controller-motion">
            <div class="sys-toggle-copy">
              <span class="sys-field-label">Controller Sensors</span>
              <span class="sys-field-desc">A pair of Joy-Con uses the right one.</span>
            </div>
            <input
              type="checkbox"
              id="ctl-controller-motion"
              checked={settings.controllerMotion}
              onChange={(event) =>
                driver.settings.update({ controllerMotion: event.currentTarget.checked })
              }
            />
          </label>
        )}
        {hasDevice && (
          <label class="sys-toggle-row" htmlFor="ctl-device-motion">
            <div class="sys-toggle-copy">
              <span class="sys-field-label">Sensors in This Device</span>
              <span class="sys-field-desc">Aim by moving your phone or tablet.</span>
            </div>
            <input
              type="checkbox"
              id="ctl-device-motion"
              checked={settings.deviceMotion}
              onChange={(event) => void setDeviceMotion(event.currentTarget.checked)}
            />
          </label>
        )}
      </div>
      {blocked && (
        <p class="sys-note is-emphasis" role="alert">
          The browser did not allow access to the motion sensors.
        </p>
      )}
      {enabled && <MotionView driver={driver} />}
      {enabled && (
        <p class="sys-note">
          Put the controller down for a few seconds if the view drifts. It calibrates itself while it
          rests.
        </p>
      )}
    </div>
  );
}

const STRONG = 0.6;
const RUMBLE_TESTS: ReadonlyArray<{ id: string; label: string; test: RumbleTest }> = [
  {
    id: 'left',
    label: 'Left',
    test: (t) => (t < 0.4 ? [STRONG, 160, 0, 320, 0, 160, 0, 320] : null),
  },
  {
    id: 'right',
    label: 'Right',
    test: (t) => (t < 0.4 ? [0, 160, 0, 320, STRONG, 160, 0, 320] : null),
  },
  {
    id: 'sweep',
    label: 'Low to High',
    test: (t) => {
      if (t >= 2) return null;
      const hz = 60 * 10 ** (t / 2);
      return [STRONG, hz, 0, 320, STRONG, hz, 0, 320];
    },
  },
  {
    id: 'clicks',
    label: 'Clicks',
    test: (t) => {
      if (t >= 1) return null;
      const a = t % 0.25 < 0.03 ? 1 : 0;
      return [0, 160, a, 400, 0, 160, a, 400];
    },
  },
];

export function RumbleCard({
  driver,
  settings,
  available,
}: {
  driver: HidDriver;
  settings: ControllerSettings;
  available: boolean;
}) {
  const percent = Math.round(settings.rumble * 100);
  const hd = settings.source === 'webhid';
  return (
    <div class="sys-card" id="ctl-rumble-card">
      <div>
        <h3 class="sys-heading">{hd ? 'HD Rumble' : 'Rumble'}</h3>
        {!hd && (
          <p class="sys-meta">
            This source has one strong and one weak motor. WebHID plays HD Rumble.
          </p>
        )}
      </div>
      <div class="sys-field-list">
        <div class="sys-field-row">
          <label class="sys-field-label" htmlFor="ctl-rumble">
            Strength
          </label>
          <div class="ctl-range">
            <input
              id="ctl-rumble"
              type="range"
              min={0}
              max={100}
              step={5}
              value={percent}
              onInput={(event) =>
                driver.settings.update({ rumble: Number(event.currentTarget.value) / 100 })
              }
            />
            <output class="mono-val" htmlFor="ctl-rumble">
              {percent}%
            </output>
          </div>
        </div>
        <div class="sys-field-row">
          <span class="sys-field-label">Test</span>
          <div class="sys-actions">
            {RUMBLE_TESTS.map(({ id, label, test }) => (
              <button
                key={id}
                type="button"
                class="btn"
                id={`btn-rumble-${id}`}
                disabled={!available || percent === 0}
                onClick={() => driver.startRumbleTest(test)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
      {!available && <p class="sys-note">Connect a controller that can vibrate to test it.</p>}
    </div>
  );
}
