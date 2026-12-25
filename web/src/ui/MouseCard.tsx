import {
  MAX_MOUSE_SENSITIVITY,
  MIN_MOUSE_SENSITIVITY,
  MOUSE_AIMS,
  SHOOTER_KEYS,
  type ControllerSettings,
  type MouseAim,
} from '../input/controller_settings';
import type { HidDriver } from '../input/hid_driver';

const AIM_META: Record<MouseAim, { label: string; description: string }> = {
  off: { label: 'Off', description: 'The mouse works as a finger on the touch screen.' },
  motion: { label: 'Motion', description: 'For games that aim by tilting the controller.' },
  stick: { label: 'Right Stick', description: 'For games that move the camera with the right stick.' },
};

export function MouseCard({
  driver,
  settings,
}: {
  driver: HidDriver;
  settings: ControllerSettings;
}) {
  const { mouseAim, mouseSensitivity } = settings;
  const percent = Math.round(mouseSensitivity * 100);
  return (
    <div class="sys-card" id="ctl-mouse-card">
      <div>
        <h3 class="sys-heading">Mouse Aiming</h3>
        <p class="sys-meta">{AIM_META[mouseAim].description}</p>
      </div>
      <div class="segmented" role="group" aria-label="Mouse aiming">
        {MOUSE_AIMS.map((aim) => (
          <button
            key={aim}
            type="button"
            id={`ctl-mouse-${aim}`}
            class={`seg-btn ${mouseAim === aim ? 'is-active' : ''}`.trim()}
            aria-pressed={mouseAim === aim}
            onClick={() => driver.settings.update({ mouseAim: aim })}
          >
            {AIM_META[aim].label}
          </button>
        ))}
      </div>
      {mouseAim !== 'off' && (
        <>
          <div class="sys-field-list">
            <div class="sys-field-row">
              <label class="sys-field-label" htmlFor="ctl-mouse-sensitivity">
                Mouse Sensitivity
              </label>
              <div class="ctl-range">
                <input
                  id="ctl-mouse-sensitivity"
                  type="range"
                  min={MIN_MOUSE_SENSITIVITY * 100}
                  max={MAX_MOUSE_SENSITIVITY * 100}
                  step={5}
                  value={percent}
                  onInput={(event) =>
                    driver.settings.update({
                      mouseSensitivity: Number(event.currentTarget.value) / 100,
                    })
                  }
                />
                <output class="mono-val" htmlFor="ctl-mouse-sensitivity">
                  {percent}%
                </output>
              </div>
            </div>
            <div class="sys-field-row">
              <div class="sys-toggle-copy">
                <span class="sys-field-label">Shooter Buttons</span>
                <span class="sys-field-desc">
                  Move with WASD, shoot with the left mouse button. Replaces your keyboard buttons.
                </span>
              </div>
              <button
                type="button"
                class="btn"
                id="btn-shooter-keys"
                onClick={() => driver.settings.update({ keys: SHOOTER_KEYS, dpadMovesStick: false })}
              >
                Use Shooter Buttons
              </button>
            </div>
          </div>
          <p class="sys-note">Click the game to aim. Press Escape to get the pointer back.</p>
        </>
      )}
    </div>
  );
}
