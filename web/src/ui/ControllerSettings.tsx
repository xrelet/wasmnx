import { useEffect, useRef, useState } from 'preact/hooks';
import {
  assignGamepadButton,
  assignKey,
  CONTROLLER_TYPES,
  DEFAULT_CONTROLLER_SETTINGS,
  GAMEPAD_INPUTS,
  gamepadButtonLabel,
  inputLabel,
  INPUT_SOURCES,
  isAssignableKey,
  keyLabel,
  mouseLayoutFor,
  KEYS_PER_INPUT,
  MAX_DEADZONE,
  pickGameControls,
  SWITCH_INPUTS,
  type ControllerSettings as Settings,
  type ControllerType,
  type InputSource,
  type SwitchInput,
} from '../input/controller_settings';
import { selectGamepad, type HidDriver } from '../input/hid_driver';
import { PAD_FLAG_HOME, PadWord, STICK_MAX } from '../input/pad_state';
import { MOUSE_BUTTONS } from '../input/mouse_aim';
import type { ControllerInfo } from '../input/switch_hid';
import { canRumble } from '../input/rumble';
import { gameOverrides } from '../runtime/game_overrides';
import type { OperationModeSetting } from '../runtime/system_settings';
import { MotionCard, RumbleCard } from './ControllerSensors';
import { MouseCard } from './MouseCard';
import { IconClose } from './Icons';
import { useGameOverrides } from './useGameOverrides';

const SOURCE_META: Record<InputSource, { label: string; description: string }> = {
  auto: { label: 'Automatic', description: 'Keyboard and connected gamepads together.' },
  keyboard: { label: 'Keyboard', description: 'Keyboard only. Gamepads are ignored.' },
  gamepad: { label: 'Gamepad', description: 'Gamepads only, read through the browser.' },
  webhid: {
    label: 'WebHID',
    description: 'Joy-Con and Pro Controller, read directly for calibrated sticks.',
  },
};

const TYPE_LABELS: Record<ControllerType, string> = {
  auto: 'Automatic',
  pro: 'Pro Controller',
  joycons: 'Pair of Joy-Con',
  'joycon-left': 'Joy-Con (L)',
  'joycon-right': 'Joy-Con (R)',
};

const PREVIEW_BUTTONS: ReadonlyArray<readonly [number, string]> = [
  [8, 'ZL'],
  [6, 'L'],
  [9, 'ZR'],
  [7, 'R'],
  [13, 'Up'],
  [15, 'Down'],
  [12, 'Left'],
  [14, 'Right'],
  [0, 'A'],
  [1, 'B'],
  [2, 'X'],
  [3, 'Y'],
  [11, '-'],
  [10, '+'],
];

const KIND_LABELS = { left: 'Joy-Con (L)', right: 'Joy-Con (R)', pro: 'Pro Controller' } as const;

type BindingDevice = 'keyboard' | 'gamepad';

interface Capture {
  readonly device: BindingDevice;
  readonly input: SwitchInput;
  readonly slot: number;
}

function useControllerSettings(driver: HidDriver): Settings {
  const [settings, setSettings] = useState(() => driver.settings.get());
  useEffect(() => driver.settings.subscribe(setSettings), [driver]);
  return settings;
}

function connectedGamepads(): Gamepad[] {
  if (typeof navigator.getGamepads !== 'function') return [];
  return navigator.getGamepads().filter((pad): pad is Gamepad => pad !== null && pad.connected);
}

function useGamepads(): Gamepad[] {
  const [pads, setPads] = useState(connectedGamepads);
  useEffect(() => {
    const refresh = (): void => setPads(connectedGamepads());
    window.addEventListener('gamepadconnected', refresh);
    window.addEventListener('gamepaddisconnected', refresh);
    return () => {
      window.removeEventListener('gamepadconnected', refresh);
      window.removeEventListener('gamepaddisconnected', refresh);
    };
  }, []);
  return pads;
}

function InputPreview({ driver }: { driver: HidDriver }) {
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Reads the shared pad state and touches the DOM directly, so pressing buttons never rerenders.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const chips = [...root.querySelectorAll<HTMLElement>('[data-bit]')];
    const home = root.querySelector<HTMLElement>('[data-home]')!;
    const knobs = [...root.querySelectorAll<HTMLElement>('.ctl-stick-dot')];
    const sticks = [...root.querySelectorAll<HTMLElement>('.ctl-stick')];
    const shown = new Int32Array(6).fill(-1);
    const { merged } = driver.pads;
    let raf = 0;
    const draw = (): void => {
      raf = requestAnimationFrame(draw);
      // The host reads gamepads only a few times a second while no guest runs.
      driver.poll();
      driver.updateRumble(performance.now());
      let changed = false;
      for (let i = 0; i < shown.length; i += 1) {
        if (shown[i] !== merged[i]) {
          shown[i] = merged[i]!;
          changed = true;
        }
      }
      if (!changed) return;
      const buttons = shown[PadWord.Buttons]!;
      for (const chip of chips) {
        chip.toggleAttribute('data-on', (buttons & (1 << Number(chip.dataset.bit))) !== 0);
      }
      home.toggleAttribute('data-on', (shown[PadWord.Flags]! & PAD_FLAG_HOME) !== 0);
      sticks[0]!.toggleAttribute('data-on', (buttons & (1 << 4)) !== 0);
      sticks[1]!.toggleAttribute('data-on', (buttons & (1 << 5)) !== 0);
      for (let i = 0; i < 2; i += 1) {
        const x = (shown[1 + i * 2]! / STICK_MAX) * 100;
        const y = (-shown[2 + i * 2]! / STICK_MAX) * 100;
        knobs[i]!.style.transform = `translate(${x}%, ${y}%)`;
      }
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [driver]);

  return (
    <div class="ctl-preview" id="ctl-preview" role="img" aria-label="Live input preview" ref={rootRef}>
      <div class="ctl-stick" title="Left stick">
        <span class="ctl-stick-dot" />
      </div>
      <div class="ctl-chips">
        {PREVIEW_BUTTONS.map(([bit, label]) => (
          <span key={bit} class="ctl-chip" data-bit={bit}>
            {label}
          </span>
        ))}
        <span class="ctl-chip" data-home>
          HOME
        </span>
      </div>
      <div class="ctl-stick" title="Right stick">
        <span class="ctl-stick-dot" />
      </div>
    </div>
  );
}

function controllerStatusText({ status, player }: ControllerInfo): string {
  if (status === 'connecting') return 'Connecting';
  if (status === 'ready') {
    return `Connected as player ${player + 1}.`;
  }
  const linux = /Linux/.test(navigator.platform) && !/Android/.test(navigator.userAgent);
  return `Could not connect. Close other apps that use it, then connect it again.${
    linux ? ' On Linux your user also needs access to the hidraw device.' : ''
  }`;
}

const BATTERY_LABELS = ['empty', 'low', 'medium', 'high', 'full'] as const;

function batteryText({ battery, charging }: ControllerInfo): string {
  const label = BATTERY_LABELS[battery];
  if (!label) return '';
  return charging ? ` Battery ${label}, charging.` : ` Battery ${label}.`;
}

function useWebHidControllers({ webHid }: HidDriver): ControllerInfo[] {
  const [controllers, setControllers] = useState(() => webHid.list());
  useEffect(() => {
    setControllers(webHid.list());
    return webHid.subscribe(() => setControllers(webHid.list()));
  }, [webHid]);
  return controllers;
}

function WebHidCard({
  driver,
  controllers,
  pairJoycons,
}: {
  driver: HidDriver;
  pairJoycons: boolean;
  controllers: readonly ControllerInfo[];
}) {
  const { webHid } = driver;
  const [error, setError] = useState<string | null>(null);

  if (!webHid.supported) {
    return (
      <div class="sys-card" id="ctl-webhid">
        <h3 class="sys-heading">Nintendo Controllers</h3>
        <p class="sys-note is-emphasis" role="status">
          {window.isSecureContext
            ? 'This browser has no WebHID support. Use Chrome, Edge or Opera on a computer, or choose Gamepad above.'
            : 'WebHID only works on secure pages. Open this site over HTTPS, or choose Gamepad above.'}
        </p>
      </div>
    );
  }

  const connect = (): void => {
    setError(null);
    webHid.request().catch(() => setError('The browser did not allow access to the controller.'));
  };

  return (
    <div class="sys-card" id="ctl-webhid">
      <div class="sys-row-head">
        <div>
          <h3 class="sys-heading">Nintendo Controllers</h3>
          <p class="sys-meta">
            Pair the controller with this computer first. Hold SL and SR on a Joy-Con to use it alone.
          </p>
        </div>
        <button type="button" class="btn btn-primary" id="btn-ctl-connect" onClick={connect}>
          Connect Controller
        </button>
      </div>
      {error && (
        <p class="sys-note is-emphasis" role="alert">
          {error}
        </p>
      )}
      <label class="sys-toggle-row" htmlFor="ctl-pair-joycons">
        <div class="sys-toggle-copy">
          <span class="sys-field-label">Use Joy-Con as a Pair</span>
          <span class="sys-field-desc">Turn this off to give each Joy-Con its own player.</span>
        </div>
        <input
          type="checkbox"
          id="ctl-pair-joycons"
          checked={pairJoycons}
          onChange={(event) =>
            driver.settings.update({
              pairJoycons: (event.currentTarget as HTMLInputElement).checked,
            })
          }
        />
      </label>
      <ul class="ctl-devices" aria-live="polite">
        {controllers.length === 0 && <li class="sys-meta">No controller connected yet.</li>}
        {controllers.map((controller, i) => (
          <li key={i} class="ctl-device">
            <span class="sys-field-label">
              {controller.kind ? KIND_LABELS[controller.kind] : 'Controller'}
            </span>
            <span class="sys-field-desc">
              {controllerStatusText(controller)}
              {controller.status === 'ready' && batteryText(controller)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function GameControlsCard({ settings }: { settings: Settings }) {
  const { games, selected } = useGameOverrides();
  if (!selected) return null;
  const ownControls = games[selected.titleId]?.controls !== undefined;
  const layout = mouseLayoutFor(selected.titleId);
  return (
    <div class="sys-card">
      {layout && (
        <div class="sys-field-row">
          <div class="sys-toggle-copy">
            <span class="sys-field-label">Mouse and Keyboard Layout</span>
            <span class="sys-field-desc">
              Aim with the mouse, move with WASD and shoot with a click. Made for {selected.name}.
            </span>
          </div>
          <button
            type="button"
            class="btn"
            id="btn-mouse-layout"
            onClick={() =>
              gameOverrides.update(selected.titleId, {
                controls: pickGameControls({ ...settings, ...layout }),
              })
            }
          >
            Use This Layout
          </button>
        </div>
      )}
      <label class="sys-toggle-row" htmlFor="chk-game-controls">
        <div class="sys-toggle-copy">
          <span class="sys-field-label">Separate Controls for {selected.name}</span>
          <span class="sys-field-desc">
            {ownControls
              ? 'Changes to the input source, buttons and sticks stay with this game.'
              : 'Changes on this page apply to every game.'}
          </span>
        </div>
        <input
          type="checkbox"
          id="chk-game-controls"
          checked={ownControls}
          onChange={(event) => {
            const own = (event.currentTarget as HTMLInputElement).checked;
            gameOverrides.update(selected.titleId, {
              controls: own ? pickGameControls(settings) : undefined,
            });
          }}
        />
      </label>
    </div>
  );
}

export interface ControllerSettingsProps {
  driver: HidDriver;
  lowEndMode: boolean;
  operationMode: OperationModeSetting;
  onSetOperationMode: (mode: OperationModeSetting) => void;
}

export function ControllerSettings({
  driver,
  lowEndMode,
  operationMode,
  onSetOperationMode,
}: ControllerSettingsProps) {
  const settings = useControllerSettings(driver);
  const gamepads = useGamepads();
  const controllers = useWebHidControllers(driver);
  const [table, setTable] = useState<BindingDevice>('keyboard');
  const [capture, setCapture] = useState<Capture | null>(null);
  const [notice, setNotice] = useState('');
  const captureRef = useRef<Capture | null>(null);
  const skipClick = useRef(false);
  captureRef.current = capture;

  const { source } = settings;
  const usesKeyboard = source === 'auto' || source === 'keyboard';
  const usesGamepad = source === 'auto' || source === 'gamepad';
  let shownTable: BindingDevice | null = null;
  if (source === 'auto') shownTable = table;
  else if (source !== 'webhid') shownTable = source;
  const activePad = selectGamepad(gamepads, settings.preferredGamepad);
  const standardPad = activePad?.mapping !== '';

  useEffect(() => setCapture(null), [shownTable]);
  useEffect(() => () => gameOverrides.setEdited(null), []);

  const assignCaptured = ({ input, slot }: Capture, code: string): void => {
    const { keys, movedFrom } = assignKey(driver.settings.get().keys, input, slot, code);
    driver.settings.update({ keys });
    setNotice(
      movedFrom
        ? `${keyLabel(code)} moved from ${inputLabel(movedFrom)} to ${inputLabel(input)}.`
        : '',
    );
    setCapture(null);
  };

  // With mouse aiming on, a mouse button pressed on the listening entry is assigned to it.
  const takesMouse = capture?.device === 'keyboard' && settings.mouseAim !== 'off';
  const onBindMouseDown = (event: MouseEvent, listening: boolean): void => {
    const code = MOUSE_BUTTONS[event.button];
    if (!listening || !takesMouse || !code) return;
    event.preventDefault();
    skipClick.current = event.button === 0;
    assignCaptured(capture, code);
  };

  // Takes the key before the page's own shortcuts see it, until it is released again.
  useEffect(() => {
    let heldCode = '';
    const onKeyDown = (event: KeyboardEvent): void => {
      const current = captureRef.current;
      if (!current && !(event.repeat && event.code === heldCode)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      if (!current || event.repeat) return;
      heldCode = event.code;
      if (event.code === 'Escape') {
        setCapture(null);
        return;
      }
      if (current.device !== 'keyboard') return;
      if (!isAssignableKey(event.code)) {
        setNotice(`${keyLabel(event.code) || 'That key'} cannot be assigned. Press another key.`);
        return;
      }
      assignCaptured(current, event.code);
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [driver]);

  useEffect(() => {
    if (capture?.device !== 'gamepad') return;
    // Buttons already held when listening starts do not count.
    let held: ReadonlySet<number> | null = null;
    let raf = 0;
    const watch = (): void => {
      raf = requestAnimationFrame(watch);
      const { preferredGamepad, gamepad: current } = driver.settings.get();
      const pad = selectGamepad(navigator.getGamepads(), preferredGamepad);
      if (!pad) return;
      const down = new Set<number>();
      pad.buttons.forEach((button, i) => {
        if (button.pressed) down.add(i);
      });
      const pressed = held ? [...down].find((i) => !held!.has(i)) : undefined;
      held = down;
      if (pressed === undefined) return;
      const { gamepad, movedFrom } = assignGamepadButton(current, capture.input, pressed);
      driver.settings.update({ gamepad });
      setNotice(
        movedFrom
          ? `${gamepadButtonLabel(pressed, pad.mapping !== '')} moved from ${inputLabel(movedFrom)} to ${inputLabel(capture.input)}.`
          : '',
      );
      setCapture(null);
    };
    watch();
    return () => cancelAnimationFrame(raf);
  }, [driver, capture]);

  const startCapture = (device: BindingDevice, input: SwitchInput, slot: number): void => {
    setNotice('');
    setCapture((prev) =>
      prev?.input === input && prev.slot === slot ? null : { device, input, slot },
    );
  };

  const isListening = (input: SwitchInput, slot: number): boolean =>
    capture?.input === input && capture.slot === slot;

  const clearInput = (device: BindingDevice, input: SwitchInput): void => {
    setNotice('');
    setCapture(null);
    if (device === 'keyboard') {
      driver.settings.update({ keys: { ...settings.keys, [input]: [] } });
    } else {
      driver.settings.update({ gamepad: { ...settings.gamepad, [input]: undefined } });
    }
  };

  const resetTable = (device: BindingDevice): void => {
    setNotice('');
    setCapture(null);
    driver.settings.update(
      device === 'keyboard'
        ? {
            keys: DEFAULT_CONTROLLER_SETTINGS.keys,
            dpadMovesStick: DEFAULT_CONTROLLER_SETTINGS.dpadMovesStick,
          }
        : { gamepad: DEFAULT_CONTROLLER_SETTINGS.gamepad },
    );
  };

  const keyPrompt = settings.mouseAim === 'off' ? 'Press a key' : 'Press a key or click here';
  const bindButton = (input: SwitchInput, slot: number, bound: string | null) => {
    const listening = isListening(input, slot);
    const device = shownTable!;
    const waiting = device === 'keyboard' ? keyPrompt : 'Press a button';
    return (
      <button
        key={slot}
        type="button"
        class={`ctl-bind ${listening ? 'is-listening' : ''} ${bound ? '' : 'is-empty'}`.trim()}
        aria-pressed={listening}
        aria-label={
          listening
            ? `${waiting} for ${inputLabel(input)}, or Escape to cancel`
            : `${inputLabel(input)}: ${bound ?? 'not set'}. Change`
        }
        onMouseDown={(event) => onBindMouseDown(event, listening)}
        onContextMenu={(event) => {
          if (settings.mouseAim !== 'off') event.preventDefault();
        }}
        onClick={() => {
          if (skipClick.current) skipClick.current = false;
          else startCapture(device, input, slot);
        }}
      >
        {listening ? waiting : (bound ?? (slot === 0 ? 'Not set' : 'Add'))}
      </button>
    );
  };

  return (
    <div class="sys-stack" id="controls-section">
      <GameControlsCard settings={settings} />
      <div class="sys-card">
        <div>
          <h3 class="sys-heading">Input Source</h3>
          <p class="sys-meta">{SOURCE_META[source].description} Touch controls always work.</p>
        </div>
        <div class="segmented ctl-sources" role="group" aria-label="Input source">
          {INPUT_SOURCES.map((id) => (
            <button
              key={id}
              type="button"
              id={`ctl-source-${id}`}
              class={`seg-btn ${source === id ? 'is-active' : ''}`.trim()}
              aria-pressed={source === id}
              onClick={() => driver.settings.update({ source: id })}
            >
              {SOURCE_META[id].label}
            </button>
          ))}
        </div>
        <div class="sys-field-list">
          <div class="sys-field-row">
            <div class="sys-toggle-copy">
              <span class="sys-field-label">Console Mode</span>
              <span class="sys-field-desc">Switches right away, also while a game runs.</span>
            </div>
            <div class="segmented" role="group" aria-label="Console mode">
              {(['docked', 'handheld'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  id={`ctl-mode-${mode}`}
                  class={`seg-btn ${operationMode === mode ? 'is-active' : ''}`.trim()}
                  aria-pressed={operationMode === mode}
                  onClick={() => onSetOperationMode(mode)}
                >
                  {mode === 'docked' ? 'Docked' : 'Handheld'}
                </button>
              ))}
            </div>
          </div>
          <div class="sys-field-row">
            <div class="sys-toggle-copy">
              <label class="sys-field-label" htmlFor="ctl-type">
                Controller Type
              </label>
              <span class="sys-field-desc" id="ctl-type-desc">
                What games see in docked mode. Automatic uses what each player holds.
              </span>
            </div>
            <select
              id="ctl-type"
              class="setting-select"
              aria-describedby="ctl-type-desc"
              value={settings.type}
              onChange={(event) =>
                driver.settings.update({
                  type: (event.currentTarget as HTMLSelectElement).value as ControllerType,
                })
              }
            >
              {CONTROLLER_TYPES.map((type) => (
                <option key={type} value={type}>
                  {TYPE_LABELS[type]}
                </option>
              ))}
            </select>
          </div>
        </div>
        <InputPreview driver={driver} />
        <p class="sys-note">Press something to test it. Games get no input while this page is open.</p>
      </div>

      {source === 'webhid' && (
        <WebHidCard
          driver={driver}
          controllers={controllers}
          pairJoycons={settings.pairJoycons}
        />
      )}

      <div class="sys-card">
        <h3 class="sys-heading">Options</h3>
        <div class="sys-field-list">
          {usesGamepad && (
            <div class="sys-field-row">
              <label class="sys-field-label" htmlFor="ctl-gamepad">
                Gamepad
              </label>
              {gamepads.length > 1 ? (
                <select
                  id="ctl-gamepad"
                  class="setting-select ctl-gamepad-select"
                  value={activePad ? String(activePad.index) : ''}
                  onChange={(event) => {
                    const index = Number((event.currentTarget as HTMLSelectElement).value);
                    const pad = gamepads.find((candidate) => candidate.index === index);
                    if (pad) driver.settings.update({ preferredGamepad: { id: pad.id, index } });
                  }}
                >
                  {gamepads.map((pad) => (
                    <option key={pad.index} value={String(pad.index)}>
                      {pad.index + 1}. {pad.id}
                    </option>
                  ))}
                </select>
              ) : (
                <output id="ctl-gamepad" class="sys-field-desc">
                  {activePad?.id ?? 'None found. Press a button on it to wake it.'}
                </output>
              )}
            </div>
          )}
          {source !== 'keyboard' && (
            <div class="sys-field-row">
              <div class="sys-toggle-copy">
                <label class="sys-field-label" htmlFor="ctl-deadzone">
                  Stick Deadzone
                </label>
                <span class="sys-field-desc">Raise it if the camera or character drifts.</span>
              </div>
              <div class="ctl-range">
                <input
                  id="ctl-deadzone"
                  type="range"
                  min={0}
                  max={MAX_DEADZONE * 100}
                  step={1}
                  value={Math.round(settings.deadzone * 100)}
                  onInput={(event) =>
                    driver.settings.update({
                      deadzone: Number((event.currentTarget as HTMLInputElement).value) / 100,
                    })
                  }
                />
                <output class="mono-val" htmlFor="ctl-deadzone">
                  {Math.round(settings.deadzone * 100)}%
                </output>
              </div>
            </div>
          )}
          {usesKeyboard && (
            <label class="sys-toggle-row" htmlFor="ctl-dpad-stick">
              <div class="sys-toggle-copy">
                <span class="sys-field-label">D-pad Keys Move the Left Stick</span>
                <span class="sys-field-desc">Turn this off to assign separate keys to each.</span>
              </div>
              <input
                type="checkbox"
                id="ctl-dpad-stick"
                checked={settings.dpadMovesStick}
                onChange={(event) =>
                  driver.settings.update({
                    dpadMovesStick: (event.currentTarget as HTMLInputElement).checked,
                  })
                }
              />
            </label>
          )}
        </div>
      </div>

      {usesKeyboard && <MouseCard driver={driver} settings={settings} />}
      <MotionCard driver={driver} settings={settings} />
      {source !== 'keyboard' && (
        <RumbleCard
          driver={driver}
          settings={settings}
          available={
            source === 'webhid'
              ? controllers.some((controller) => controller.status === 'ready')
              : canRumble(activePad)
          }
        />
      )}

      {shownTable && (
        <div class="sys-card" id="ctl-bindings">
          <div class="sys-row-head">
            <div>
              <h3 class="sys-heading">
                {shownTable === 'keyboard' ? 'Keyboard Buttons' : 'Gamepad Buttons'}
              </h3>
              <p class="sys-meta">Select an entry, then press what it should use. Escape cancels.</p>
            </div>
            <div class="sys-actions">
              {source === 'auto' && (
                <div class="segmented" role="group" aria-label="Bindings to edit">
                  {(['keyboard', 'gamepad'] as const).map((device) => (
                    <button
                      key={device}
                      type="button"
                      id={`ctl-table-${device}`}
                      class={`seg-btn ${table === device ? 'is-active' : ''}`.trim()}
                      aria-pressed={table === device}
                      onClick={() => setTable(device)}
                    >
                      {SOURCE_META[device].label}
                    </button>
                  ))}
                </div>
              )}
              <button
                type="button"
                class="btn"
                id="btn-ctl-reset"
                onClick={() => resetTable(shownTable)}
              >
                Reset to Defaults
              </button>
            </div>
          </div>
          <p class="ctl-notice" role="status">
            {notice}
          </p>
          <ul class="ctl-bindings">
            {(shownTable === 'keyboard' ? SWITCH_INPUTS : GAMEPAD_INPUTS).map((input) => {
              const keys = settings.keys[input];
              const button = settings.gamepad[input];
              const isSet = shownTable === 'keyboard' ? keys.length > 0 : button !== undefined;
              return (
                <li key={input} class="ctl-binding">
                  <span class="ctl-binding-name">{inputLabel(input)}</span>
                  {shownTable === 'keyboard'
                    ? Array.from({ length: KEYS_PER_INPUT }, (_, slot) =>
                        slot > keys.length
                          ? null
                          : bindButton(input, slot, keys[slot] ? keyLabel(keys[slot]) : null),
                      )
                    : bindButton(
                        input,
                        0,
                        button === undefined ? null : gamepadButtonLabel(button, standardPad),
                      )}
                  <button
                    type="button"
                    class="ctl-clear"
                    aria-label={`Clear ${inputLabel(input)}`}
                    title="Clear"
                    disabled={!isSet}
                    onClick={() => clearInput(shownTable, input)}
                  >
                    <IconClose size={14} />
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      {!lowEndMode && (
        <div class="sys-card">
          <h3 class="sys-heading">Console Shortcuts</h3>
          <table class="controls-table">
            <tbody>
              <tr>
                <td>Home Menu</td>
                <td class="mono-val">Home key, or press HOME on a controller</td>
              </tr>
              <tr>
                <td>Quick Settings</td>
                <td class="mono-val">F9 or Shift+Home, or hold HOME on a controller</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
