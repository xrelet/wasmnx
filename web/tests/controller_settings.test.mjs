import assert from 'node:assert/strict';
import test from 'node:test';

import {
  assignGamepadButton,
  assignKey,
  compileGamepad,
  compileKeys,
  CONTROLLER_TYPES,
  ControllerSettingsStore,
  DEFAULT_CONTROLLER_SETTINGS,
  DEFAULT_GAMEPAD,
  DEFAULT_KEYS,
  gamepadButtonLabel,
  inputBit,
  inputLabel,
  isAssignableKey,
  keyLabel,
  parseControllerSettings,
  pickGameControls,
  SWITCH_INPUTS,
} from '../src/input/controller_settings.ts';
import { HidButton, HidDriver, selectGamepad } from '../src/input/hid_driver.ts';
import { PAD_TYPE_SHIFT, PAD_WORDS, PadWord } from '../src/input/pad_state.ts';

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
  };
}

const KEY = 'wasmnx.controllers';

function gamepad(index, id, pressed = [], axes = [0, 0, 0, 0]) {
  return {
    id,
    index,
    connected: true,
    mapping: 'standard',
    axes,
    buttons: Array.from({ length: 17 }, (_, i) => ({ pressed: pressed.includes(i) })),
  };
}

function withGamepads(pads, run) {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { getGamepads: () => pads },
  });
  try {
    run();
  } finally {
    if (original) Object.defineProperty(globalThis, 'navigator', original);
    else delete globalThis.navigator;
  }
}

test('button inputs use the HID button bits', () => {
  for (const [name, bit] of Object.entries(HidButton)) assert.equal(inputBit(name), bit, name);
});

test('settings persist and reload', () => {
  const storage = memoryStorage();
  const store = new ControllerSettingsStore(storage);
  const seen = [];
  store.subscribe((settings) => seen.push(settings.source));
  store.update({ source: 'webhid', deadzone: 0.3, preferredGamepad: { id: 'Pad', index: 1 } });
  store.update({ keys: assignKey(store.get().keys, 'A', 0, 'Space').keys, dpadMovesStick: false });
  assert.deepEqual(seen, ['webhid', 'webhid']);
  assert.deepEqual(new ControllerSettingsStore(storage).get(), store.get());
});

test('unreadable or wrong stored values fall back to defaults', () => {
  const load = (value) => new ControllerSettingsStore(memoryStorage({ [KEY]: value })).get();
  assert.deepEqual(new ControllerSettingsStore(null).get(), DEFAULT_CONTROLLER_SETTINGS);
  assert.deepEqual(load('{oops'), DEFAULT_CONTROLLER_SETTINGS);
  assert.deepEqual(load('[]'), DEFAULT_CONTROLLER_SETTINGS);
  assert.deepEqual(
    load(JSON.stringify({ source: 'serial', keys: 3, gamepad: null, deadzone: 9, preferredGamepad: 1 })),
    DEFAULT_CONTROLLER_SETTINGS,
  );
  const parsed = load(
    JSON.stringify({
      keys: { A: ['KeyL', 'Escape', 5, 'KeyL', 'KeyP', 'KeyO'], B: ['KeyL', 'KeyB'] },
      gamepad: { A: 1, B: 1, X: -2, Y: 1.5, Home: 16, LeftStickUp: 3 },
    }),
  );
  assert.deepEqual(parsed.keys.A, ['KeyL', 'KeyP']);
  assert.deepEqual(parsed.keys.B, ['KeyB'], 'a key drives one input');
  assert.deepEqual(parsed.keys.X, []);
  assert.deepEqual(parsed.gamepad, { A: 1, Home: 16 });
});

test('assigning a key replaces the slot and takes the key from its previous input', () => {
  const moved = assignKey(DEFAULT_KEYS, 'A', 0, 'KeyK');
  assert.equal(moved.movedFrom, 'B');
  assert.deepEqual(moved.keys.A, ['KeyK', 'KeyX']);
  assert.deepEqual(moved.keys.B, ['KeyZ']);

  const own = assignKey(DEFAULT_KEYS, 'A', 0, 'KeyX');
  assert.equal(own.movedFrom, null);
  assert.deepEqual(own.keys.A, ['KeyX']);

  const appended = assignKey(DEFAULT_KEYS, 'Plus', 1, 'KeyP');
  assert.deepEqual(appended.keys.Plus, ['Enter', 'KeyP']);
  assert.deepEqual(assignKey(DEFAULT_KEYS, 'Home', 1, 'KeyH').keys.Home, ['KeyH']);
});

test('assigning a gamepad button takes it from its previous input', () => {
  const { gamepad: next, movedFrom } = assignGamepadButton(DEFAULT_GAMEPAD, 'A', 0);
  assert.equal(movedFrom, 'B');
  assert.equal(next.A, 0);
  assert.equal(next.B, undefined);
  assert.equal(assignGamepadButton(DEFAULT_GAMEPAD, 'A', 1).movedFrom, null);
});

test('keys the page needs cannot be assigned', () => {
  for (const code of ['Escape', 'Tab', 'Home', 'F9', '', 'Unidentified']) {
    assert.equal(isAssignableKey(code), false, code);
  }
  assert.equal(isAssignableKey('Space'), true);
});

test('bindings compile to input masks', () => {
  const keys = compileKeys(DEFAULT_KEYS);
  assert.equal(keys.get('KeyL'), HidButton.A);
  assert.equal(keys.get('KeyP'), undefined);
  const buttons = compileGamepad({ A: 3, Home: 1 });
  assert.deepEqual([...buttons], [0, inputBit('Home'), 0, HidButton.A]);
  assert.equal(compileGamepad({}).length, 0);
});

test('labels are readable', () => {
  assert.equal(keyLabel('KeyA'), 'A');
  assert.equal(keyLabel('ShiftLeft'), 'Left Shift');
  assert.equal(keyLabel('ArrowUp'), 'Up arrow');
  assert.equal(keyLabel('NumpadEnter'), 'Numpad Enter');
  assert.equal(inputLabel('ZL'), 'ZL');
  assert.equal(inputLabel('DpadUp'), 'D-pad up');
  assert.equal(inputLabel('LeftStickUp'), 'Left stick up');
  assert.equal(gamepadButtonLabel(16, true), 'Guide');
  assert.equal(gamepadButtonLabel(16, false), 'Button 17');
  assert.equal(new Set(SWITCH_INPUTS.map(inputLabel)).size, SWITCH_INPUTS.length);
});

test('D-pad keys push the left stick only while that option is on', () => {
  const store = new ControllerSettingsStore(null);
  const driver = new HidDriver(store, null);
  driver.setKeyStateForTest('ArrowRight', true);
  let snap = driver.getLastSnapshot();
  assert.deepEqual([snap.buttons, snap.stickLX], [HidButton.DpadRight, 32767]);

  store.update({
    dpadMovesStick: false,
    keys: assignKey(assignKey(DEFAULT_KEYS, 'LeftStickUp', 0, 'KeyW').keys, 'Home', 0, 'KeyH').keys,
  });
  const remapped = new HidDriver(store, null);
  for (const code of ['ArrowRight', 'KeyW', 'KeyH']) remapped.setKeyStateForTest(code, true);
  snap = remapped.getLastSnapshot();
  assert.deepEqual([snap.buttons, snap.stickLX, snap.stickLY], [HidButton.DpadRight, 0, 32767]);
  assert.equal(snap.homePressed, true);
});

test('opposite keys cancel out and right stick keys work', () => {
  const store = new ControllerSettingsStore(null);
  store.update({ keys: assignKey(DEFAULT_KEYS, 'RightStickLeft', 0, 'KeyF').keys });
  const driver = new HidDriver(store, null);
  for (const code of ['KeyA', 'KeyD', 'KeyF']) driver.setKeyStateForTest(code, true);
  const snap = driver.getLastSnapshot();
  assert.deepEqual([snap.stickLX, snap.stickRX, snap.stickRY], [0, -32767, 0]);
});

test('gamepad input follows bindings, deadzone and source', () => {
  const store = new ControllerSettingsStore(null);
  const driver = new HidDriver(store, null);
  withGamepads([null, gamepad(1, 'Pad', [0, 16], [0.1, -1, 0.5, 0])], () => {
    driver.poll();
    let snap = driver.getLastSnapshot();
    assert.equal(snap.buttons, HidButton.B);
    assert.deepEqual([snap.stickLX, snap.stickLY, snap.stickRX], [0, 32767, 16384]);
    assert.equal(snap.homePressed, true);
    assert.equal(snap.gamepadName, 'Pad');

    store.update({ gamepad: assignGamepadButton(DEFAULT_GAMEPAD, 'ZR', 0).gamepad, deadzone: 0.05 });
    const remapped = new HidDriver(store, null);
    remapped.poll();
    snap = remapped.getLastSnapshot();
    assert.equal(snap.buttons, HidButton.ZR);
    assert.equal(snap.stickLX, 3277);

    store.update({ source: 'keyboard' });
    const keyboardOnly = new HidDriver(store, null);
    keyboardOnly.poll();
    assert.equal(keyboardOnly.getLastSnapshot().gamepadConnected, false);
  });
});

test('changing the source while attached releases what the old source held', () => {
  const store = new ControllerSettingsStore(null);
  const driver = new HidDriver(store, null);
  const target = new EventTarget();
  driver.attach(target);
  withGamepads([gamepad(0, 'Pad', [1])], () => {
    driver.setKeyStateForTest('KeyK', true);
    driver.poll();
    assert.equal(driver.getLastSnapshot().buttons, HidButton.A | HidButton.B);
    store.update({ source: 'gamepad' });
    assert.equal(driver.getLastSnapshot().buttons, HidButton.A);
    store.update({ source: 'keyboard' });
    assert.equal(driver.getLastSnapshot().buttons, 0);
    assert.equal(driver.getLastSnapshot().gamepadConnected, false);
  });
  driver.detach(target);
});

test('the chosen gamepad wins, then the same model, then the first one', () => {
  const pads = [gamepad(0, 'One'), null, gamepad(2, 'Two'), gamepad(3, 'Two')];
  assert.equal(selectGamepad(pads, null).index, 0);
  assert.equal(selectGamepad(pads, { id: 'Two', index: 3 }).index, 3);
  assert.equal(selectGamepad(pads, { id: 'Two', index: 1 }).index, 2);
  assert.equal(selectGamepad(pads, { id: 'Gone', index: 0 }).index, 0);
  assert.equal(selectGamepad([null], null), null);
});

test('pausing guest input keeps the preview live and the guest neutral', () => {
  const driver = new HidDriver(new ControllerSettingsStore(null), null);
  const heap = new Int32Array(64);
  const target = { memory: { buffer: heap.buffer }, ptr: 0, publish() {} };
  driver.bindTarget(target);
  driver.setKeyStateForTest('KeyL', true);
  assert.equal(heap[0], HidButton.A);
  driver.setGuestInputPaused(true);
  driver.bindTarget(target);
  driver.setKeyStateForTest('KeyK', true);
  assert.equal(heap[0], 0);
  assert.equal(driver.getLastSnapshot().buttons, HidButton.A | HidButton.B);
  driver.setGuestInputPaused(false);
  assert.equal(heap[0], HidButton.A | HidButton.B);
});

test('the controller type reaches the guest and can differ per game', () => {
  const settings = parseControllerSettings({ type: 'joycon-right' });
  const store = new ControllerSettingsStore(memoryStorage({ 'wasmnx.controllers': JSON.stringify(settings) }));
  const driver = new HidDriver(store, null);
  const heap = new Int32Array(64);
  driver.bindTarget({ memory: { buffer: heap.buffer }, ptr: 0, publish() {} });
  // Counted from 1, because 0 leaves the guest's type alone.
  assert.equal(heap[PadWord.Flags] >> PAD_TYPE_SHIFT, CONTROLLER_TYPES.indexOf('joycon-right') + 1);
  assert.equal(pickGameControls(settings).type, 'joycon-right');
  assert.equal(parseControllerSettings({ type: 'other' }).type, 'auto');
});

test('every gamepad is its own player until it disconnects', () => {
  const driver = new HidDriver(undefined, null);
  const word = (player, at) => driver.pads.merged[player * PAD_WORDS + at];
  const pads = [gamepad(0, 'Pad 0', [1]), null, gamepad(2, 'Pad 2', [0]), gamepad(3, 'Pad 3')];
  withGamepads(pads, () => {
    driver.poll();
    assert.equal(word(0, PadWord.Buttons), HidButton.A);
    assert.equal(word(1, PadWord.Buttons), HidButton.B);
    assert.equal(word(2, PadWord.Flags) & 1, 1);

    pads[2] = null;
    driver.poll();
    assert.equal(word(1, PadWord.Flags) & 1, 0);
    assert.equal(word(2, PadWord.Flags) & 1, 1, 'the third player keeps its place');

    pads[1] = gamepad(1, 'Pad 1', [0]);
    driver.poll();
    assert.equal(word(1, PadWord.Buttons), HidButton.B);

    driver.settings.update({ preferredGamepad: { id: 'Pad 1', index: 1 } });
    driver.poll();
    assert.equal(word(0, PadWord.Buttons), HidButton.B);
    assert.equal(word(1, PadWord.Buttons), HidButton.A);
  });
});

test('each gamepad shows up as what it is unless a type is chosen', () => {
  const driver = new HidDriver(undefined, null);
  const type = (player) =>
    CONTROLLER_TYPES[((driver.pads.merged[player * PAD_WORDS + PadWord.Flags] >> PAD_TYPE_SHIFT) & 7) - 1];
  const pads = [
    gamepad(0, 'Pro Controller (STANDARD GAMEPAD Vendor: 057e Product: 2009)'),
    gamepad(1, '057e-2006-Joy-Con (L)'),
    gamepad(2, 'Some Pad (Vendor: 1234 Product: 2009)'),
  ];
  const target = new EventTarget();
  driver.attach(target);
  withGamepads(pads, () => {
    driver.poll();
    assert.deepEqual([type(0), type(1), type(2)], ['pro', 'joycon-left', 'auto']);
    driver.settings.update({ type: 'joycons' });
    assert.deepEqual([type(0), type(1)], ['joycons', 'joycons']);
  });
  driver.detach(target);
});

test('the player order follows the input to the next guest', () => {
  const driver = new HidDriver(undefined, null);
  const guest = (assignment) => ({
    memory: { buffer: new ArrayBuffer(4096) },
    ptr: 0,
    motionPtr: 1024,
    publish() {},
    publishMotion() {},
    packed: assignment,
    assignment() {
      return this.packed;
    },
    setAssignment(packed) {
      this.packed = packed;
    },
  });
  const applet = guest(0xfffff0f1);
  const game = guest(0xfffffff0);
  driver.bindTarget(applet);
  driver.trackAssignment();
  driver.bindTarget(null);
  driver.trackAssignment();
  driver.bindTarget(game);
  assert.equal(game.packed, 0xfffff0f1);
});
