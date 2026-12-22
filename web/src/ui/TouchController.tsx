import { useEffect, useRef } from 'preact/hooks';
import type { VirtualPadState } from '../input/hid_driver';
import { TouchPadController } from '../input/touch_pad';
import { IconHome } from './Icons';

export interface TouchControllerProps {
  haptics: boolean;
  onInput: (state: VirtualPadState) => void;
}

interface PadButtonProps {
  name: string;
  label: string;
  class?: string;
  group?: string;
}

function PadButton({ name, label, class: extra, group }: PadButtonProps) {
  return (
    <div
      class={`touch-btn ${extra ?? ''}`.trim()}
      data-control="button"
      data-button={name}
      data-group={group}
    >
      {label}
    </div>
  );
}

// On-screen Switch controller for touch devices. It is a pointer surface only:
// keyboard and gamepad players already have direct mappings, so the overlay
// stays out of the accessibility tree.
export function TouchController({ haptics, onInput }: TouchControllerProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const controllerRef = useRef<TouchPadController | null>(null);
  const onInputRef = useRef(onInput);
  onInputRef.current = onInput;
  const hapticsRef = useRef(haptics);
  hapticsRef.current = haptics;

  useEffect(() => {
    const root = rootRef.current;
    if (!root) {
      return;
    }
    const controller = new TouchPadController(root, (state) => onInputRef.current(state), {
      haptics: hapticsRef.current,
    });
    controller.attach();
    controllerRef.current = controller;
    return () => {
      controller.detach();
      controllerRef.current = null;
    };
  }, []);

  useEffect(() => {
    controllerRef.current?.setHaptics(haptics);
  }, [haptics]);

  return (
    <div class="touch-controller" id="touch-controller" ref={rootRef} aria-hidden="true">
      <div class="touch-shoulders is-left">
        <PadButton name="ZL" label="ZL" class="touch-shoulder" />
        <PadButton name="L" label="L" class="touch-shoulder" />
      </div>
      <div class="touch-shoulders is-right">
        <PadButton name="R" label="R" class="touch-shoulder" />
        <PadButton name="ZR" label="ZR" class="touch-shoulder" />
      </div>

      <div class="touch-stick is-left" data-control="stick" data-stick="left">
        <div class="touch-stick-knob" />
      </div>

      <div class="touch-dpad" data-control="dpad">
        <span class="touch-dpad-arm is-up" data-dir="up" />
        <span class="touch-dpad-arm is-left" data-dir="left" />
        <span class="touch-dpad-arm is-right" data-dir="right" />
        <span class="touch-dpad-arm is-down" data-dir="down" />
      </div>

      <div class="touch-face">
        <PadButton name="X" label="X" class="is-x" group="face" />
        <PadButton name="Y" label="Y" class="is-y" group="face" />
        <PadButton name="A" label="A" class="is-a" group="face" />
        <PadButton name="B" label="B" class="is-b" group="face" />
      </div>

      <div class="touch-stick is-right" data-control="stick" data-stick="right">
        <div class="touch-stick-knob" />
      </div>

      <div class="touch-system">
        <PadButton name="Minus" label="−" class="touch-small" />
        <div class="touch-btn touch-small touch-home" data-control="button" data-button="Home">
          <IconHome size={18} />
        </div>
        <PadButton name="Plus" label="+" class="touch-small" />
      </div>
    </div>
  );
}
