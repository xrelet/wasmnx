import { useEffect, useLayoutEffect, useRef } from 'preact/hooks';
import type { VirtualPadState } from '../input/hid_driver';
import {
  clampTouchOffset,
  fitPicture,
  type TouchGroup,
  type TouchLayouts,
  type TouchOffset,
  type TouchOrientation,
} from '../input/touch_layout';
import { TouchPadController } from '../input/touch_pad';
import { IconHome } from './Icons';
import { cameraSide } from './immersive';

export interface TouchControllerProps {
  haptics: boolean;
  layouts: TouchLayouts;
  /** Landscape: shrink the picture to the free space between the controls. */
  shrinkPicture: boolean;
  /** The controls are dragged around instead of sent to the game. */
  editing: boolean;
  onInput: (state: VirtualPadState) => void;
  onMove: (orientation: TouchOrientation, group: TouchGroup, offset: TouchOffset) => void;
}

/** Same condition as the portrait rules in the stylesheet. */
export function touchOrientation(): TouchOrientation {
  return window.matchMedia('(orientation: portrait)').matches ? 'portrait' : 'landscape';
}

/** Moves a control by an offset in pixels and returns the offset that fits. */
function placeGroup(root: HTMLElement, el: HTMLElement, wanted: TouchOffset): TouchOffset {
  const box = { left: el.offsetLeft, top: el.offsetTop, width: el.offsetWidth, height: el.offsetHeight };
  const offset = clampTouchOffset(wanted, box, root.clientWidth, root.clientHeight);
  el.style.translate = `${offset.x}px ${offset.y}px`;
  return offset;
}

function applyLayout(root: HTMLElement, layouts: TouchLayouts): void {
  const layout = layouts[touchOrientation()];
  for (const el of root.querySelectorAll<HTMLElement>('[data-move]')) {
    const offset = layout[el.dataset.move as TouchGroup];
    if (offset) {
      placeGroup(root, el, { x: offset.x * root.clientWidth, y: offset.y * root.clientHeight });
    } else {
      el.style.translate = '';
    }
  }
}

/** Fits the picture between the controls and the toolbar, or lets it fill the frame again. */
function placePicture(root: HTMLElement, shrink: boolean): void {
  const frame = root.parentElement;
  if (!frame) return;
  const area = root.getBoundingClientRect();
  const boxes = [...frame.querySelectorAll('[data-move], .play-toolbar')].map((el) => {
    const box = el.getBoundingClientRect();
    return { left: box.left - area.left, top: box.top - area.top, width: box.width, height: box.height };
  });
  const picture =
    shrink && touchOrientation() === 'landscape' ? fitPicture(area.width, area.height, boxes) : null;
  frame.toggleAttribute('data-shrunk', picture !== null);
  for (const side of ['left', 'top', 'width', 'height'] as const) {
    if (picture) {
      frame.style.setProperty(`--picture-${side}`, `${picture[side]}px`);
    } else {
      frame.style.removeProperty(`--picture-${side}`);
    }
  }
}

/** Lets one finger at a time drag a control. Returns a function that stops it. */
function enableDragging(
  root: HTMLElement,
  onDragged: () => void,
  onMove: TouchControllerProps['onMove'],
): () => void {
  let drag: { id: number; el: HTMLElement; x: number; y: number; start: TouchOffset; offset: TouchOffset } | null =
    null;
  const onDown = (event: PointerEvent): void => {
    event.preventDefault();
    const el = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-move]') : null;
    if (drag || !el) return;
    const [x = 0, y = 0] = el.style.translate.split(' ').map((part) => Number.parseFloat(part) || 0);
    drag = { id: event.pointerId, el, x: event.clientX, y: event.clientY, start: { x, y }, offset: { x, y } };
    el.toggleAttribute('data-dragging', true);
    root.setPointerCapture(event.pointerId);
  };
  const onDrag = (event: PointerEvent): void => {
    if (drag?.id !== event.pointerId) return;
    const wanted = { x: drag.start.x + event.clientX - drag.x, y: drag.start.y + event.clientY - drag.y };
    drag.offset = placeGroup(root, drag.el, wanted);
    onDragged();
  };
  const onEnd = (event: PointerEvent): void => {
    if (drag?.id !== event.pointerId) return;
    const { el, start, offset } = drag;
    drag = null;
    el.removeAttribute('data-dragging');
    if (offset.x === start.x && offset.y === start.y) return;
    onMove(touchOrientation(), el.dataset.move as TouchGroup, {
      x: offset.x / root.clientWidth,
      y: offset.y / root.clientHeight,
    });
  };
  root.addEventListener('pointerdown', onDown);
  root.addEventListener('pointermove', onDrag);
  root.addEventListener('pointerup', onEnd);
  root.addEventListener('pointercancel', onEnd);
  return () => {
    root.removeEventListener('pointerdown', onDown);
    root.removeEventListener('pointermove', onDrag);
    root.removeEventListener('pointerup', onEnd);
    root.removeEventListener('pointercancel', onEnd);
    drag?.el.removeAttribute('data-dragging');
  };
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
export function TouchController({
  haptics,
  layouts,
  shrinkPicture,
  editing,
  onInput,
  onMove,
}: TouchControllerProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const controllerRef = useRef<TouchPadController | null>(null);
  const onInputRef = useRef(onInput);
  onInputRef.current = onInput;
  const hapticsRef = useRef(haptics);
  hapticsRef.current = haptics;

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root) {
      return;
    }
    if (editing) {
      return enableDragging(root, () => placePicture(root, shrinkPicture), onMove);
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
  }, [editing, onMove, shrinkPicture]);

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root) {
      return;
    }
    const update = (): void => {
      root.dataset.camera = cameraSide() ?? '';
      applyLayout(root, layouts);
      placePicture(root, shrinkPicture);
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(root);
    // Turning a phone from one side to the other changes no sizes.
    window.addEventListener('orientationchange', update);
    return () => {
      observer.disconnect();
      window.removeEventListener('orientationchange', update);
      placePicture(root, false);
    };
  }, [layouts, shrinkPicture, editing]);

  useEffect(() => {
    controllerRef.current?.setHaptics(haptics);
  }, [haptics]);

  return (
    <div
      class={`touch-controller ${editing ? 'is-editing' : ''}`.trim()}
      id="touch-controller"
      ref={rootRef}
      aria-hidden="true"
    >
      <div class="touch-shoulders is-left" data-move="left-shoulders">
        <PadButton name="ZL" label="ZL" class="touch-shoulder" />
        <PadButton name="L" label="L" class="touch-shoulder" />
      </div>
      <div class="touch-shoulders is-right" data-move="right-shoulders">
        <PadButton name="R" label="R" class="touch-shoulder" />
        <PadButton name="ZR" label="ZR" class="touch-shoulder" />
      </div>

      <div class="touch-stick is-left" data-move="left-stick" data-control="stick" data-stick="left">
        <div class="touch-stick-knob" />
      </div>

      <div class="touch-dpad" data-move="dpad" data-control="dpad">
        <span class="touch-dpad-arm is-up" data-dir="up" />
        <span class="touch-dpad-arm is-left" data-dir="left" />
        <span class="touch-dpad-arm is-right" data-dir="right" />
        <span class="touch-dpad-arm is-down" data-dir="down" />
      </div>

      <div class="touch-face" data-move="face">
        <PadButton name="X" label="X" class="is-x" group="face" />
        <PadButton name="Y" label="Y" class="is-y" group="face" />
        <PadButton name="A" label="A" class="is-a" group="face" />
        <PadButton name="B" label="B" class="is-b" group="face" />
      </div>

      <div class="touch-stick is-right" data-move="right-stick" data-control="stick" data-stick="right">
        <div class="touch-stick-knob" />
      </div>

      <div class="touch-system" data-move="system">
        <PadButton name="Minus" label="−" class="touch-small" />
        <div class="touch-btn touch-small touch-home" data-control="button" data-button="Home">
          <IconHome size={18} />
        </div>
        <PadButton name="Plus" label="+" class="touch-small" />
      </div>
    </div>
  );
}
