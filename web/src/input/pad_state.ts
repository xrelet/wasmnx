// Input state shared by every source. Sources write integers into a lane, commit() merges the lanes
// into one state per player, and that state is mirrored into the heap of the guest that has input.
// The heap layout matches HostPadState in src/runtime/services/services.hpp.

export const PAD_PLAYERS = 8;
export const PAD_WORDS = 8;

export const PadWord = { Buttons: 0, LX: 1, LY: 2, RX: 3, RY: 4, Flags: 5 } as const;

export const PAD_FLAG_CONNECTED = 1 << 0;
export const PAD_FLAG_HOME = 1 << 1;
/** Bits 4 to 6 hold the controller type, counted from 1. */
export const PAD_TYPE_SHIFT = 4;
/** The buttons come from a real single Joy-Con, so the guest must not remap them. */
export const PAD_FLAG_SINGLE_JOYCON = 1 << 7;

// Later lanes win when several sources move the same stick.
export const PadLane = { Keyboard: 0, Touch: 1, Pad: 2 } as const;
export type PadLane = (typeof PadLane)[keyof typeof PadLane];
const LANE_COUNT = 3;

export const STICK_MAX = 32767;

/** The guest that receives input. publish() turns the state in its heap into HID samples. */
export interface PadTarget {
  readonly memory: { readonly buffer: ArrayBufferLike };
  readonly ptr: number;
  publish(): void;
}

export class PadState {
  /** Unmerged input, addressed with laneOffset(). */
  readonly lanes = new Int32Array(PAD_PLAYERS * LANE_COUNT * PAD_WORDS);
  /** Merged state, PAD_WORDS per player. */
  readonly merged = new Int32Array(PAD_PLAYERS * PAD_WORDS);
  #typeFlags = new Int32Array(PAD_PLAYERS);
  #target: PadTarget | null = null;
  #heap: Int32Array | null = null;

  static laneOffset(player: number, lane: PadLane): number {
    return (player * LANE_COUNT + lane) * PAD_WORDS;
  }

  clearLane(player: number, lane: PadLane): void {
    const base = PadState.laneOffset(player, lane);
    this.lanes.fill(0, base, base + PAD_WORDS);
  }

  /** Sets what a player's controller shows up as, as an index into CONTROLLER_TYPES. */
  setControllerType(player: number, index: number, singleJoyCon = false): void {
    this.#typeFlags[player] =
      ((index + 1) << PAD_TYPE_SHIFT) | (singleJoyCon ? PAD_FLAG_SINGLE_JOYCON : 0);
    this.commit(player, true);
  }

  /** Merges a player's lanes. With publish set, a change becomes a guest sample right away. */
  commit(player: number, publish: boolean): boolean {
    const lanes = this.lanes;
    let buttons = 0;
    let flags = this.#typeFlags[player]!;
    let lx = 0;
    let ly = 0;
    let rx = 0;
    let ry = 0;
    let base = player * LANE_COUNT * PAD_WORDS;
    for (let lane = 0; lane < LANE_COUNT; lane += 1, base += PAD_WORDS) {
      buttons |= lanes[base]!;
      flags |= lanes[base + 5]!;
      if (lanes[base + 1] !== 0 || lanes[base + 2] !== 0) {
        lx = lanes[base + 1]!;
        ly = lanes[base + 2]!;
      }
      if (lanes[base + 3] !== 0 || lanes[base + 4] !== 0) {
        rx = lanes[base + 3]!;
        ry = lanes[base + 4]!;
      }
    }
    const merged = this.merged;
    const at = player * PAD_WORDS;
    if (
      merged[at] === buttons &&
      merged[at + 1] === lx &&
      merged[at + 2] === ly &&
      merged[at + 3] === rx &&
      merged[at + 4] === ry &&
      merged[at + 5] === flags
    ) {
      return false;
    }
    merged[at] = buttons;
    merged[at + 1] = lx;
    merged[at + 2] = ly;
    merged[at + 3] = rx;
    merged[at + 4] = ry;
    merged[at + 5] = flags;
    const target = this.#target;
    if (target) {
      const heap = this.#refreshHeap(target);
      for (let i = at; i < at + PAD_WORDS; i += 1) heap[i] = merged[i]!;
      if (publish) target.publish();
    }
    return true;
  }

  /** Moves input to another guest, or to none. The previous one is left with neutral input. */
  bind(target: PadTarget | null): void {
    if (target === this.#target) {
      if (target) this.#refreshHeap(target);
      return;
    }
    if (this.#target) this.#refreshHeap(this.#target).fill(0);
    this.#target = target;
    this.#heap = null;
    if (target) this.#refreshHeap(target).set(this.merged);
  }

  // Growing the memory replaces its buffer, and a detached view would drop writes.
  #refreshHeap(target: PadTarget): Int32Array {
    const buffer = target.memory.buffer;
    if (!this.#heap || this.#heap.buffer !== buffer) {
      this.#heap = new Int32Array(buffer, target.ptr, PAD_PLAYERS * PAD_WORDS);
    }
    return this.#heap;
  }
}
