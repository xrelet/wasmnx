import { encodeProfileAvatarJpeg, MAX_AVATAR_JPEG_BYTES } from '../runtime/avatar_encoder.ts';
import { base64ToBytes } from '../runtime/base64.ts';

// Profile pictures and game icons, sent in parts over the text channel when the other side asks.

export type RoomImageKind = 'avatar' | 'icon';

const PART_SIZE = 16_000;
const MAX_BASE64 = Math.ceil(MAX_AVATAR_JPEG_BYTES / 3) * 4;
const MAX_PARTS = Math.ceil(MAX_BASE64 / PART_SIZE);
const MAX_SIDE = 1024;
const MAX_SENDS = 3;

export function imageKey(image: string | null): string | null {
  if (!image || image.length > MAX_BASE64) return null;
  let a = 0x811c9dc5;
  let b = 0x9e3779b9;
  for (let i = 0; i < image.length; i += 1) {
    const c = image.charCodeAt(i);
    a = Math.imul(a ^ c, 0x01000193);
    b = Math.imul(b ^ c, 0x85ebca6b);
  }
  return [a, b, image.length].map((n) => (n >>> 0).toString(16)).join('-');
}

export function cleanImageKey(value: unknown): string | null {
  return typeof value === 'string' && /^[0-9a-f-]{1,40}$/.test(value) ? value : null;
}

/** Width and height from the header, so that an oversized picture is never decoded. */
export function jpegSize(bytes: Uint8Array): [number, number] | null {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let at = 2;
  while (at + 9 < bytes.length && bytes[at] === 0xff) {
    const marker = bytes[at + 1]!;
    const word = (i: number) => (bytes[at + i]! << 8) | bytes[at + i + 1]!;
    const isFrame = marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isFrame) return [word(7), word(5)];
    at += 2 + word(2);
  }
  return null;
}

/** Pictures from peers are drawn again, so games and applets only ever decode our own JPEG. */
export async function redrawImage(base64: string): Promise<string | null> {
  try {
    const bytes = base64ToBytes(base64);
    const size = jpegSize(bytes);
    if (!size || size.some((side) => side === 0 || side > MAX_SIDE)) return null;
    return (await encodeProfileAvatarJpeg(new Blob([bytes], { type: 'image/jpeg' }))).base64;
  } catch {
    return null;
  }
}

interface Incoming {
  key: string;
  parts: string[];
}

/** The pictures exchanged with one peer. */
export class PeerImages {
  #incoming = new Map<RoomImageKind, Incoming>();
  #sends = new Map<string, number>();

  /** Starts to expect a picture. Returns the request for it. */
  request(kind: RoomImageKind, key: string): string {
    this.#incoming.set(kind, { key, parts: [] });
    return JSON.stringify({ t: 'get', kind, key });
  }

  cancel(kind: RoomImageKind): void {
    this.#incoming.delete(kind);
  }

  /** Takes one part and returns the whole picture after the last one. */
  receive(message: { kind?: unknown; key?: unknown; at?: unknown; of?: unknown; data?: unknown }): {
    kind: RoomImageKind;
    key: string;
    image: string;
  } | null {
    const kind = message.kind as RoomImageKind;
    const incoming = this.#incoming.get(kind);
    if (!incoming || incoming.key !== message.key) return null;
    const { parts, key } = incoming;
    const { at, of, data } = message;
    const valid =
      at === parts.length &&
      typeof of === 'number' &&
      of <= MAX_PARTS &&
      typeof data === 'string' &&
      data.length <= PART_SIZE;
    if (!valid) {
      this.#incoming.delete(kind);
      return null;
    }
    parts.push(data);
    if (parts.length < of) return null;
    this.#incoming.delete(kind);
    return { kind, key, image: parts.join('') };
  }

  /** Messages that carry the picture, or none when this peer asked for it too often. */
  parts(kind: RoomImageKind, key: string, image: string): string[] {
    const sends = this.#sends.get(key) ?? 0;
    if (sends >= MAX_SENDS) return [];
    this.#sends.set(key, sends + 1);
    const of = Math.ceil(image.length / PART_SIZE);
    return Array.from({ length: of }, (_, at) =>
      JSON.stringify({ t: 'part', kind, key, at, of, data: image.slice(at * PART_SIZE, (at + 1) * PART_SIZE) }),
    );
  }
}

export const MAX_PART_PAYLOAD = PART_SIZE + 200;
