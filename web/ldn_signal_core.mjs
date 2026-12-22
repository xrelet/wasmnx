// Room signaling for local wireless play (dependency free). Used by the Vite dev middleware
// (in-memory store), the Cloudflare Pages Function in functions/ldn (R2 store) and the
// self-hosted room server in ldn-server.
//
// POST /ldn/signal {room, peer, out?: [{to, kind, data}], leave?: true}
//   -> {you: {id, ip}, peers: [{id, ip}], inbox: [{from, kind, data}]}
// Each call refreshes the caller's presence; peers that stop polling expire. Addresses are
// handed out per room from 10.114.0.1 upward so they never collide.

export const LDN_SUBNET = 0x0a720000;
export const ROOM_PEER_LIMIT = 8;
export const PEER_TTL_MS = 20_000;
export const MAIL_TTL_MS = 60_000;
export const MAILBOX_LIMIT = 32;
export const MAX_MESSAGE_BYTES = 32 * 1024;
export const MAX_OUT_PER_REQUEST = 16;
export const MAX_BODY_BYTES = 256 * 1024;

const ROOM_RE = /^[A-Za-z0-9_-]{4,32}$/;
const PEER_RE = /^[A-Za-z0-9_-]{8,64}$/;
const KIND_RE = /^[a-z-]{1,16}$/;

export class SignalError extends Error {
  constructor(status, code) {
    super(code);
    this.status = status;
    this.code = code;
  }
}

export function parseSignalRequest(body) {
  if (!body || typeof body !== 'object') throw new SignalError(400, 'bad-request');
  const { room, peer } = body;
  if (typeof room !== 'string' || !ROOM_RE.test(room)) throw new SignalError(400, 'bad-request');
  if (typeof peer !== 'string' || !PEER_RE.test(peer)) throw new SignalError(400, 'bad-request');
  const out = [];
  if (body.out !== undefined) {
    if (!Array.isArray(body.out) || body.out.length > MAX_OUT_PER_REQUEST) {
      throw new SignalError(400, 'bad-request');
    }
    for (const msg of body.out) {
      if (
        !msg ||
        typeof msg.to !== 'string' ||
        !PEER_RE.test(msg.to) ||
        typeof msg.kind !== 'string' ||
        !KIND_RE.test(msg.kind) ||
        typeof msg.data !== 'string' ||
        msg.data.length > MAX_MESSAGE_BYTES
      ) {
        throw new SignalError(400, 'bad-request');
      }
      out.push({ to: msg.to, kind: msg.kind, data: msg.data });
    }
  }
  return { room: room.toUpperCase(), peer, out, leave: body.leave === true };
}

export function emptyRoomState() {
  return { v: 1, peers: {}, mail: {} };
}

function allocateIp(state) {
  const used = new Set(Object.values(state.peers).map((p) => p.ip));
  for (let host = 1; host < 0xfffe; host += 1) {
    const ip = (LDN_SUBNET + host) >>> 0;
    if ((host & 0xff) === 0 || (host & 0xff) === 0xff) continue;
    if (!used.has(ip)) return ip;
  }
  throw new SignalError(409, 'room-full');
}

function vacuum(state, now) {
  for (const [id, peer] of Object.entries(state.peers)) {
    if (now - peer.seen > PEER_TTL_MS) {
      delete state.peers[id];
      delete state.mail[id];
    }
  }
  for (const [id, box] of Object.entries(state.mail)) {
    const fresh = box.filter((m) => now - m.at <= MAIL_TTL_MS);
    if (fresh.length === 0 || !state.peers[id]) delete state.mail[id];
    else state.mail[id] = fresh;
  }
}

// Pure state transition. Returns the new state (null when the room is empty) and the reply.
export function applySignal(prev, req, now) {
  const state = prev ? structuredClone(prev) : emptyRoomState();
  vacuum(state, now);
  if (req.leave) {
    delete state.peers[req.peer];
    delete state.mail[req.peer];
    for (const other of Object.keys(state.peers)) {
      const box = state.mail[other] ?? [];
      box.push({ from: req.peer, kind: 'bye', data: '', at: now });
      state.mail[other] = box.slice(-MAILBOX_LIMIT);
    }
    const empty = Object.keys(state.peers).length === 0;
    return { state: empty ? null : state, reply: { you: null, peers: [], inbox: [] } };
  }
  let self = state.peers[req.peer];
  if (!self) {
    if (Object.keys(state.peers).length >= ROOM_PEER_LIMIT) throw new SignalError(409, 'room-full');
    self = { ip: allocateIp(state), joined: now, seen: now };
    state.peers[req.peer] = self;
  }
  self.seen = now;
  for (const msg of req.out) {
    if (msg.to === req.peer || !state.peers[msg.to]) continue;
    const box = state.mail[msg.to] ?? [];
    box.push({ from: req.peer, kind: msg.kind, data: msg.data, at: now });
    state.mail[msg.to] = box.slice(-MAILBOX_LIMIT);
  }
  const inbox = (state.mail[req.peer] ?? []).map(({ from, kind, data }) => ({ from, kind, data }));
  delete state.mail[req.peer];
  const peers = Object.entries(state.peers)
    .sort((a, b) => a[1].joined - b[1].joined)
    .map(([id, p]) => ({ id, ip: p.ip }));
  return { state, reply: { you: { id: req.peer, ip: self.ip }, peers, inbox } };
}

// Store contract: get(room) -> {state, version}; put(room, state, version) -> boolean (false on
// a concurrent write); remove(room, version).
export class MemoryRoomStore {
  #rooms = new Map();

  async get(room) {
    const entry = this.#rooms.get(room);
    return entry ? { state: entry.state, version: entry.version } : { state: null, version: null };
  }

  async put(room, state, version) {
    const entry = this.#rooms.get(room);
    if ((entry?.version ?? null) !== version) return false;
    this.#rooms.set(room, { state, version: (entry?.version ?? 0) + 1 });
    return true;
  }

  async remove(room, version) {
    const entry = this.#rooms.get(room);
    if (entry && entry.version === version) this.#rooms.delete(room);
  }

  // Drops rooms whose players all stopped polling.
  sweep(now = Date.now()) {
    for (const [room, { state }] of this.#rooms) {
      if (Object.values(state.peers).every((peer) => now - peer.seen > PEER_TTL_MS)) {
        this.#rooms.delete(room);
      }
    }
  }

  get size() {
    return this.#rooms.size;
  }
}

// R2 bucket store. Writes are conditional on the etag read before, so two peers polling the
// same room at once cannot drop each other's messages.
export class R2RoomStore {
  #bucket;

  constructor(bucket) {
    this.#bucket = bucket;
  }

  #key(room) {
    return `ldn-rooms/${room}.json`;
  }

  async get(room) {
    const obj = await this.#bucket.get(this.#key(room));
    if (!obj) return { state: null, version: null };
    return { state: await obj.json(), version: obj.etag };
  }

  async put(room, state, version) {
    const options = { httpMetadata: { contentType: 'application/json' } };
    if (version) options.onlyIf = { etagMatches: version };
    const result = await this.#bucket.put(this.#key(room), JSON.stringify(state), options);
    return result !== null;
  }

  async remove(room) {
    await this.#bucket.delete(this.#key(room));
  }
}

export async function handleSignal(store, body, now = Date.now()) {
  let req;
  try {
    req = parseSignalRequest(body);
  } catch (err) {
    return errorReply(err);
  }
  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      const { state, version } = await store.get(req.room);
      const next = applySignal(state, req, now);
      if (next.state === null) {
        if (version !== null) await store.remove(req.room, version);
        return { status: 200, body: next.reply };
      }
      if (await store.put(req.room, next.state, version)) return { status: 200, body: next.reply };
    } catch (err) {
      return errorReply(err);
    }
  }
  return { status: 503, body: { error: 'busy' } };
}

function errorReply(err) {
  if (err instanceof SignalError) return { status: err.status, body: { error: err.code } };
  return { status: 500, body: { error: 'internal' } };
}

export const DEFAULT_ICE_SERVERS = [
  { urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] },
];

// TURN relays help the few peers behind symmetric NATs. With TURN_KEY_ID and
// TURN_KEY_API_TOKEN set, short-lived Cloudflare Realtime TURN credentials are added.
export async function resolveIceServers(env = {}, fetchFn = globalThis.fetch) {
  const keyId = env.TURN_KEY_ID;
  const token = env.TURN_KEY_API_TOKEN;
  if (!keyId || !token || typeof fetchFn !== 'function') return DEFAULT_ICE_SERVERS;
  try {
    const res = await fetchFn(
      `https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(keyId)}/credentials/generate-ice-servers`,
      {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ ttl: 3600 }),
      },
    );
    if (!res.ok) return DEFAULT_ICE_SERVERS;
    const body = await res.json();
    const servers = Array.isArray(body.iceServers) ? body.iceServers : body.iceServers ? [body.iceServers] : [];
    return servers.length > 0 ? [...DEFAULT_ICE_SERVERS, ...servers] : DEFAULT_ICE_SERVERS;
  } catch {
    return DEFAULT_ICE_SERVERS;
  }
}
