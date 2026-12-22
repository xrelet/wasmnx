import { DurableObject } from 'cloudflare:workers';
import { MemoryRoomStore, handleSignal, parseSignalRequest } from '../web/ldn_signal_core.mjs';
import { createLdnHandler } from './handler.mjs';

// One object per room. Members poll every few seconds, which keeps the object and its state in
// memory for as long as the room is in use.
export class LdnRoom extends DurableObject {
  #store = new MemoryRoomStore();

  signal(body) {
    return handleSignal(this.#store, body);
  }
}

export default {
  fetch(request, env) {
    const signal = async (body) => {
      let room;
      try {
        ({ room } = parseSignalRequest(body));
      } catch (err) {
        return { status: err.status ?? 400, body: { error: err.code ?? 'bad-request' } };
      }
      return env.LDN_ROOM.get(env.LDN_ROOM.idFromName(room)).signal(body);
    };
    return createLdnHandler({ signal, env })(request);
  },
};
