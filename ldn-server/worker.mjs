import { DurableObject } from 'cloudflare:workers';
import { MemoryRoomStore, handleSignal, signalDurableRoom } from '../web/ldn_signal_core.mjs';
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
    const signal = (body) => signalDurableRoom(env.LDN_ROOM, body);
    return createLdnHandler({ signal, env })(request);
  },
};
