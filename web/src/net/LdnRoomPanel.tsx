import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { LdnBridgeSnapshot, LdnEmuSource } from './ldn_bridge.ts';
import { ipToString } from './ldn_frame.ts';
import { LdnSession, describeLdnError, type LdnTransportKind } from './ldn_session.ts';
import { normalizeRoomCode, randomRoomCode } from './transport.ts';
import './ldn_room_panel.css';

interface LdnRoomPanelProps {
  host: LdnEmuSource;
}

const LDN_STATE_LABELS: Record<number, string> = {
  0: 'No local session yet',
  1: 'Ready for local play',
  2: 'Opening a session',
  3: 'Hosting a session',
  4: 'Looking for sessions',
  5: 'Joined a session',
  6: 'Local wireless error',
};

function readUrlRoom(): { room: string | null; kind: LdnTransportKind } {
  if (typeof window === 'undefined') return { room: null, kind: 'webrtc' };
  const params = new URLSearchParams(window.location.search);
  const room = normalizeRoomCode(params.get('room') ?? '');
  const kind: LdnTransportKind = params.get('ldn') === 'tabs' ? 'broadcast-channel' : 'webrtc';
  return { room, kind };
}

function inviteLink(room: string, kind: LdnTransportKind): string {
  const url = new URL(window.location.href);
  url.search = '';
  url.searchParams.set('room', room);
  if (kind === 'broadcast-channel') url.searchParams.set('ldn', 'tabs');
  return url.toString();
}

export function LdnRoomPanel({ host }: LdnRoomPanelProps) {
  const initial = useRef(readUrlRoom());
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState(initial.current.room ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [session, setSession] = useState<LdnSession | null>(null);
  const [snap, setSnap] = useState<LdnBridgeSnapshot | null>(null);
  const kind = initial.current.kind;
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const join = useCallback(
    async (raw: string) => {
      const room = normalizeRoomCode(raw);
      if (!room) {
        setError('Room codes use 4 to 32 letters or digits.');
        return;
      }
      setBusy(true);
      setError(null);
      try {
        const next = await LdnSession.join({ room, kind, source: host });
        if (!mounted.current) {
          next.leave();
          return;
        }
        setSession(next);
        setCode(room);
      } catch (err) {
        setError(describeLdnError(err));
      } finally {
        setBusy(false);
      }
    },
    [host, kind],
  );

  useEffect(() => {
    if (initial.current.room) void join(initial.current.room);
  }, [join]);

  useEffect(() => {
    if (!session) {
      setSnap(null);
      return;
    }
    const unsubscribe = session.subscribe(setSnap);
    const onUnload = () => session.leave();
    window.addEventListener('pagehide', onUnload);
    return () => {
      unsubscribe();
      window.removeEventListener('pagehide', onUnload);
      session.leave();
    };
  }, [session]);

  const leave = useCallback(() => {
    session?.leave();
    setSession(null);
    setCopied(false);
  }, [session]);

  const copyInvite = useCallback(() => {
    if (!session) return;
    void navigator.clipboard?.writeText(inviteLink(session.room, session.kind)).then(
      () => setCopied(true),
      () => setCopied(false),
    );
  }, [session]);

  const peerCount = snap?.peers.length ?? 0;
  const transportError = snap?.transport.state === 'error' ? snap.transport.message : null;

  return (
    <div class="ldn-room" data-state={session ? 'joined' : 'idle'}>
      <button
        type="button"
        class="ldn-room-toggle"
        id="ldn-room-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        Local play
        {session && <span class="ldn-room-badge" id="ldn-peer-count">{peerCount + 1}</span>}
      </button>
      {open && (
        <section class="ldn-room-panel" id="ldn-room-panel" aria-label="Local play room">
          {!session ? (
            <form
              class="ldn-room-form"
              onSubmit={(event) => {
                event.preventDefault();
                void join(code);
              }}
            >
              <p class="ldn-room-hint">
                Play local wireless games with friends in other browsers. Everyone joins the same room,
                then uses the game's local play menu.
              </p>
              <label class="ldn-room-label" for="ldn-room-code">
                Room code
              </label>
              <div class="ldn-room-row">
                <input
                  id="ldn-room-code"
                  class="ldn-room-input"
                  value={code}
                  maxLength={32}
                  autoComplete="off"
                  spellcheck={false}
                  onInput={(event) => setCode((event.target as HTMLInputElement).value.toUpperCase())}
                />
                <button type="submit" class="ldn-room-button" id="ldn-room-join" disabled={busy || !code.trim()}>
                  Join
                </button>
              </div>
              <button
                type="button"
                class="ldn-room-button ldn-room-secondary"
                id="ldn-room-create"
                disabled={busy}
                onClick={() => void join(randomRoomCode())}
              >
                Create a new room
              </button>
            </form>
          ) : (
            <div class="ldn-room-joined">
              <div class="ldn-room-row ldn-room-title">
                <span>
                  Room <strong id="ldn-room-name">{session.room}</strong>
                </span>
                <button type="button" class="ldn-room-button ldn-room-secondary" onClick={copyInvite}>
                  {copied ? 'Link copied' : 'Copy invite link'}
                </button>
              </div>
              <p class="ldn-room-status" id="ldn-room-status">
                {snap && !snap.attached ? 'Start a game to use the room' : LDN_STATE_LABELS[snap?.ldnState ?? 0]}
              </p>
              <ul class="ldn-room-peers" id="ldn-room-peers">
                {snap && (
                  <li>
                    <span>You</span>
                    <code>{ipToString(snap.self.ip)}</code>
                  </li>
                )}
                {snap?.peers.map((peer) => (
                  <li key={peer.id}>
                    <span>Player</span>
                    <code>{ipToString(peer.ip)}</code>
                  </li>
                ))}
              </ul>
              {peerCount === 0 && <p class="ldn-room-hint">Waiting for others to join this room.</p>}
              {snap && (snap.stats.framesIn > 0 || snap.stats.framesOut > 0) && (
                <p class="ldn-room-hint" id="ldn-room-traffic">
                  Packets sent {snap.stats.framesOut}, received {snap.stats.framesIn}
                </p>
              )}
              <button type="button" class="ldn-room-button ldn-room-secondary" id="ldn-room-leave" onClick={leave}>
                Leave room
              </button>
            </div>
          )}
          {(error || transportError) && (
            <p class="ldn-room-error" role="alert">
              {error ?? 'Connection to the room server was interrupted. Retrying.'}
            </p>
          )}
        </section>
      )}
    </div>
  );
}
