import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import { accountPictureUrl } from '../runtime/system_settings.ts';
import type { LdnBridgeSnapshot, LdnEmuSource } from './ldn_bridge.ts';
import { ipToString } from './ldn_frame.ts';
import { normalizeServerUrl, serverLabel } from './ldn_servers.ts';
import { LdnSession, describeLdnError, type LdnTransportKind } from './ldn_session.ts';
import { CHAT_MAX_TEXT, type RoomChatSnapshot } from './room_chat.ts';
import { roomNotices } from './room_notices.ts';
import { normalizeRoomCode, randomRoomCode } from './transport.ts';
import { useLdnServers } from './useLdnServers.ts';
import './ldn_room_panel.css';

export interface RoomFriend {
  id: number;
  name: string;
  titleId: string | null;
  // What the friend says about the game, for titles that are not in the library here.
  game: string | null;
  icon: string | null;
  avatar: string | null;
}

export interface RoomTitle {
  name: string;
  icon: string | null;
}

interface LdnRoomPanelProps {
  // Room members also appear as online friends in the system's own friend list.
  host: LdnEmuSource & {
    setRoomFriends(friends: readonly RoomFriend[]): void;
    notifyFriendOnline(id: number): boolean;
    findTitle(titleId: string): RoomTitle | null;
  };
  // Shown to the other players in the room. Pictures are base64 JPEGs.
  playerName: string;
  avatar: string | null;
  gameName: string | null;
  titleId: string | null;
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

interface Invite {
  room: string | null;
  kind: LdnTransportKind;
  // Room server named by the link, or null for the built-in one.
  server: string | null;
}

function readInvite(): Invite {
  if (typeof window === 'undefined') return { room: null, kind: 'webrtc', server: null };
  const params = new URLSearchParams(window.location.search);
  const room = normalizeRoomCode(params.get('room') ?? '');
  const kind: LdnTransportKind = params.get('ldn') === 'tabs' ? 'broadcast-channel' : 'webrtc';
  return { room, kind, server: normalizeServerUrl(params.get('server') ?? '') };
}

function inviteLink({ room, kind, server }: LdnSession): string {
  const url = new URL(window.location.href);
  url.search = '';
  url.searchParams.set('room', room);
  if (kind === 'broadcast-channel') url.searchParams.set('ldn', 'tabs');
  if (server) url.searchParams.set('server', server);
  return url.toString();
}

const EMPTY_CHAT: RoomChatSnapshot = { profiles: new Map(), messages: [] };

function Picture({ image }: { image: string | null }) {
  return <img class="ldn-room-picture" src={accountPictureUrl(image)} alt="" />;
}

export function LdnRoomPanel({ host, playerName, avatar, gameName, titleId }: LdnRoomPanelProps) {
  const initial = useRef(readInvite());
  const servers = useLdnServers();
  // A link's server is used for that room without adding it to the saved list.
  const [invite, setInvite] = useState(initial.current.room ? initial.current : null);
  const server = invite ? invite.server : servers.active;
  const [open, setOpen] = useState(initial.current.room !== null);
  const [code, setCode] = useState(initial.current.room ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [session, setSession] = useState<LdnSession | null>(null);
  const [snap, setSnap] = useState<LdnBridgeSnapshot | null>(null);
  const [chat, setChat] = useState<RoomChatSnapshot>(EMPTY_CHAT);
  const [seen, setSeen] = useState(0);
  const [draft, setDraft] = useState('');
  const chatLog = useRef<HTMLOListElement | null>(null);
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
        const next = await LdnSession.join({ room, kind, source: host, server });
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
    [host, kind, server],
  );

  // Rooms between tabs stay on this device. Online ones wait for Join, below the IP address notice.
  useEffect(() => {
    if (initial.current.room && kind === 'broadcast-channel') void join(initial.current.room);
  }, []);

  useEffect(() => {
    if (!session) {
      setSnap(null);
      setChat(EMPTY_CHAT);
      return;
    }
    const unsubscribe = session.subscribe(setSnap);
    const unsubscribeChat = session.chat.subscribe(setChat);
    const onUnload = () => session.leave();
    // A page restored from the browser's cache comes back without its connections.
    const onRestore = (event: PageTransitionEvent) => {
      if (event.persisted) void join(session.room);
    };
    window.addEventListener('pagehide', onUnload);
    window.addEventListener('pageshow', onRestore);
    return () => {
      unsubscribe();
      unsubscribeChat();
      window.removeEventListener('pagehide', onUnload);
      window.removeEventListener('pageshow', onRestore);
      session.leave();
    };
  }, [session]);

  useEffect(() => {
    if (!session) return;
    session.chat.knowsTitle = (id) => host.findTitle(id) !== null;
    const icon = titleId ? (host.findTitle(titleId)?.icon ?? null) : null;
    session.chat.setProfile({ name: playerName, avatar, game: gameName, titleId, icon });
  }, [session, host, playerName, avatar, gameName, titleId]);

  const peers = snap?.peers;
  const announced = useRef(new Set<string>());
  useEffect(() => {
    host.setRoomFriends(
      (peers ?? []).flatMap(({ id, ip }) => {
        const profile = chat.profiles.get(id);
        if (!ip) return [];
        const { titleId = null, game = null, icon = null, avatar = null } = profile ?? {};
        return [{ id: ip, name: profile?.name || 'Player', titleId, game, icon, avatar }];
      }),
    );
    const online = new Set<string>();
    for (const { id, ip } of peers ?? []) {
      const profile = chat.profiles.get(id);
      if (!ip || !profile?.name) continue;
      online.add(id);
      if (announced.current.has(id)) continue;
      // The system's own notification needs the overlay applet, which Low-End mode leaves out.
      if (!host.notifyFriendOnline(ip)) roomNotices.online(profile.name);
    }
    announced.current = online;
  }, [host, peers, chat.profiles]);
  useEffect(() => () => host.setRoomFriends([]), [host]);

  const lastMessage = chat.messages[chat.messages.length - 1]?.id ?? 0;
  const shown = useRef(0);
  useEffect(() => {
    for (const { id, peerId, name, text } of chat.messages) {
      if (id > shown.current) roomNotices.message(peerId === null ? 'You' : name || 'Player', text);
    }
    shown.current = lastMessage;
  }, [lastMessage]);
  useEffect(() => {
    if (!open) return;
    setSeen(lastMessage);
    chatLog.current?.scrollTo({ top: chatLog.current.scrollHeight });
  }, [open, lastMessage]);
  const unread = open ? 0 : chat.messages.filter((m) => m.id > seen && m.peerId !== null).length;

  const leave = useCallback(() => {
    session?.leave();
    setSession(null);
    setCopied(false);
    setInvite(null);
    setSeen(0);
  }, [session]);

  const copyInvite = useCallback(() => {
    if (!session) return;
    void navigator.clipboard?.writeText(inviteLink(session)).then(
      () => setCopied(true),
      () => setCopied(false),
    );
  }, [session]);

  const peerCount = snap?.peers.length ?? 0;
  const waiting = snap?.waiting ?? [];
  const newcomers = waiting.filter(({ state }) => state !== 'reconnecting');
  const transportError = snap?.transport.state === 'error' ? snap.transport.message : null;

  return (
    <div class="ldn-room" data-state={session ? 'joined' : 'idle'}>
      <button
        type="button"
        class="status-seg"
        id="ldn-room-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        Local play
        {session && <span class="ldn-room-badge" id="ldn-peer-count">{peerCount + 1}</span>}
        {unread > 0 && (
          <span class="ldn-room-badge is-unread" id="ldn-unread" aria-label={`${unread} unread messages`}>
            {unread}
          </span>
        )}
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
              {invite ? (
                <button
                  type="button"
                  class="ldn-room-button ldn-room-secondary"
                  onClick={() => {
                    setInvite(null);
                    setCode('');
                  }}
                >
                  Use another room
                </button>
              ) : (
                <button
                  type="button"
                  class="ldn-room-button ldn-room-secondary"
                  id="ldn-room-create"
                  disabled={busy}
                  onClick={() => void join(randomRoomCode())}
                >
                  Create a new room
                </button>
              )}
              {kind === 'webrtc' && (
                <>
                  <p class="ldn-room-hint" id="ldn-room-server">
                    Room server: <strong>{serverLabel(server)}</strong>
                  </p>
                  <p class="ldn-room-notice" id="ldn-room-notice">
                    Local play and chat are peer to peer. Your IP address can be visible to everyone in
                    the room and to the room server. Players also see your profile name, picture and
                    current game. Only join rooms with people you trust.
                  </p>
                </>
              )}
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
                    <Picture image={avatar} />
                    <span class="ldn-room-player">You</span>
                    <code>{ipToString(snap.self.ip)}</code>
                  </li>
                )}
                {snap?.peers.map((peer) => {
                  const profile = chat.profiles.get(peer.id);
                  const title = profile?.titleId ? host.findTitle(profile.titleId) : null;
                  const game = title?.name ?? profile?.game;
                  const gameIcon = title?.icon ?? profile?.icon;
                  const broken = waiting.some(({ id }) => id === peer.id);
                  return (
                    <li key={peer.id}>
                      <Picture image={profile?.avatar ?? null} />
                      <span class="ldn-room-player">
                        {profile?.name || 'Player'}
                        {broken && <small>Reconnecting</small>}
                        {!broken && game && <small>{game}</small>}
                      </span>
                      {gameIcon && <Picture image={gameIcon} />}
                      <code>{ipToString(peer.ip)}</code>
                    </li>
                  );
                })}
                {newcomers.map((peer) => (
                  <li key={peer.id} class="is-waiting">
                    <span class="ldn-room-player">
                      Player
                      <small>{peer.state === 'blocked' ? 'Could not connect, trying again' : 'Connecting'}</small>
                    </span>
                    <code>{ipToString(peer.ip)}</code>
                  </li>
                ))}
              </ul>
              {newcomers.some(({ state }) => state === 'blocked') && (
                <p class="ldn-room-notice" id="ldn-room-blocked">
                  A network between you and this player blocks direct connections. This is common with mobile data, VPNs
                  and public Wi-Fi. Try the same Wi-Fi or another network.
                </p>
              )}
              {peerCount === 0 && newcomers.length === 0 && <p class="ldn-room-hint">Waiting for others to join this room.</p>}
              {snap && (snap.stats.framesIn > 0 || snap.stats.framesOut > 0) && (
                <p class="ldn-room-hint" id="ldn-room-traffic">
                  Packets sent {snap.stats.framesOut}, received {snap.stats.framesIn}
                </p>
              )}
              <ol class="ldn-chat-log" id="ldn-chat-log" ref={chatLog} aria-label="Room chat" aria-live="polite">
                {chat.messages.map((message) => (
                  <li key={message.id} class={message.peerId === null ? 'is-self' : undefined}>
                    <strong>{message.peerId === null ? 'You' : message.name || 'Player'}</strong> {message.text}
                  </li>
                ))}
              </ol>
              <form
                class="ldn-room-row"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (session.chat.say(draft)) setDraft('');
                }}
              >
                <input
                  id="ldn-chat-input"
                  class="ldn-room-input ldn-chat-input"
                  value={draft}
                  maxLength={CHAT_MAX_TEXT}
                  autoComplete="off"
                  placeholder="Message the room"
                  aria-label="Message the room"
                  onInput={(event) => setDraft((event.target as HTMLInputElement).value)}
                />
                <button type="submit" class="ldn-room-button" id="ldn-chat-send" disabled={!draft.trim()}>
                  Send
                </button>
              </form>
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
