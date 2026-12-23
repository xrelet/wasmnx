import { useEffect, useState } from 'preact/hooks';
import { IconVolume } from '../ui/Icons';
import { playClick, roomNotices, type RoomNoticesSnapshot } from './room_notices.ts';
import './ldn_room_panel.css';

export function useRoomNotices(): RoomNoticesSnapshot {
  const [snapshot, setSnapshot] = useState(() => roomNotices.snapshot());
  useEffect(() => roomNotices.subscribe(setSnapshot), []);
  return snapshot;
}

export function RoomNoticeOverlay() {
  const { notices } = useRoomNotices();
  return (
    <ul class="room-notices" id="room-notices" aria-live="polite" aria-label="Room messages">
      {notices.map(({ id, name, text }) => (
        <li key={id}>
          <strong>{name}</strong> {text ?? 'is online'}
        </li>
      ))}
    </ul>
  );
}

export function RoomNoticeSettings() {
  const { overlay, sound } = useRoomNotices();
  return (
    <div class="sys-card" id="room-notice-settings">
      <h3 class="sys-heading">Room Messages</h3>
      <div class="sys-field-list">
        <label class="sys-toggle-row" htmlFor="chk-room-overlay">
          <div class="sys-toggle-copy">
            <span class="sys-field-label">Show Messages Over the Game</span>
            <span class="sys-field-desc">New chat messages appear in the corner for a few seconds.</span>
          </div>
          <input
            type="checkbox"
            id="chk-room-overlay"
            checked={overlay}
            onChange={(event) => roomNotices.configure({ overlay: event.currentTarget.checked })}
          />
        </label>
        <label class="sys-toggle-row" htmlFor="chk-room-sound">
          <div class="sys-toggle-copy">
            <span class="sys-field-label">Message Sound</span>
            <span class="sys-field-desc">A soft click when a message is sent or received.</span>
          </div>
          <button
            type="button"
            class="icon-btn"
            id="btn-room-sound-test"
            title="Play the message sound"
            aria-label="Play the message sound"
            onClick={playClick}
          >
            <IconVolume />
          </button>
          <input
            type="checkbox"
            id="chk-room-sound"
            checked={sound}
            onChange={(event) => roomNotices.configure({ sound: event.currentTarget.checked })}
          />
        </label>
      </div>
    </div>
  );
}
