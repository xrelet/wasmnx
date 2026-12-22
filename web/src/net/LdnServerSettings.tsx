import { useState } from 'preact/hooks';
import { checkLdnServer, ldnServers, serverLabel } from './ldn_servers.ts';
import { useLdnServers } from './useLdnServers.ts';

type Reachability = 'checking' | 'ok' | 'failed';

const REACHABILITY_LABELS: Record<Reachability, string> = {
  checking: 'Checking',
  ok: 'Online',
  failed: 'Not reachable',
};

export function LdnServerSettings() {
  const { servers, active } = useLdnServers();
  const [draft, setDraft] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<Record<string, Reachability>>({});

  const check = (url: string) => {
    setStatus((s) => ({ ...s, [url]: 'checking' }));
    void checkLdnServer(url).then((ok) => setStatus((s) => ({ ...s, [url]: ok ? 'ok' : 'failed' })));
  };

  const add = () => {
    const url = ldnServers.add(draft);
    if (!url) {
      setError('Enter an address that starts with https://');
      return;
    }
    setDraft('');
    setError(null);
    check(url);
  };

  return (
    <div class="sys-card" id="ldn-server-settings">
      <h3 class="sys-heading">Room Servers</h3>
      <p class="sys-meta">
        A room server helps players find each other. The selected one is used for new rooms, and invite links include it.
      </p>
      <ul class="ldn-server-list">
        {[null, ...servers].map((url) => (
          <li key={url ?? 'built-in'}>
            <label>
              <input
                type="radio"
                name="ldn-server"
                checked={active === url}
                onChange={() => {
                  ldnServers.select(url);
                  if (url) check(url);
                }}
              />
              <span>{serverLabel(url)}</span>
            </label>
            {url && status[url] && (
              <span class={`ldn-server-status is-${status[url]}`} role="status">
                {REACHABILITY_LABELS[status[url]]}
              </span>
            )}
            {url && (
              <button
                type="button"
                class="btn"
                aria-label={`Remove ${serverLabel(url)}`}
                onClick={() => ldnServers.remove(url)}
              >
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
      <form
        class="ldn-server-add"
        onSubmit={(event) => {
          event.preventDefault();
          add();
        }}
      >
        <input
          id="ldn-server-input"
          class="ldn-room-input ldn-server-input"
          type="text"
          inputMode="url"
          value={draft}
          placeholder="https://ldn.example.com"
          aria-label="Room server address"
          autoComplete="off"
          spellcheck={false}
          onInput={(event) => {
            setDraft((event.target as HTMLInputElement).value);
            setError(null);
          }}
        />
        <button type="submit" class="btn btn-primary" id="btn-ldn-server-add" disabled={!draft.trim()}>
          Add Server
        </button>
      </form>
      {error && (
        <p class="ldn-room-error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
