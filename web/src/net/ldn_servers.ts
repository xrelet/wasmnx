// Room servers for local wireless play. The built-in server is this site itself; people can add
// their own (see ldn-server/) and pick which one new rooms use.

const STORAGE_KEY = 'wasmnx.ldnServers';
const MAX_SERVERS = 16;

export interface LdnServersSnapshot {
  readonly servers: readonly string[];
  // Address used for new rooms, or null for the built-in server.
  readonly active: string | null;
}

type ServerStorage = Pick<Storage, 'getItem' | 'setItem'>;

const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]']);

// Base address without a trailing slash, or null when a browser could not use it from this site.
export function normalizeServerUrl(raw: string): string | null {
  const text = raw.trim();
  if (!text) return null;
  let url: URL;
  try {
    url = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(text) ? text : `https://${text}`);
  } catch {
    return null;
  }
  const secure = url.protocol === 'https:' || (url.protocol === 'http:' && LOOPBACK_HOSTS.has(url.hostname));
  if (!secure || url.username || url.password) return null;
  return `${url.origin}${url.pathname.replace(/\/+$/, '')}`;
}

export function serverLabel(server: string | null): string {
  return server === null ? 'Built-in' : server.replace(/^https?:\/\//, '');
}

export class LdnServerStore {
  #storage: ServerStorage | null;
  #snapshot: LdnServersSnapshot = { servers: [], active: null };
  #listeners = new Set<(snapshot: LdnServersSnapshot) => void>();

  constructor(storage: ServerStorage | null) {
    this.#storage = storage;
    try {
      const saved = JSON.parse(storage?.getItem(STORAGE_KEY) ?? 'null') as {
        servers?: unknown;
        active?: unknown;
      } | null;
      const servers: string[] = [];
      for (const entry of Array.isArray(saved?.servers) ? saved.servers : []) {
        const url = typeof entry === 'string' ? normalizeServerUrl(entry) : null;
        if (url && !servers.includes(url) && servers.length < MAX_SERVERS) servers.push(url);
      }
      const active = typeof saved?.active === 'string' && servers.includes(saved.active) ? saved.active : null;
      this.#snapshot = { servers, active };
    } catch {
      // Unreadable storage leaves only the built-in server.
    }
  }

  snapshot(): LdnServersSnapshot {
    return this.#snapshot;
  }

  // Adds a server and selects it. Returns its address, or null when it is not usable.
  add(raw: string): string | null {
    const url = normalizeServerUrl(raw);
    if (!url) return null;
    const { servers } = this.#snapshot;
    if (!servers.includes(url) && servers.length >= MAX_SERVERS) return null;
    this.#commit({ servers: servers.includes(url) ? servers : [...servers, url], active: url });
    return url;
  }

  remove(url: string): void {
    const { servers, active } = this.#snapshot;
    this.#commit({ servers: servers.filter((s) => s !== url), active: active === url ? null : active });
  }

  select(url: string | null): void {
    if (url !== null && !this.#snapshot.servers.includes(url)) return;
    this.#commit({ servers: this.#snapshot.servers, active: url });
  }

  subscribe(listener: (snapshot: LdnServersSnapshot) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #commit(next: LdnServersSnapshot): void {
    this.#snapshot = next;
    try {
      this.#storage?.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage is optional.
    }
    for (const listener of this.#listeners) listener(next);
  }
}

function browserStorage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export const ldnServers = new LdnServerStore(browserStorage());

export async function checkLdnServer(server: string): Promise<boolean> {
  try {
    const res = await fetch(`${server}/ldn/ice`, { signal: AbortSignal.timeout(8000) });
    const body = (await res.json()) as { iceServers?: unknown };
    return res.ok && Array.isArray(body.iceServers);
  } catch {
    return false;
  }
}
