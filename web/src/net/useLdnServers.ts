import { useEffect, useState } from 'preact/hooks';
import { ldnServers, type LdnServersSnapshot } from './ldn_servers.ts';

export function useLdnServers(): LdnServersSnapshot {
  const [snapshot, setSnapshot] = useState(() => ldnServers.snapshot());
  useEffect(() => ldnServers.subscribe(setSnapshot), []);
  return snapshot;
}
