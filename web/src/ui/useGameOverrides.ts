import { useEffect, useState } from 'preact/hooks';
import { gameOverrides, type GameOverridesSnapshot } from '../runtime/game_overrides';

export function useGameOverrides(): GameOverridesSnapshot {
  const [snapshot, setSnapshot] = useState(() => gameOverrides.snapshot());
  useEffect(() => gameOverrides.subscribe(setSnapshot), []);
  return snapshot;
}
