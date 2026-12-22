import { useEffect, useState } from 'preact/hooks';
import { featureFlags, type FeatureFlagsSnapshot } from '../runtime/feature_flags';

export function useFeatureFlags(): FeatureFlagsSnapshot {
  const [snapshot, setSnapshot] = useState(() => featureFlags.snapshot());
  useEffect(() => featureFlags.subscribe(setSnapshot), []);
  return snapshot;
}
