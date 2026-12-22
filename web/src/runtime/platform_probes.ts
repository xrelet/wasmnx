// Browser platform checks that decide how the shell and the GPU backend behave.
// All synchronous checks are feature tests on globals; the WebGPU adapter query
// is the only async one and is cached after the first call.

export type FullscreenSupport = 'standard' | 'webkit' | 'none';

/** Browsers that get their own setup advice in the compatibility check. */
export type BrowserFamily = 'ios-webkit' | 'mac-safari' | 'firefox' | 'other';

export interface BrowserIdentity {
  userAgent: string;
  platform: string;
  maxTouchPoints: number;
}

export interface PlatformFeatureReport {
  webCodecs: boolean;
  gamepad: boolean;
  fullscreen: FullscreenSupport;
  orientationLock: boolean;
  wakeLock: boolean;
  webRtc: boolean;
  touch: boolean;
  hardwareConcurrency: number | null;
  deviceMemoryGiB: number | null;
  browser: BrowserFamily;
}

export const WEBGPU_FEATURES_OF_INTEREST = [
  'texture-compression-bc',
  'texture-compression-astc',
  'texture-compression-etc2',
  'float32-filterable',
  'float32-blendable',
  'depth32float-stencil8',
  'rg11b10ufloat-renderable',
  'depth-clip-control',
  'shader-f16',
] as const;

export const WEBGPU_LIMITS_OF_INTEREST = [
  'maxStorageBuffersPerShaderStage',
  'maxBindGroups',
  'maxColorAttachments',
  'maxVertexBuffers',
  'maxTextureDimension2D',
] as const;

export type WebGpuLimitName = (typeof WEBGPU_LIMITS_OF_INTEREST)[number];

export interface WebGpuAdapterReport {
  features: Record<string, boolean>;
  limits: Partial<Record<WebGpuLimitName, number>>;
  isFallbackAdapter: boolean;
}

interface WebkitFullscreenDocument {
  webkitFullscreenEnabled?: boolean;
}

interface WebkitFullscreenElement {
  webkitRequestFullscreen?: () => void;
}

interface DeviceMemoryNavigator {
  deviceMemory?: number;
}

// The user agent only picks the wording of advice; every capability decision
// still comes from the feature probes.
export function detectBrowserFamily({ userAgent, platform, maxTouchPoints }: BrowserIdentity): BrowserFamily {
  const iosDevice = /\b(iPhone|iPad|iPod)\b/.test(userAgent) || /^(iPhone|iPad|iPod)/.test(platform);
  const macPlatform = /^Mac/.test(platform) || (!platform && /\bMacintosh\b/.test(userAgent));
  // iPadOS requests desktop sites and then reports a Mac platform. Macs have no
  // touch screen, so more than one touch point means an iPad.
  if (iosDevice || (macPlatform && maxTouchPoints > 1)) {
    return 'ios-webkit';
  }
  if (/\bFirefox\/\d/.test(userAgent) && /\bGecko\/\d/.test(userAgent)) {
    return 'firefox';
  }
  if (
    macPlatform &&
    /\bVersion\/[\d.]+.*\bSafari\//.test(userAgent) &&
    !/\b(Chrome|Chromium|CriOS|Edg|EdgiOS|OPR|FxiOS)\//.test(userAgent)
  ) {
    return 'mac-safari';
  }
  return 'other';
}

export function detectFullscreenSupport(): FullscreenSupport {
  if (typeof document === 'undefined') {
    return 'none';
  }
  if (document.fullscreenEnabled) {
    return 'standard';
  }
  const doc = document as Document & WebkitFullscreenDocument;
  const el = document.documentElement as HTMLElement & WebkitFullscreenElement;
  if (doc.webkitFullscreenEnabled || typeof el.webkitRequestFullscreen === 'function') {
    return 'webkit';
  }
  return 'none';
}

export function probePlatformFeatures(): PlatformFeatureReport {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const orientation =
    typeof screen !== 'undefined' ? (screen.orientation as ScreenOrientation | undefined) : undefined;
  const coarse =
    typeof matchMedia === 'function' ? matchMedia('(pointer: coarse)').matches : false;
  const concurrency = nav && typeof nav.hardwareConcurrency === 'number' ? nav.hardwareConcurrency : null;
  const memory = nav ? (nav as Navigator & DeviceMemoryNavigator).deviceMemory : undefined;
  return {
    webCodecs: typeof VideoDecoder === 'function',
    gamepad: Boolean(nav && typeof nav.getGamepads === 'function'),
    fullscreen: detectFullscreenSupport(),
    orientationLock: Boolean(orientation && typeof (orientation as { lock?: unknown }).lock === 'function'),
    wakeLock: Boolean(nav && 'wakeLock' in nav),
    webRtc: typeof RTCPeerConnection === 'function',
    touch: coarse || Boolean(nav && nav.maxTouchPoints > 0),
    hardwareConcurrency: concurrency,
    deviceMemoryGiB: typeof memory === 'number' ? memory : null,
    browser: nav
      ? detectBrowserFamily({
          userAgent: nav.userAgent ?? '',
          platform: nav.platform ?? '',
          maxTouchPoints: nav.maxTouchPoints ?? 0,
        })
      : 'other',
  };
}

let adapterReport: Promise<WebGpuAdapterReport | null> | null = null;

export function probeWebGpuAdapter(): Promise<WebGpuAdapterReport | null> {
  if (adapterReport) {
    return adapterReport;
  }
  adapterReport = (async () => {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return null;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        return null;
      }
      const features: Record<string, boolean> = {};
      for (const name of WEBGPU_FEATURES_OF_INTEREST) {
        features[name] = adapter.features.has(name);
      }
      const limits: Partial<Record<WebGpuLimitName, number>> = {};
      const rawLimits = adapter.limits as unknown as Record<string, number | undefined>;
      for (const name of WEBGPU_LIMITS_OF_INTEREST) {
        const value = rawLimits[name];
        if (typeof value === 'number') {
          limits[name] = value;
        }
      }
      const info = (adapter as { info?: { isFallbackAdapter?: boolean } }).info;
      return { features, limits, isFallbackAdapter: Boolean(info?.isFallbackAdapter) };
    } catch {
      return null;
    }
  })();
  return adapterReport;
}
