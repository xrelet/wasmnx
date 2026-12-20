import { useEffect, useState } from 'preact/hooks';
import type { WebAppletSession } from '../runtime/emulator_host';
import { IconClose } from './Icons';

export interface WebAppletModalProps {
  session: WebAppletSession;
  onComplete: (exitReason: number, lastUrl: string) => void;
}

function normalizeHttpUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed.includes('://') ? trimmed : `https://${trimmed}`);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.toString();
    }
  } catch {
    return null;
  }
  return null;
}

export function WebAppletModal({ session, onComplete }: WebAppletModalProps) {
  const [urlInput, setUrlInput] = useState<string>(
    () => session.initialUrl || (session.documentPath ? `offline://${session.documentPath}` : ''),
  );
  const [activeUrl, setActiveUrl] = useState<string | null>(() =>
    normalizeHttpUrl(session.initialUrl),
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onComplete(1, activeUrl ?? session.initialUrl);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeUrl, onComplete, session.initialUrl]);

  const isStandalone = session.callerSlotId === null;

  const handleNavigate = (event: Event): void => {
    event.preventDefault();
    const safe = normalizeHttpUrl(urlInput);
    if (safe) {
      setActiveUrl(safe);
    }
  };

  return (
    <div
      class="sysmodal-backdrop"
      id="web-applet-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="web-applet-title"
    >
      <div class="webapplet-shell">
        <header class="sysmodal-header">
          <div>
            <h2 class="sysmodal-title" id="web-applet-title">
              {session.label}
            </h2>
            <p class="sys-meta">
              {session.shimName} · Program {session.programIdHex}
            </p>
          </div>
          <div class="sys-actions">
            {activeUrl && (
              <a
                href={activeUrl}
                target="_blank"
                rel="noopener noreferrer"
                class="btn"
              >
                Open Tab
              </a>
            )}
            <button
              type="button"
              class="btn btn-primary"
              id="btn-web-applet-done"
              onClick={() => onComplete(0, activeUrl ?? session.initialUrl)}
            >
              Return
            </button>
            <button
              type="button"
              class="icon-btn"
              id="btn-web-applet-close"
              aria-label="Close web applet"
              title="Close (Esc)"
              onClick={() => onComplete(1, activeUrl ?? session.initialUrl)}
            >
              <IconClose size={18} />
            </button>
          </div>
        </header>

        <form class="webapplet-bar" onSubmit={handleNavigate}>
          <input
            type="text"
            class="setting-input webapplet-url-input"
            aria-label="Web applet URL"
            placeholder="https://example.com"
            value={urlInput}
            readOnly={!isStandalone}
            onInput={(event) => setUrlInput((event.currentTarget as HTMLInputElement).value)}
          />
          {isStandalone && (
            <button type="submit" class="btn">
              Go
            </button>
          )}
        </form>

        <div class="webapplet-viewport">
          {activeUrl ? (
            <iframe
              class="webapplet-frame"
              title={session.label}
              src={activeUrl}
              sandbox="allow-scripts allow-forms allow-same-origin"
              referrerPolicy="no-referrer"
            />
          ) : (
            <div class="webapplet-placeholder">
              <h3 class="sys-heading">
                {session.documentPath
                  ? 'Offline Switch HTML Document'
                  : 'Switch Web Browser Applet'}
              </h3>
              <p class="sys-meta">
                {session.documentPath
                  ? `Document path: ${session.documentPath}`
                  : isStandalone
                    ? 'Enter an https:// URL above to browse inside the sandboxed Switch Web Applet bridge, or click Return to exit.'
                    : 'No external URL was supplied by the calling title. Click Return to send WebCommonReturnValue back to the caller.'}
              </p>
              {session.callbackUrl && (
                <p class="sys-meta mono-val">Callback URL: {session.callbackUrl}</p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
