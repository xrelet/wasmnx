import { useEffect, useRef, useState } from 'preact/hooks';
import type { TourSection, TourStep } from '../runtime/tour';

function overlaps(a: DOMRect, b: DOMRect): boolean {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}

export interface TourProps {
  steps: readonly TourStep[];
  onShowSection: (section: TourSection) => void;
  onClose: () => void;
}

export function Tour({ steps, onShowSection, onClose }: TourProps) {
  const [index, setIndex] = useState(0);
  const [atTop, setAtTop] = useState(false);
  const cardRef = useRef<HTMLElement | null>(null);
  const nextRef = useRef<HTMLButtonElement | null>(null);
  const step = steps[index];
  const isLast = index === steps.length - 1;

  useEffect(() => {
    if (!step) return;
    onShowSection(step.section);
    nextRef.current?.focus({ preventScroll: true });
    setAtTop(false);
    let target: Element | null = null;
    // The section has to render before its elements can be found.
    const timer = window.setTimeout(() => {
      for (const selector of step.targets) {
        target = document.querySelector(selector);
        if (target) break;
      }
      target?.classList.add('is-tour-target');
      target?.scrollIntoView({ block: 'center' });
      const card = cardRef.current?.getBoundingClientRect();
      if (target && card) setAtTop(overlaps(target.getBoundingClientRect(), card));
    }, 60);
    return () => {
      window.clearTimeout(timer);
      target?.classList.remove('is-tour-target');
    };
  }, [step, onShowSection]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  if (!step) return null;
  return (
    <section
      ref={cardRef}
      class={`tour ${atTop ? 'is-top' : ''}`.trim()}
      id="tour"
      role="dialog"
      aria-labelledby="tour-title"
      aria-describedby="tour-text"
    >
      <h2 class="sys-heading" id="tour-title">
        {step.title}
      </h2>
      <p class="tour-text" id="tour-text" aria-live="polite">
        {step.text}
      </p>
      <div class="tour-actions">
        <span class="sys-meta">
          {index + 1} of {steps.length}
        </span>
        {!isLast && (
          <button type="button" class="btn" id="btn-tour-skip" onClick={onClose}>
            Skip
          </button>
        )}
        {index > 0 && (
          <button type="button" class="btn" id="btn-tour-back" onClick={() => setIndex(index - 1)}>
            Back
          </button>
        )}
        <button
          ref={nextRef}
          type="button"
          class="btn btn-primary"
          id="btn-tour-next"
          onClick={() => (isLast ? onClose() : setIndex(index + 1))}
        >
          {isLast ? 'Done' : 'Next'}
        </button>
      </div>
    </section>
  );
}
