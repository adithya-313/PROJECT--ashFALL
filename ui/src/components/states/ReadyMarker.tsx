// File: ui/src/components/states/ReadyMarker.tsx
// Purpose: What a page shows once its endpoint answered with data. This round draws the shared "ready" marker and
// the number of loaded items, which is enough to prove the data reached the page; the charts arrive in later rounds.

/** Props of the ready marker. */
interface ReadyMarkerProps {
  /** What was loaded, for example "decisions". */
  readonly label: string;
  /** How many items the answer carried. */
  readonly count: number;
}

/** Shows that the page's endpoint answered with data. */
export function ReadyMarker({ label, count }: ReadyMarkerProps) {
  return (
    <section className="rounded-panel border border-line bg-panel p-6">
      <p className="text-sm text-muted">ready</p>
      <p className="mt-3 font-mono text-2xl text-ink" data-testid="ready-count">
        {count}
      </p>
      <p className="mt-1 text-sm text-label">{label} loaded from the API</p>
    </section>
  );
}
