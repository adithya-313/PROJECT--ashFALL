// File: ui/src/components/states/Loading.tsx
// Purpose: The shared loading state: one sentence and a quiet skeleton, with animation only when the reader has not
// asked for reduced motion.

/** Props of the loading state. */
interface LoadingProps {
  /** What is being loaded, for example "decisions". */
  readonly label: string;
}

/** Shows that a request is in flight. */
export function Loading({ label }: LoadingProps) {
  return (
    <section role="status" aria-live="polite" className="rounded-panel border border-line bg-panel p-6">
      <p className="text-sm text-muted">Loading {label}…</p>
      <div aria-hidden="true" className="mt-4 space-y-3 motion-safe:animate-pulse">
        <div className="h-3 w-2/3 rounded-full bg-raised" />
        <div className="h-3 w-1/2 rounded-full bg-raised" />
        <div className="h-3 w-3/5 rounded-full bg-raised" />
      </div>
    </section>
  );
}
