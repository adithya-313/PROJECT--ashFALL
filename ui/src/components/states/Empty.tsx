// File: ui/src/components/states/Empty.tsx
// Purpose: The shared empty state. It says what is missing in one sentence and never suggests that an error or a
// loading screen is still running.

import { Inbox } from "lucide-react";

/** Props of the empty state. */
interface EmptyProps {
  /** A short heading, for example "No decisions yet". */
  readonly title: string;
  /** One sentence explaining what would fill the page. */
  readonly message: string;
}

/** Shows that the request succeeded but carried nothing to display. */
export function Empty({ title, message }: EmptyProps) {
  return (
    <section role="status" className="rounded-panel border border-line bg-panel p-8">
      <Inbox aria-hidden="true" className="h-6 w-6 text-label" />
      <h2 className="mt-4 font-display text-lg font-medium text-ink">{title}</h2>
      <p className="mt-2 max-w-[60ch] text-sm text-muted">{message}</p>
    </section>
  );
}
