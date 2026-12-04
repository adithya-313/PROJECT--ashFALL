// File: ui/src/pages/ExperimentPage.tsx
// Purpose: The experiment page. No endpoint exists yet, so the page says plainly when the lab arrives instead of
// pretending to load something.

import { FlaskConical } from "lucide-react";

import { PageHeading } from "@/components/PageHeading";

/** The experiment lab, which arrives in Part 28u. */
export function ExperimentPage() {
  return (
    <article>
      <PageHeading
        title="Experiment lab"
        description="Where a replay is designed and run against the stored world."
      />
      <section className="rounded-panel border border-line bg-panel p-8">
        <FlaskConical aria-hidden="true" className="h-6 w-6 text-violet" />
        <h2 className="mt-4 font-display text-lg font-medium text-ink">The lab arrives in Part 28u</h2>
        <p className="mt-2 max-w-[60ch] text-sm text-muted">
          This page is deliberately empty. The experiment lab has no endpoint yet, and it will not show made-up
          results in the meantime.
        </p>
      </section>
    </article>
  );
}
