// File: ui/src/pages/PastRunsPage.tsx
// Purpose: The past runs page. No endpoint exists yet, so the page says plainly when it arrives instead of
// pretending to load something.

import { History } from "lucide-react";

import { PageHeading } from "@/components/PageHeading";

/** The past runs page, which arrives in Part 28u. */
export function PastRunsPage() {
  return (
    <article>
      <PageHeading
        title="Past runs"
        description="The runs the Testbed has recorded, read back later."
      />
      <section className="rounded-panel border border-line bg-panel p-8">
        <History aria-hidden="true" className="h-6 w-6 text-violet" />
        <h2 className="mt-4 font-display text-lg font-medium text-ink">Past runs arrive in Part 28u</h2>
        <p className="mt-2 max-w-[60ch] text-sm text-muted">
          This page is deliberately empty. Past runs have no endpoint yet, and it will not show made-up
          results in the meantime.
        </p>
      </section>
    </article>
  );
}