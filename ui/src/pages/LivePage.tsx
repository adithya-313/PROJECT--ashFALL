// File: ui/src/pages/LivePage.tsx
// Purpose: The live decisions page. This commit draws the frame and heading; the endpoint wiring arrives with the
// shared data hook.

import { PageHeading } from "@/components/PageHeading";

/** The bank's newest decisions. */
export function LivePage() {
  return (
    <article>
      <PageHeading
        title="Live decisions"
        description="The bank's newest decisions as they arrive, read from the console API."
      />
      <p className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">ready</p>
    </article>
  );
}
