// File: ui/src/pages/ProofPage.tsx
// Purpose: The proof page. This commit draws the frame and heading; the endpoint wiring arrives with the shared
// data hook.

import { PageHeading } from "@/components/PageHeading";

/** The stored showcase results the Testbed has proved. */
export function ProofPage() {
  return (
    <article>
      <PageHeading
        title="Proof"
        description="The stored showcase results the Testbed has proved, read from the Testbed API."
      />
      <p className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">ready</p>
    </article>
  );
}
