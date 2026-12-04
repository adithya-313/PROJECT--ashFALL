// File: ui/src/pages/ModelPage.tsx
// Purpose: The model page. This commit draws the frame and heading; the endpoint wiring arrives with the shared
// data hook.

import { PageHeading } from "@/components/PageHeading";

/** The saved model comparison, calibration and reason codes. */
export function ModelPage() {
  return (
    <article>
      <PageHeading
        title="Model"
        description="The saved Level 18 comparison, calibration, hidden depth and reason codes, unchanged."
      />
      <p className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">ready</p>
    </article>
  );
}
