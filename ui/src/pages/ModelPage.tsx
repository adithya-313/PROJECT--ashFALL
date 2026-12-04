// File: ui/src/pages/ModelPage.tsx
// Purpose: The model page. It loads the saved Level 18 files through the shared endpoint hook and draws whichever
// shared state the request is in.

import { PageHeading } from "@/components/PageHeading";
import { EndpointBody } from "@/components/states/EndpointBody";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchModel } from "@/api/engine/client";

/** The saved model comparison, calibration and reason codes. */
export function ModelPage() {
  const { bank } = useBank();
  // The model files do not depend on a bank, but the bank is part of the key so switching banks reloads the page
  // and clears the previous numbers, exactly like every other screen.
  const state = useEndpoint({
    key: `model:${bank}`,
    load: (signal) => fetchModel(signal),
    isEmpty: (data) => Object.keys(data).length === 0,
  });

  return (
    <article>
      <PageHeading
        title="Model"
        description="The saved Level 18 comparison, calibration, hidden depth and reason codes, unchanged."
      />
      <EndpointBody
        state={state}
        label="model sections"
        emptyTitle="No model files"
        emptyMessage="The API answered without any saved model section to show."
        countItems={(data) => Object.keys(data).length}
      />
    </article>
  );
}
