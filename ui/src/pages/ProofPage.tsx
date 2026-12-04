// File: ui/src/pages/ProofPage.tsx
// Purpose: The proof page. It loads the stored showcase rows from the read-only Testbed API through the shared
// endpoint hook and draws whichever shared state the request is in.

import { PageHeading } from "@/components/PageHeading";
import { EndpointBody } from "@/components/states/EndpointBody";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchShowcase } from "@/api/testbed/client";

/** The stored showcase results the Testbed has proved. */
export function ProofPage() {
  const { bank } = useBank();
  // The showcase rows do not depend on a bank. The bank is in the key so a bank switch reloads the page and clears
  // the previous numbers, like every other screen.
  const state = useEndpoint({
    key: `proof:${bank}`,
    load: (signal) => fetchShowcase(signal),
    isEmpty: (data) => data.levels.length === 0,
  });

  return (
    <article>
      <PageHeading
        title="Proof"
        description="The stored showcase results the Testbed has proved, read from the Testbed API."
      />
      <EndpointBody
        state={state}
        label="showcase levels"
        emptyTitle="No showcase results stored"
        emptyMessage="The Testbed API answered without any level result yet."
        countItems={(data) => data.levels.length}
      />
    </article>
  );
}
