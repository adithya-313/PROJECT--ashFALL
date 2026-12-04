// File: ui/src/pages/LivePage.tsx
// Purpose: The live decisions page. It loads the selected bank's newest decisions through the shared endpoint hook
// and draws whichever shared state the request is in.

import { PageHeading } from "@/components/PageHeading";
import { EndpointBody } from "@/components/states/EndpointBody";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchDecisions } from "@/api/engine/client";

/** The bank's newest decisions. */
export function LivePage() {
  const { bank } = useBank();
  const state = useEndpoint({
    key: `live:${bank}`,
    load: (signal) => fetchDecisions(bank, signal),
    isEmpty: (data) => data.decisions.length === 0,
  });

  return (
    <article>
      <PageHeading
        title="Live decisions"
        description="The bank's newest decisions as they arrive, read from the console API."
      />
      <EndpointBody
        state={state}
        label="decisions"
        emptyTitle="No decisions yet"
        emptyMessage="This bank has no stored decisions. The feed fills as the simulator writes them."
        countItems={(data) => data.decisions.length}
      />
    </article>
  );
}
