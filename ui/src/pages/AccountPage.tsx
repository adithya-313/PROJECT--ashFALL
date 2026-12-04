// File: ui/src/pages/AccountPage.tsx
// Purpose: The account page. It loads one account's payment risk page for the selected bank through the shared
// endpoint hook and draws whichever shared state the request is in.

import { useParams } from "react-router";

import { PageHeading } from "@/components/PageHeading";
import { EndpointBody } from "@/components/states/EndpointBody";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchAccount } from "@/api/engine/client";

/** Payment risk over time for one account. */
export function AccountPage() {
  const { accountId } = useParams<{ accountId: string }>();
  const { bank } = useBank();
  // The route only matches with an account id. An empty one still asks the API, which answers 404 and lands on the
  // unavailable state instead of pretending to know an account.
  const requestedAccount = accountId ?? "";

  const state = useEndpoint({
    key: `account:${bank}:${requestedAccount}`,
    load: (signal) => fetchAccount(bank, requestedAccount, signal),
    isEmpty: (data) =>
      data.sent.length === 0 &&
      data.received.length === 0 &&
      data.labels.length === 0 &&
      data.recent_payments.length === 0,
  });

  return (
    <article>
      <PageHeading
        title="Account"
        description="Payment risk over time for one account, sent and received, from the console API."
        detail={requestedAccount}
      />
      <EndpointBody
        state={state}
        label="account payments"
        emptyTitle="Nothing recorded for this account"
        emptyMessage="This bank holds no payments or labels for the account in the URL."
        countItems={(data) => data.sent.length + data.received.length}
      />
    </article>
  );
}
