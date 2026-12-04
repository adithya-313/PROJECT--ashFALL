// File: ui/src/pages/AccountPage.tsx
// Purpose: The account page. This commit draws the heading with the account id from the URL; the endpoint wiring
// arrives with the shared data hook.

import { useParams } from "react-router";

import { PageHeading } from "@/components/PageHeading";

/** Payment risk over time for one account. */
export function AccountPage() {
  const { accountId } = useParams<{ accountId: string }>();

  return (
    <article>
      <PageHeading
        title="Account"
        description="Payment risk over time for one account, sent and received, from the console API."
        detail={accountId ?? "no account id"}
      />
      <p className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">ready</p>
    </article>
  );
}
