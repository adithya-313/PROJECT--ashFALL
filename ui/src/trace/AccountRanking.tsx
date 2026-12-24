// File: ui/src/trace/AccountRanking.tsx
// Purpose: The accounts of a trace in the API's order: the most stolen money still present first, the most recently
// reached first among equals. In a large trace this list is the way to an account that the picture has no room for.

import { formatIstDateTime, formatRupees } from "@/lib/format";
import { amountOf } from "@/lib/trace";
import type { Rule, TraceAccount, TraceProposal } from "@/lib/trace";

/** The most accounts listed; the picture still shows all of them. */
const MOST_LISTED = 25;

interface AccountRankingProps {
  readonly accounts: readonly TraceAccount[];
  readonly proposals: readonly TraceProposal[];
  readonly rule: Rule;
  readonly picked: string | null;
  readonly onPick: (id: string) => void;
}

/** The ranked accounts. A row picks its account in the picture. */
export function AccountRanking({ accounts, proposals, rule, picked, onPick }: AccountRankingProps) {
  const held = new Map(proposals.map((proposal) => [proposal.account_id, proposal.held_paise]));
  return (
    <section className="box mt-5 overflow-hidden" aria-label="Where to look first">
      <h2 className="border-b border-line px-5 py-3.5 font-display text-section text-ink">Where to look first</h2>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm" data-testid="trace-ranking">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="px-5 py-2 font-medium">Rank</th>
              <th className="px-2 py-2 font-medium">Account</th>
              <th className="px-2 py-2 text-right font-medium">Still there</th>
              <th className="px-2 py-2 text-right font-medium">Held</th>
              <th className="px-5 py-2 text-right font-medium">Last reached</th>
            </tr>
          </thead>
          <tbody>
            {accounts.slice(0, MOST_LISTED).map((account) => {
              const id = `account:${account.account_id}`;
              return (
                <tr
                  key={account.account_id}
                  data-testid="ranked-account"
                  className={`cursor-pointer border-b border-line-subtle last:border-b-0 hover:bg-ink/5 ${picked === id ? "bg-raised" : ""}`}
                  onClick={() => onPick(id)}
                >
                  <td className="px-5 py-1 font-mono text-muted">{account.rank}</td>
                  <td className="px-2 py-1">
                    <button type="button" className="min-h-11 cursor-pointer break-all text-left font-mono text-ink">
                      {account.account_id}
                    </button>
                  </td>
                  <td className="whitespace-nowrap px-2 py-1 text-right font-mono text-ink">{formatRupees(amountOf(account.present, rule))}</td>
                  <td className="whitespace-nowrap px-2 py-1 text-right font-mono text-ink">{formatRupees(held.get(account.account_id) ?? 0)}</td>
                  <td className="whitespace-nowrap px-5 py-1 text-right text-small text-muted">{formatIstDateTime(account.last_traced_at)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {accounts.length > MOST_LISTED ? (
        <p className="border-t border-line px-5 py-3 text-small text-label">
          Showing the first {MOST_LISTED} of {accounts.length} accounts. The picture has all of them.
        </p>
      ) : null}
    </section>
  );
}
