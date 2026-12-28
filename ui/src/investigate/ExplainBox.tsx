// File: ui/src/investigate/ExplainBox.tsx
// Purpose: The facts box of the Investigate screen. A model decision asks POST /explain and shows the fact board; a
// rules decision shows its stored reason codes; an explanation the API refuses shows the API's own reason.

import { Link } from "react-router";

import { postExplain } from "@/api/engine/client";
import type { DecisionDetailResponse, ExplainResponse } from "@/api/engine/client";
import { useEndpoint } from "@/hooks/useEndpoint";

import { FactBoard } from "./FactBoard";

/** The box heading with its body. */
function Box({ title, children }: { readonly title: string; readonly children: React.ReactNode }) {
  return (
    <section className="box overflow-hidden">
      <h2 className="border-b border-line px-5 py-3.5 font-display text-section text-ink">{title}</h2>
      {children}
    </section>
  );
}

function ModelFacts({ bank, paymentId }: { readonly bank: string; readonly paymentId: string }) {
  const state = useEndpoint<ExplainResponse>({
    key: `explain:${bank}:${paymentId}`,
    load: (signal) => postExplain(bank, paymentId, signal),
    isEmpty: () => false,
  });
  if (state.kind !== "ready") {
    return (
      <Box title="The facts behind the score">
        <p className="p-5 text-sm text-muted">
          {state.kind === "loading" ? "Working out what moved the score…" : "The explanation is unavailable."}
        </p>
      </Box>
    );
  }
  const explain = state.data;
  if (!explain.available) {
    return (
      <Box title="The facts behind the score">
        <p className="p-5 text-sm text-muted">The explanation is unavailable: {explain.reason}</p>
      </Box>
    );
  }
  return (
    <Box title={`All ${explain.contributions?.length ?? 0} facts behind the score`}>
      <FactBoard explain={explain} />
      <p className="border-t border-line-subtle px-5 py-3.5">
        <Link className="ctl" to={`/engine/payments/${encodeURIComponent(paymentId)}/model?bank=${encodeURIComponent(bank)}`} data-testid="inside-link">
          See every tree's vote
        </Link>
      </p>
    </Box>
  );
}

/** What moved this decision. */
export function ExplainBox({ bank, detail }: { readonly bank: string; readonly detail: DecisionDetailResponse }) {
  if (detail.decision_path === "model") {
    return <ModelFacts bank={bank} paymentId={detail.payment_id} />;
  }
  const codes = detail.reason_codes ?? [];
  return (
    <Box title="Why it was decided">
      <div className="p-5 text-sm">
        <p className="text-muted">The model did not score this payment, so there are no pushes to show.</p>
        {codes.length === 0 ? null : (
          <ul className="mt-2 space-y-1 font-mono text-ink">
            {codes.map((code) => (
              <li key={code}>{code}</li>
            ))}
          </ul>
        )}
      </div>
    </Box>
  );
}
