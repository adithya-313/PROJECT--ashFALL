// File: ui/src/live/ReasonsSection.tsx
// Purpose: Section 03 of the X-ray panel: TreeSHAP contributions for model decisions, reason codes for
// rules decisions, or a plain "none" message otherwise.

import { sortContributionsByMagnitude } from "@/lib/live";
import type { DecisionDetailResponse } from "@/api/engine/client";
import type { ExplainResponse } from "@/api/engine/client";
import type { LiveModel } from "./types";

type ReasonsSectionProps = {
  detail: DecisionDetailResponse;
  model: LiveModel | null;
  explain: ExplainResponse | null;
  explainLoading: boolean;
};

function ModelReasons({ explain, explainLoading }: { explain: ExplainResponse | null; explainLoading: boolean }) {
  if (explainLoading) {
    return <p className="mt-2 text-sm text-muted">Loading explanation…</p>;
  }
  if (explain === null) {
    return <p className="mt-2 text-sm text-muted">explanation unavailable</p>;
  }
  if (!explain.available) {
    return (
      <p className="mt-2 text-sm text-muted">
        explanation unavailable: {explain.reason}
        {explain.recomputed !== null && explain.recomputed !== undefined
          ? ` (recomputed ${explain.recomputed.toFixed(6)}, stored ${explain.stored?.toFixed(6)})`
          : ""}
      </p>
    );
  }
  const sorted = sortContributionsByMagnitude(explain.contributions ?? []).slice(0, 6);
  return (
    <>
      <p className="mt-2 text-xs text-muted">{explain.label}</p>
      <div className="mt-3 space-y-2">
        {sorted.map((contribution) => (
          <div key={contribution.feature} className="text-xs">
            <div className="flex justify-between">
              <span className="text-ink">{contribution.feature}</span>
              <span className="font-mono text-muted">
                {String(contribution.value ?? "—")} · {contribution.contribution}
                <span className="sr-only" data-testid={`contribution-${contribution.feature}-value`}>
                  {contribution.contribution}
                </span>
              </span>
            </div>
            <div className="mt-1 h-2 rounded-full bg-raised">
              <div
                className={`h-2 rounded-full ${contribution.contribution >= 0 ? "bg-ember" : "bg-blue"}`}
                style={{
                  width: `${Math.min(100, Math.abs(contribution.contribution) * 100)}%`,
                  marginLeft: contribution.contribution >= 0 ? "50%" : undefined,
                }}
              />
            </div>
          </div>
        ))}
      </div>
      <p className="mt-2 text-xs text-muted" data-testid="explanation-check">
        check: |recomputed − stored| = {explain.abs_diff?.toFixed(6) ?? "—"}
      </p>
    </>
  );
}

function RulesReasons({ detail }: { detail: DecisionDetailResponse }) {
  return (
    <div className="mt-2">
      <p className="text-xs text-muted">reason codes at decision time (rules path)</p>
      <ul className="mt-1 space-y-1 text-sm text-ink">
        {(detail.reason_codes ?? []).map((code) => (
          <li key={code}>{code}</li>
        ))}
      </ul>
    </div>
  );
}

export function ReasonsSection({ detail, model, explain, explainLoading }: ReasonsSectionProps) {
  if (detail.decision_path === "model") {
    return (
      <section className="rounded-panel border border-line bg-panel p-4">
        <p className="text-xs font-semibold text-label">03 WHAT MOVED THE SCORE</p>
        <ModelReasons explain={explain} explainLoading={explainLoading} />
        {model !== null && model.explanations.enabled === false ? (
          <p className="mt-2 text-xs text-muted">Explanations disabled: {model.explanations.reason}</p>
        ) : null}
      </section>
    );
  }
  if (detail.decision_path === "rules") {
    return (
      <section className="rounded-panel border border-line bg-panel p-4">
        <p className="text-xs font-semibold text-label">03 WHAT MOVED THE SCORE</p>
        <RulesReasons detail={detail} />
      </section>
    );
  }
  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs font-semibold text-label">03 WHAT MOVED THE SCORE</p>
      <p className="mt-2 text-sm text-muted">none</p>
    </section>
  );
}
