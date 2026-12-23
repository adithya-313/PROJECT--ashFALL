// File: ui/src/live/ReasonsSection.tsx
// Purpose: The Why tab: TreeSHAP contributions from POST /explain for a model decision, the stored reason_codes for
// a rules decision, or "none". An unavailable explanation shows the API's own reason.

import type { DecisionDetailResponse, ExplainResponse } from "@/api/engine/client";
import { sortContributionsByMagnitude } from "@/lib/live";

import type { LiveModel } from "./types";

/** The most contributions listed. */
const SHOWN = 7;

interface ReasonsSectionProps {
  readonly detail: DecisionDetailResponse;
  readonly model: LiveModel | null;
  readonly explain: ExplainResponse | null;
  readonly explainLoading: boolean;
}

/** The contributions of a model decision, biggest first. */
function ModelReasons({ explain, explainLoading }: Pick<ReasonsSectionProps, "explain" | "explainLoading">) {
  if (explainLoading) {
    return <p className="text-sm text-muted">Loading explanation…</p>;
  }
  if (explain === null) {
    return <p className="text-sm text-muted">explanation unavailable</p>;
  }
  if (!explain.available) {
    return (
      <p className="text-sm text-muted">
        explanation unavailable: {explain.reason}
        {explain.recomputed != null
          ? ` (recomputed ${explain.recomputed.toFixed(6)}, stored ${explain.stored?.toFixed(6)})`
          : ""}
      </p>
    );
  }
  const sorted = sortContributionsByMagnitude(explain.contributions ?? []).slice(0, SHOWN);
  const widest = Math.max(...sorted.map((item) => Math.abs(item.contribution)), Number.EPSILON);
  return (
    <>
      <p className="mb-2 text-small text-muted">{explain.label}</p>
      <p className="flex justify-between text-small">
        <span className="text-blue-text">towards Allow</span>
        <span className="text-ember-text">towards Hold</span>
      </p>
      <ul>
        {sorted.map((item) => (
          <li key={item.feature} className="py-1.5 text-sm">
            <div className="flex justify-between gap-2">
              <span className="text-ink">
                {item.feature.replaceAll("_", " ")}{" "}
                <span className="text-small text-muted">{String(item.value ?? "—")}</span>
              </span>
              <span className="font-mono" data-testid={`contribution-${item.feature}-value`}>
                {item.contribution >= 0 ? "+" : ""}
                {item.contribution.toFixed(2)}
              </span>
            </div>
            <div className="relative mt-1 h-1.5">
              <div
                className={`absolute h-1.5 rounded-full ${item.contribution >= 0 ? "left-1/2 bg-ember" : "right-1/2 bg-blue"}`}
                style={{ width: `${(Math.abs(item.contribution) / widest) * 50}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-small text-label" data-testid="explanation-check">
        check: |recomputed − stored| = {explain.abs_diff?.toFixed(6) ?? "—"}
      </p>
    </>
  );
}

/** What moved this decision. */
export function ReasonsSection({ detail, model, explain, explainLoading }: ReasonsSectionProps) {
  if (detail.decision_path === "model") {
    return (
      <>
        <ModelReasons explain={explain} explainLoading={explainLoading} />
        {model?.explanations?.enabled === false ? (
          <p className="mt-2 text-small text-muted">Explanations disabled: {model.explanations.reason}</p>
        ) : null}
      </>
    );
  }
  if (detail.decision_path === "rules") {
    return (
      <>
        <p className="text-small text-muted">reason codes at decision time (rules path)</p>
        <ul className="mt-1 space-y-1 font-mono text-sm text-ink">
          {(detail.reason_codes ?? []).map((code) => (
            <li key={code}>{code}</li>
          ))}
        </ul>
      </>
    );
  }
  return <p className="text-sm text-muted">none</p>;
}
