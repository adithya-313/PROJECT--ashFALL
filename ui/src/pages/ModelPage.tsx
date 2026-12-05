// File: ui/src/pages/ModelPage.tsx
// Purpose: The model page. It shows the saved Level 18 model files in readable form (comparison table, calibration
// chart, hidden-depth bars, reason codes, model cards), plus the per-bank scoring mode, explanations status,
// thresholds, and a button that opens a real model decision in the X-ray with the model-down what-if switched on.
// Every value on this page comes from the saved file; nothing is invented and no raw JSON is printed.
import { useEffect, useState } from "react";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchDecisions, fetchModel } from "@/api/engine/client";
import type { DecisionListResponse, ModelResponse } from "@/api/engine/client";
import { CalibrationChart } from "@/model/CalibrationChart";
import { ComparisonTable } from "@/model/ComparisonTable";
import { DefinitionList } from "@/model/DefinitionList";
import { HiddenDepthChart } from "@/model/HiddenDepthChart";

/** Formats a number to 4 significant digits. */
function sig4(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return value === null || value === undefined ? "—" : String(value);
  }
  return Number(value.toPrecision(4)).toString();
}

/** The model page. */
export function ModelPage() {
  const { bank } = useBank();

  const state = useEndpoint<ModelResponse>({
    key: `model:${bank}`,
    load: (signal) => fetchModel(signal),
    isEmpty: (data) => Object.keys(data).length === 0,
  });

  const [modelDecisionId, setModelDecisionId] = useState<string | null>(null);
  const [fallbackMessage, setFallbackMessage] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchDecisions(bank, { limit: 100 })
      .then((list: DecisionListResponse) => {
        if (!active) {
          return;
        }
        const found = list.decisions.find((decision) => decision.decision_path === "model");
        setModelDecisionId(found?.payment_id ?? null);
      })
      .catch(() => {
        if (active) {
          setFallbackMessage("No model decision in this bank yet");
        }
      });
    return () => {
      active = false;
    };
  }, [bank]);

  const fallbackHref =
    modelDecisionId === null ? null : `/engine/live?bank=${encodeURIComponent(bank)}&payment=${encodeURIComponent(modelDecisionId)}&whatif=model_down`;

  return (
    <article className="space-y-6" data-testid="model-page">
      <PageHeading title="Model" description="The saved Level 18 comparison, calibration, hidden depth and reason codes, unchanged." />

      {state.kind === "loading" && <Loading label="model sections" />}
      {state.kind === "empty" && <Empty title="No model files" message="The API answered without any saved model section to show." />}
      {state.kind === "unavailable" && <Unavailable />}

      {state.kind === "ready" && (
        <>
          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Who is deciding</h2>
            <div className="mt-3 grid gap-4 md:grid-cols-2">
              <div>
                <h3 className="text-xs text-muted">scoring modes</h3>
                <div className="mt-2 flex flex-wrap gap-2" data-testid="scoring-modes">
                  {Object.entries((state.data.scoring_modes ?? {}) as Record<string, unknown>).map(([bankId, mode]) => (
                    <span key={bankId} className="rounded-full border border-line bg-raised px-2 py-1 text-xs font-mono text-ink" data-testid={`mode-badge-${bankId}`}>
                      {bankId}: {String(mode)}
                    </span>
                  ))}
                </div>
              </div>
              <div>
                <h3 className="text-xs text-muted">explanations</h3>
                <div data-testid="explanations">
                  {(() => {
                    const exp = (state.data.explanations ?? {}) as { enabled?: boolean; reason?: string | null };
                    return (
                      <p className="text-xs text-ink">
                        {exp.enabled ? "enabled" : "disabled"}
                        {exp.reason ? ` — ${exp.reason}` : ""}
                      </p>
                    );
                  })()}
                </div>
              </div>
            </div>
            <div className="mt-4">
              <h3 className="text-xs text-muted">thresholds (raw score)</h3>
              <dl className="space-y-1 text-xs" data-testid="thresholds">
                {Object.entries((state.data.thresholds ?? {}) as Record<string, unknown>).map(([key, value]) => (
                  <div key={key} className="flex gap-2">
                    <dt className="text-muted">{key}</dt>
                    <dd className="font-mono text-ink">{sig4(value)}</dd>
                  </div>
                ))}
              </dl>
              {(state.data.thresholds as { source?: unknown })?.source !== undefined && (
                <p className="mt-1 text-xs text-muted" data-testid="threshold-source">
                  source: {String((state.data.thresholds as { source?: unknown }).source)}
                </p>
              )}
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Comparison</h2>
            <div className="mt-3" data-testid="model-comparison">
              <ComparisonTable comparison={(state.data.comparison ?? {}) as Record<string, unknown>} />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Calibration</h2>
            <div className="mt-3" data-testid="model-calibration">
              <CalibrationChart calibration={(state.data.calibration ?? {}) as Record<string, unknown>} />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Hidden depth</h2>
            <div className="mt-3" data-testid="model-hidden-depth">
              <HiddenDepthChart hiddenDepth={(state.data.hidden_depth ?? {}) as Record<string, unknown>} />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Reason codes</h2>
            <div className="mt-3" data-testid="model-reason-codes">
              <DefinitionList value={state.data.reason_codes ?? {}} />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Model cards</h2>
            <div className="mt-3 grid gap-4 md:grid-cols-2">
              <div>
                <h3 className="text-xs text-muted">payment</h3>
                <div data-testid="model-card-payment">
                  <DefinitionList value={state.data.model_cards.payment ?? {}} />
                </div>
              </div>
              <div>
                <h3 className="text-xs text-muted">account</h3>
                <div data-testid="model-card-account">
                  <DefinitionList value={state.data.model_cards.account ?? {}} />
                </div>
              </div>
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Fallback demonstration</h2>
            {fallbackHref !== null ? (
              <a
                className="mt-3 inline-block rounded border border-line px-3 py-2 text-sm text-ink"
                href={fallbackHref}
                data-testid="fallback-button"
              >
                See the fallback on a real decision
              </a>
            ) : (
              <p className="mt-3 text-sm text-muted" data-testid="fallback-button">
                {fallbackMessage ?? "No model decision in this bank yet"}
              </p>
            )}
          </section>

          <div data-testid="ready-count" className="hidden">
            {Object.keys(state.data).length}
          </div>
        </>
      )}
    </article>
  );
}
