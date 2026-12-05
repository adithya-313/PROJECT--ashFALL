// File: ui/src/pages/ModelPage.tsx
// Purpose: The model page. It shows the saved Level 18 model files exactly as stored, plus the per-bank scoring
// mode, explanations status, thresholds, and a button that opens a real model decision in the X-ray with the
// model-down what-if switched on.
import { useEffect, useState } from "react";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchDecisions, fetchModel } from "@/api/engine/client";
import type { DecisionListResponse, ModelResponse } from "@/api/engine/client";

/** True when a string looks like a full SHA-256 hex digest. */
function isSha256(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-fA-F]{64}$/.test(value);
}

/** Formats a stored value for display without inventing anything. */
function displayValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "—";
  }
  if (isSha256(value)) {
    return value.slice(0, 12);
  }
  if (typeof value === "boolean" || typeof value === "number" || typeof value === "string") {
    return String(value);
  }
  return JSON.stringify(value);
}

/** Formats a number to 4 significant digits. */
function sig4(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return displayValue(value);
  }
  return Number(value.toPrecision(4)).toString();
}

/** Renders an arbitrary stored object as definition lists and tables. */
function JsonView({ value, label }: { value: unknown; label: string }) {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <p className="text-xs text-muted">{label}: empty</p>;
    }
    if (value.every((item) => typeof item === "object" && item !== null && !Array.isArray(item))) {
      const keys = Array.from(
        new Set(value.flatMap((item) => Object.keys(item as Record<string, unknown>))),
      );
      return (
        <div className="overflow-x-auto" data-testid={`json-${label}`}>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-muted">
                {keys.map((key) => (
                  <th key={key} className="py-1 pr-3">
                    {key}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {value.map((row, index) => (
                <tr key={index} className="border-t border-line">
                  {keys.map((key) => (
                    <td key={key} className="py-1 pr-3 font-mono">
                      {displayValue((row as Record<string, unknown>)[key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }
    return (
      <ul className="space-y-1 text-xs" data-testid={`json-${label}`}>
        {value.map((item, index) => (
          <li key={index} className="font-mono">
            {displayValue(item)}
          </li>
        ))}
      </ul>
    );
  }
  if (typeof value === "object" && value !== null) {
    return (
      <dl className="space-y-1 text-xs" data-testid={`json-${label}`}>
        {Object.entries(value as Record<string, unknown>).map(([key, entry]) => (
          <div key={key} className="flex gap-2">
            <dt className="text-muted">{key}</dt>
            <dd className="font-mono text-ink">
              {isSha256(entry) ? (
                <span title={entry}>
                  {entry.slice(0, 12)}
                  <button
                    type="button"
                    className="ml-2 text-xs text-muted"
                    onClick={() => navigator.clipboard?.writeText(entry)}
                    title={entry}
                  >
                    copy
                  </button>
                </span>
              ) : typeof entry === "object" && entry !== null ? (
                <JsonView value={entry} label={`${label}-${key}`} />
              ) : (
                displayValue(entry)
              )}
            </dd>
          </div>
        ))}
      </dl>
    );
  }
  return <p className="text-xs font-mono text-ink" data-testid={`json-${label}`}>{displayValue(value)}</p>;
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
    <article className="space-y-6">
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
                  {Object.entries((state.data.scoring_modes ?? {}) as Record<string, unknown>).map(([bank, mode]) => (
                    <span key={bank} className="rounded-full border border-line bg-raised px-2 py-1 text-xs font-mono text-ink" data-testid={`mode-badge-${bank}`}>
                      {bank}: {String(mode)}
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
                    <dd className="font-mono text-ink">
                      {typeof value === "number" ? sig4(value) : displayValue(value)}
                    </dd>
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
              <JsonView value={state.data.comparison} label="comparison" />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Calibration</h2>
            <div className="mt-3" data-testid="model-calibration">
              <JsonView value={state.data.calibration} label="calibration" />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Hidden depth</h2>
            <div className="mt-3" data-testid="model-hidden-depth">
              <JsonView value={state.data.hidden_depth} label="hidden-depth" />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Reason codes</h2>
            <div className="mt-3" data-testid="model-reason-codes">
              <JsonView value={state.data.reason_codes} label="reason-codes" />
            </div>
          </section>

          <section className="rounded-panel border border-line bg-panel p-6">
            <h2 className="text-sm font-semibold text-ink">Model cards</h2>
            <div className="mt-3 grid gap-4 md:grid-cols-2">
              <div>
                <h3 className="text-xs text-muted">payment</h3>
                <div data-testid="model-card-payment">
                  <JsonView value={state.data.model_cards.payment} label="model-card-payment" />
                </div>
              </div>
              <div>
                <h3 className="text-xs text-muted">account</h3>
                <div data-testid="model-card-account">
                  <JsonView value={state.data.model_cards.account} label="model-card-account" />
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