// File: ui/src/pages/AccountPage.tsx
// Purpose: The account page. It draws one account's payment risk over time from the console API: a chart of
// calibrated scores for sent and received payments, a lane for decisions with no score, a labels lane, a detail
// panel for the selected point, and the account's recent payments.
import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchAccount } from "@/api/engine/client";
import type { AccountResponse } from "@/api/engine/client";

/** One point on either series of the chart. */
type AccountPoint = AccountResponse["sent"][number];

/** Formats a calibrated probability for display, never inventing a number. */
function formatScore(value: number | null): string {
  return value === null ? "—" : value.toFixed(4);
}

/** Parses an ISO time into milliseconds for layout. */
function timeOf(value: string): number {
  return Date.parse(value);
}

/** The account page. */
export function AccountPage() {
  const { accountId } = useParams<{ accountId: string }>();
  const { bank } = useBank();
  const requestedAccount = accountId ?? "";

  const state = useEndpoint<AccountResponse>({
    key: `account:${bank}:${requestedAccount}`,
    load: (signal) => fetchAccount(bank, requestedAccount, signal),
    isEmpty: (data) =>
      data.sent.length === 0 &&
      data.received.length === 0 &&
      data.labels.length === 0 &&
      data.recent_payments.length === 0,
  });

  const [selectedPaymentId, setSelectedPaymentId] = useState<string | null>(null);

  useEffect(() => {
    if (state.kind !== "ready") {
      return;
    }
    const first = state.data.sent[0] ?? state.data.received[0];
    if (first !== undefined) {
      setSelectedPaymentId((current) => current ?? first.payment_id);
    }
  }, [state]);

  const readyData = state.kind === "ready" ? state.data : null;
  const selectedPoint =
    readyData === null
      ? null
      : [...readyData.sent, ...readyData.received].find((point) => point.payment_id === selectedPaymentId) ??
        readyData.sent[0] ??
        readyData.received[0] ??
        null;

  const labelsAtPoint =
    readyData === null || selectedPoint === null
      ? []
      : readyData.labels.filter((label) => timeOf(label.arrival_time) <= timeOf(selectedPoint.event_time));

  return (
    <article className="space-y-6">
      <PageHeading
        title="Payment risk over time"
        description="The account model is not live; these are the stored scores of this account's payments."
        detail={requestedAccount}
      />

      {state.kind === "loading" && <Loading label="account payments" />}
      {state.kind === "empty" && (
        <Empty title="Nothing recorded for this account" message="This bank holds no payments or labels for the account in the URL." />
      )}
      {state.kind === "unavailable" && <Unavailable />}

      {readyData !== null && (
        <>
          <section className="rounded-panel border border-line bg-panel p-6">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-ink">Calibrated probability</h2>
              {(readyData.sent_truncated || readyData.received_truncated) && (
                <p className="text-xs text-muted" data-testid="truncated-note">
                  showing the latest 2000
                </p>
              )}
            </div>
            <p className="mb-3 text-xs text-muted">
              The thresholds apply to the RAW score, not to this calibrated probability.
            </p>
            <AccountChart
              sent={readyData.sent}
              received={readyData.received}
              selectedPaymentId={selectedPaymentId}
              onSelect={setSelectedPaymentId}
            />
            <div className="mt-4" data-testid="no-score-lane">
              <p className="text-xs text-muted">no score: rules path or unscored</p>
              <div className="relative mt-1 h-6" data-testid="lane-markers">
                {[...readyData.sent, ...readyData.received]
                  .filter((point) => point.score_calibrated === null)
                  .map((point) => {
                    const color =
                      point.decision === "allow"
                        ? "bg-blue"
                        : point.decision === "warn"
                          ? "bg-amber"
                          : point.decision === "hold"
                            ? "bg-ember"
                            : "bg-muted";
                    return (
                      <span
                        key={point.payment_id}
                        data-testid="lane-marker"
                        className={`absolute top-1 h-4 w-1 rounded ${color}`}
                        style={{ left: `${positionPercent(point, readyData)}%` }}
                        title={point.payment_id}
                      />
                    );
                  })}
              </div>
            </div>
            <div className="mt-4" data-testid="labels-lane">
              <p className="text-xs text-muted">labels</p>
              <div className="relative mt-1 h-8">
                {readyData.labels.map((label) => (
                  <span
                    key={label.label_id}
                    className="absolute top-1 rounded px-1 text-[10px] text-ink"
                    style={{ left: `${labelPositionPercent(label, readyData)}%`, backgroundColor: labelColor(label.verdict) }}
                    title={`${label.verdict} ${label.source}`}
                  >
                    {label.verdict}
                  </span>
                ))}
              </div>
            </div>
          </section>

          <section className="grid gap-6 md:grid-cols-[1fr_2fr]">
            <div className="rounded-panel border border-line bg-panel p-6" data-testid="account-detail">
              {selectedPoint !== null && (
                <>
                  <h2 className="text-sm font-semibold text-ink">Selected decision</h2>
                  <dl className="mt-3 space-y-2 text-sm">
                    <div>
                      <dt className="text-muted">verdict</dt>
                      <dd className="font-mono text-ink" data-testid="account-verdict">
                        {selectedPoint.decision}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted">score</dt>
                      <dd className="font-mono text-ink" data-testid="account-score">
                        {formatScore(selectedPoint.score_calibrated)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted">decision_path</dt>
                      <dd className="font-mono text-ink" data-testid="account-decision-path">
                        {selectedPoint.decision_path ?? "—"}
                      </dd>
                    </div>
                  </dl>
                  <p className="mt-3 text-xs text-muted">reason codes at decision time</p>
                  <ul className="mt-1 space-y-1 text-xs text-ink" data-testid="account-reason-codes">
                    {(selectedPoint.reason_codes ?? []).map((code) => (
                      <li key={code}>{code}</li>
                    ))}
                    {(selectedPoint.reason_codes ?? []).length === 0 && <li>—</li>}
                  </ul>
                  <p className="mt-3 text-xs text-muted">labels known at this point</p>
                  <ul className="mt-1 space-y-1 text-xs text-ink" data-testid="account-labels-at-point">
                    {labelsAtPoint.map((label) => (
                      <li key={label.label_id}>
                        {label.verdict} ({label.arrival_time})
                      </li>
                    ))}
                    {labelsAtPoint.length === 0 && <li>—</li>}
                  </ul>
                  <a
                    className="mt-4 inline-block text-sm text-ember"
                    href={`/engine/live?bank=${encodeURIComponent(bank)}&payment=${encodeURIComponent(selectedPoint.payment_id)}`}
                    data-testid="xray-link"
                  >
                    Open in the decision X-ray
                  </a>
                </>
              )}
            </div>

            <div className="rounded-panel border border-line bg-panel p-6">
              <h2 className="text-sm font-semibold text-ink">Recent payments</h2>
              <div className="mt-3 overflow-x-auto" data-testid="recent-payments">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-left text-muted">
                      <th className="py-1">payment</th>
                      <th className="py-1">event time</th>
                      <th className="py-1">decision</th>
                      <th className="py-1">score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {readyData.recent_payments.map((payment) => (
                      <tr key={payment.payment_id} className="border-t border-line">
                        <td className="py-1 font-mono">{payment.payment_id}</td>
                        <td className="py-1">{payment.event_time}</td>
                        <td className="py-1">{payment.decision}</td>
                        <td className="py-1">{formatScore(payment.score_calibrated)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          <div data-testid="ready-count" className="hidden">
            {readyData.sent.length + readyData.received.length}
          </div>
        </>
      )}
    </article>
  );
}

/** Positions for points in the chart, shared by the canvas and the overlays. */
function chartBounds(data: AccountResponse) {
  const points = [...data.sent, ...data.received];
  const times = points.map((point) => timeOf(point.event_time));
  const minTime = Math.min(...times);
  const maxTime = Math.max(...times);
  return { minTime, maxTime: maxTime === minTime ? minTime + 1 : maxTime };
}

function positionPercent(point: AccountPoint, data: AccountResponse): number {
  const { minTime, maxTime } = chartBounds(data);
  return ((timeOf(point.event_time) - minTime) / (maxTime - minTime)) * 100;
}

function labelPositionPercent(label: AccountResponse["labels"][number], data: AccountResponse): number {
  const { minTime, maxTime } = chartBounds(data);
  return ((timeOf(label.arrival_time) - minTime) / (maxTime - minTime)) * 100;
}

function labelColor(verdict: string): string {
  if (verdict === "hold") {
    return "rgba(255, 138, 92, 0.35)";
  }
  if (verdict === "warn") {
    return "rgba(255, 200, 92, 0.35)";
  }
  return "rgba(92, 138, 255, 0.35)";
}

/** The canvas chart. Held and selected points become buttons overlaid on top. */
function AccountChart({
  sent,
  received,
  selectedPaymentId,
  onSelect,
}: {
  sent: AccountResponse["sent"];
  received: AccountResponse["received"];
  selectedPaymentId: string | null;
  onSelect: (paymentId: string) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) {
      return;
    }
    const context = canvas.getContext("2d");
    if (context === null) {
      return;
    }
    const width = canvas.width;
    const height = canvas.height;
    context.clearRect(0, 0, width, height);

    const data = { sent, received, labels: [], recent_payments: [], account_id: "", bank_id: "", sent_truncated: false, received_truncated: false };
    const { minTime, maxTime } = chartBounds(data);
    const xFor = (point: AccountPoint) => ((timeOf(point.event_time) - minTime) / (maxTime - minTime)) * (width - 20) + 10;
    const yFor = (point: AccountPoint) => {
      const score = point.score_calibrated ?? 0;
      return height - 10 - score * (height - 20);
    };

    // Plotted count: only non-null score points are drawn on the chart layer.
    const plottedPoints = [...sent, ...received].filter((point) => point.score_calibrated !== null);
    (canvas as HTMLCanvasElement & { dataset: DOMStringMap }).dataset.plottedCount = String(plottedPoints.length);

    // Axes.
    context.strokeStyle = "rgba(255,255,255,0.15)";
    context.beginPath();
    context.moveTo(10, 10);
    context.lineTo(10, height - 10);
    context.lineTo(width - 10, height - 10);
    context.stroke();

    // Sent series (only scored points).
    const scoredSent = sent.filter((point) => point.score_calibrated !== null);
    context.strokeStyle = "rgba(255,255,255,0.5)";
    context.lineWidth = 1;
    context.beginPath();
    scoredSent.forEach((point, index) => {
      const x = xFor(point);
      const y = yFor(point);
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.stroke();
    scoredSent.forEach((point) => {
      context.fillStyle = "rgba(255,255,255,0.7)";
      context.beginPath();
      context.arc(xFor(point), yFor(point), 2, 0, Math.PI * 2);
      context.fill();
    });

    // Received series (only scored points).
    const scoredReceived = received.filter((point) => point.score_calibrated !== null);
    context.strokeStyle = "rgba(92,138,255,0.9)";
    context.beginPath();
    scoredReceived.forEach((point, index) => {
      const x = xFor(point);
      const y = yFor(point);
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.stroke();
    scoredReceived.forEach((point) => {
      context.fillStyle = "rgba(92,138,255,0.9)";
      context.beginPath();
      context.arc(xFor(point), yFor(point), 2, 0, Math.PI * 2);
      context.fill();
    });

    // Held glow (only scored hold points).
    [...sent, ...received]
      .filter((point) => point.decision === "hold" && point.score_calibrated !== null)
      .forEach((point) => {
        context.shadowColor = "rgba(255,138,92,0.9)";
        context.shadowBlur = 8;
        context.fillStyle = "rgba(255,138,92,1)";
        context.beginPath();
        context.arc(xFor(point), yFor(point), 4, 0, Math.PI * 2);
        context.fill();
        context.shadowBlur = 0;
      });
  }, [sent, received]);

  const data = { sent, received, labels: [], recent_payments: [], account_id: "", bank_id: "", sent_truncated: false, received_truncated: false };
  const plottedCount = [...sent, ...received].filter((point) => point.score_calibrated !== null).length;
  const heldAndSelected = [...sent, ...received].filter(
    (point) => point.decision === "hold" && point.score_calibrated !== null || point.payment_id === selectedPaymentId && point.score_calibrated !== null,
  );

  return (
    <div className="relative">
      <canvas
        ref={canvasRef}
        data-testid="account-chart"
        data-plotted-count={plottedCount}
        width={720}
        height={240}
        className="w-full rounded border border-line bg-ink/5"
      />
      <div className="relative mt-1 h-0">
        {heldAndSelected.map((point) => (
          <button
            key={point.payment_id}
            type="button"
            data-testid="account-point"
            data-payment-id={point.payment_id}
            className="absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-ink bg-ember"
            style={{
              left: `${positionPercent(point, data as AccountResponse)}%`,
              top: `${100 - (point.score_calibrated ?? 0) * 100}%`,
            }}
            onClick={() => onSelect(point.payment_id)}
            aria-label={`point ${point.payment_id}`}
          />
        ))}
      </div>
    </div>
  );
}