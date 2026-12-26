// File: ui/src/pages/OpsPage.tsx
// Purpose: The Ops page, built only from GET /ops: the committed load run of the live plant. It shows a report and not
// the running system, so it has no controls and does not refresh; the live picture is Grafana.

import { ExternalLink } from "lucide-react";

import { fetchOps, savedChartsUrl } from "@/api/engine/ops";
import type { OpsResponse } from "@/api/engine/ops";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { formatIstDateTime } from "@/lib/format";
import { configurationLabel, lagValue } from "@/lib/ops";
import type { LoadReport } from "@/lib/ops";
import { LoadLadder } from "@/ops/LoadLadder";
import { OverloadTable } from "@/ops/OverloadTable";

/** How old the facts behind a decision were at worst, for the configurations that make such facts. */
function LiveFactsLag({ report }: { readonly report: LoadReport }) {
  const measured = report.configurations.filter((configuration) => configuration.lag.length > 0);
  const titles = measured[0]?.lag.map((line) => line.title) ?? [];
  return (
    <section className="box overflow-hidden">
      <div className="px-4 pt-3">
        <h2 className="font-display text-section text-ink">Lag of the live facts</h2>
        <p className="text-small text-muted">The worst moment of the whole run, overload included</p>
      </div>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[560px] text-sm" data-testid="lag-table">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="px-4 py-2 font-medium">Measured</th>
              {measured.map((configuration) => (
                <th key={configuration.name} className="px-4 py-2 text-right font-medium">
                  {configurationLabel(configuration)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {titles.map((title, index) => (
              <tr key={title} className="border-b border-line-subtle">
                <th scope="row" className="px-4 py-2.5 text-left font-normal text-ink">
                  {title}
                </th>
                {measured.map((configuration) => {
                  const line = configuration.lag[index];
                  return (
                    <td key={configuration.name} className="px-4 py-2.5 text-right font-mono text-ink">
                      {line === undefined ? "—" : lagValue(line)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** The two smaller notes: the same payments without HTTP, and the saved charts. */
function SideNotes({ report }: { readonly report: LoadReport }) {
  const pace = report.in_process.payments_per_second;
  const rows = [
    { label: "Over HTTP, as a bank sends them", value: pace["over_http"] },
    { label: "Called directly, as a replay does", value: pace["in_process"] },
    { label: "The same without row-level security", value: pace["in_process_without_isolation"] },
  ];
  return (
    <div className="space-y-5">
      <section className="box p-4" data-testid="in-process">
        <h2 className="font-display text-section text-ink">Without HTTP</h2>
        <p className="mt-1 text-small text-muted">Payments per second, one after the other. A pace, not a waiting time.</p>
        <dl className="mt-3 space-y-2 text-sm">
          {rows.map((row) => (
            <div key={row.label} className="flex justify-between gap-3">
              <dt className="text-muted">{row.label}</dt>
              <dd className="font-mono text-ink">{row.value === undefined ? "—" : row.value.toFixed(1)}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-small text-label">
          Keeping the banks apart inside the database costs {report.in_process.isolation_cost_ms_per_payment.toFixed(1)} ms per payment.
        </p>
      </section>
      <section className="box p-4" data-testid="saved-charts">
        <h2 className="font-display text-section text-ink">Saved charts</h2>
        <p className="mt-1 text-small text-muted">What the Grafana dashboard showed during each run.</p>
        <ul className="mt-2">
          {report.configurations.map((configuration) => (
            <li key={configuration.name}>
              <a
                className="flex min-h-11 items-center gap-2 text-sm text-blue-text hover:text-ink"
                href={savedChartsUrl(configuration.name)}
                target="_blank"
                rel="noreferrer"
              >
                {configurationLabel(configuration)}
                <ExternalLink aria-hidden="true" className="h-3.5 w-3.5" />
              </a>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

/** The Ops page. */
export function OpsPage() {
  const { bank } = useBank();
  // The report is the same for every bank. The bank is in the key so that choosing one asks the API again, as on every
  // other page; a page that kept old numbers while the API is down would look healthy.
  const state = useEndpoint<OpsResponse>({ key: `ops:${bank}`, load: fetchOps, isEmpty: (data) => data.report === null });
  const report = state.kind === "ready" ? state.data.report : null;
  return (
    <article>
      <PageHeading
        title="Ops"
        description="What the whole plant can carry, and what happens when it gets more than that. SIMULATED payments."
        detail={report === null ? undefined : `Measured ${formatIstDateTime(report.recorded_at)} on the author's laptop, code ${report.commit.slice(0, 7)}`}
      />
      {state.kind === "loading" ? <Loading label="load report" /> : null}
      {state.kind === "empty" ? (
        <Empty title="No load report yet" message="Nobody has measured this version of the plant. benchmarks/load_run.py makes the report on the author's laptop." />
      ) : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
      {report === null ? null : (
        <div className="space-y-5">
          <LoadLadder report={report} />
          <OverloadTable report={report} />
          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
            <LiveFactsLag report={report} />
            <SideNotes report={report} />
          </div>
          <div className="hidden" data-testid="ready-count">
            {report.configurations.length}
          </div>
        </div>
      )}
    </article>
  );
}
