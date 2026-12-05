// File: ui/src/pages/ProofPage.tsx
// Purpose: The proof page. It lists every built showcase level from the Testbed API, with its stored status, and
// shows that level's stored checks when a row is selected.
import { useState } from "react";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { fetchShowcase } from "@/api/testbed/client";
import type { ShowcaseResponse } from "@/api/testbed/client";

/** Maps a stored status to its display colour class. */
function statusClass(status: string): string {
  if (status === "PASSED") {
    return "text-blue-400";
  }
  if (status === "FAILED") {
    return "text-ember";
  }
  return "text-muted";
}

/** The proof page. */
export function ProofPage() {
  const { bank } = useBank();

  const state = useEndpoint<ShowcaseResponse>({
    key: `proof:${bank}`,
    load: (signal) => fetchShowcase(signal),
    isEmpty: (data) => data.levels.length === 0,
  });

  const [selectedLevel, setSelectedLevel] = useState<number | null>(null);

  return (
    <article className="space-y-6">
      <PageHeading title="Proof" description="The stored showcase results the Testbed has proved, read from the Testbed API." />

      {state.kind === "loading" && <Loading label="showcase levels" />}
      {state.kind === "empty" && <Empty title="No showcase results stored" message="The Testbed API answered without any level result yet." />}
      {state.kind === "unavailable" && <Unavailable />}

      {state.kind === "ready" && (() => {
        const hasTitle = state.data.levels.some((level) => {
          const title = (level as { title?: string }).title;
          return typeof title === "string" && title.trim() !== "";
        });
        return (
        <>
          <section className="rounded-panel border border-line bg-panel p-6">
            <div className="overflow-x-auto" data-testid="proof-table">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-muted">
                    <th className="py-1">level</th>
                    {hasTitle && <th className="py-1">title</th>}
                    <th className="py-1">status</th>
                    <th className="py-1">finished_at</th>
                    <th className="py-1">code_version</th>
                  </tr>
                </thead>
                <tbody>
                  {state.data.levels.map((level) => {
                    const levelNumber = (level as { level?: number }).level ?? 0;
                    const title = (level as { title?: string }).title ?? "";
                    const status = String((level as { status?: unknown }).status ?? "");
                    const finishedAt = String((level as { finished_at?: unknown }).finished_at ?? "—");
                    const codeVersion = String((level as { code_version?: unknown }).code_version ?? "—");
                    return (
                      <tr
                        key={levelNumber}
                        className="cursor-pointer border-t border-line"
                        onClick={() => setSelectedLevel(levelNumber)}
                        data-testid="proof-row"
                        tabIndex={0}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            setSelectedLevel(levelNumber);
                          }
                        }}
                      >
                        <td className="py-1 font-mono">{levelNumber}</td>
                        {hasTitle && <td className="py-1">{title}</td>}
                        <td className={`py-1 font-semibold ${statusClass(status)}`} data-testid="proof-status">
                          {status}
                        </td>
                        <td className="py-1">{finishedAt}</td>
                        <td className="py-1">{codeVersion}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {selectedLevel !== null && (
            <section className="rounded-panel border border-line bg-panel p-6" data-testid="proof-checks">
              {state.data.levels
                .filter((level) => (level as { level?: number }).level === selectedLevel)
                .map((level) => {
                  const checks = ((level as { checks?: unknown[] }).checks ?? []) as Array<{
                    name?: string;
                    kind?: string;
                    status?: string;
                    key_number?: string;
                  }>;
                  return (
                    <div key={selectedLevel}>
                      <h2 className="text-sm font-semibold text-ink">Level {selectedLevel} checks</h2>
                      <div className="mt-3 overflow-x-auto">
                        <table className="w-full text-xs">
                          <thead>
                            <tr className="text-left text-muted">
                              <th className="py-1">name</th>
                              <th className="py-1">kind</th>
                              <th className="py-1">status</th>
                              <th className="py-1">key number</th>
                            </tr>
                          </thead>
                          <tbody>
                            {checks.map((check, index) => (
                              <tr key={index} className="border-t border-line">
                                <td className="py-1">{check.name ?? "—"}</td>
                                <td className="py-1">{check.kind ?? "—"}</td>
                                <td className={`py-1 ${statusClass(String(check.status ?? ""))}`}>{check.status ?? "—"}</td>
                                <td className="py-1">{check.key_number ?? "—"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })}
            </section>
          )}

          <div data-testid="ready-count" className="hidden">
            {state.data.levels.length}
          </div>
        </>
        );
      })()}
    </article>
  );
}