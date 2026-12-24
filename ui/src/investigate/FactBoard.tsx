// File: ui/src/investigate/FactBoard.tsx
// Purpose: All facts behind one model score, from POST /explain: one circle per fact, grouped by family, bigger for
// a bigger push, ember towards Hold and blue towards Allow. The picked fact's value, push and exact definition are
// shown beside the board. The values, groups and definitions are the API's; only the circle sizes are drawn here.

import { useState } from "react";

import type { ExplainResponse } from "@/api/engine/client";
import { sortContributionsByMagnitude } from "@/lib/live";

type Fact = NonNullable<ExplainResponse["contributions"]>[number];

/** Turns a code name into words: "small_credit_count_7d" becomes "Small credit count 7d". */
function words(name: string): string {
  const spaced = name.replaceAll("_", " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

/** The family a fact is drawn under. The payee's risk is a score of its own, so it has no family in the API. */
function family(fact: Fact): string {
  return fact.group == null ? "Receiver risk" : words(fact.group);
}

/** A push with its sign, for example "+0.649". */
function push(value: number): string {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(3)}`;
}

/** A logged value in words. */
function valueText(value: unknown): string {
  if (value === null || value === undefined) {
    return "no value";
  }
  if (typeof value === "boolean") {
    return value ? "yes" : "no";
  }
  return String(value);
}

/** The board and the picked fact. */
export function FactBoard({ explain }: { readonly explain: ExplainResponse }) {
  const ranked = sortContributionsByMagnitude(explain.contributions ?? []);
  const [picked, setPicked] = useState(0);
  const strongest = Math.max(Math.abs(ranked[0]?.contribution ?? 0), Number.EPSILON);
  const families = new Map<string, Array<{ fact: Fact; rank: number }>>();
  ranked.forEach((fact, rank) => {
    families.set(family(fact), [...(families.get(family(fact)) ?? []), { fact, rank }]);
  });
  const shown = ranked[picked];
  if (shown === undefined) {
    return <p className="p-5 text-sm text-muted">The explanation lists no facts.</p>;
  }
  return (
    <div className="grid gap-px bg-line-subtle min-[1081px]:grid-cols-[minmax(0,1fr)_340px]">
      <div className="bg-panel p-5">
        <div className="flex flex-wrap gap-x-6 gap-y-4" data-testid="fact-board">
          {[...families.entries()].map(([name, members]) => (
            <section key={name}>
              <h3 className="text-small text-muted">{name}</h3>
              <div className="flex flex-wrap">
                {members.map(({ fact, rank }) => {
                  // The area, not the width, grows with the push, so twice the push looks twice as big.
                  const size = 6 + 30 * Math.sqrt(Math.abs(fact.contribution) / strongest);
                  return (
                    <button
                      key={fact.feature}
                      type="button"
                      aria-pressed={rank === picked}
                      aria-label={`${words(fact.feature)}, ${push(fact.contribution)}`}
                      title={words(fact.feature)}
                      className={`grid h-11 w-11 cursor-pointer place-items-center rounded-full hover:bg-ink/10 ${rank === picked ? "bg-ink/10 shadow-[inset_0_0_0_2px_var(--color-ink)]" : ""}`}
                      onClick={() => setPicked(rank)}
                    >
                      <span
                        className={`rounded-full ${fact.contribution >= 0 ? "bg-ember" : "bg-blue"}`}
                        style={{ width: `${size}px`, height: `${size}px` }}
                      />
                    </button>
                  );
                })}
              </div>
            </section>
          ))}
        </div>
        <p className="mt-4 flex flex-wrap gap-5 text-small text-muted">
          <span className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-full bg-ember" /> Pushed towards Hold
          </span>
          <span className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-full bg-blue" /> Pushed towards Allow
          </span>
          <span>Bigger circle, bigger push</span>
        </p>
      </div>
      <aside className="bg-panel p-5" aria-live="polite" data-testid="fact-detail">
        <h3 className="font-display text-section text-ink">{words(shown.feature)}</h3>
        <p className="mt-2 break-words font-mono text-2xl text-ink">{valueText(shown.value)}</p>
        <p className={`text-sm ${shown.contribution >= 0 ? "text-ember-text" : "text-blue-text"}`}>
          {push(shown.contribution)} towards {shown.contribution >= 0 ? "Hold" : "Allow"}, number {picked + 1} of {ranked.length}
        </p>
        <dl className="mt-4 space-y-3 text-sm">
          <div>
            <dt className="text-small text-muted">What it measures</dt>
            <dd className="text-ink">{shown.definition ?? "The account model's stored risk score of the receiving account."}</dd>
          </div>
          <div>
            <dt className="text-small text-muted">Name in the code</dt>
            <dd className="break-all font-mono text-ink">{shown.feature}</dd>
          </div>
        </dl>
        <div className="mt-4 grid grid-cols-2 gap-2">
          <button type="button" className="ctl" disabled={picked === 0} onClick={() => setPicked(picked - 1)}>
            Stronger
          </button>
          <button type="button" className="ctl" disabled={picked === ranked.length - 1} onClick={() => setPicked(picked + 1)}>
            Weaker
          </button>
        </div>
      </aside>
    </div>
  );
}
