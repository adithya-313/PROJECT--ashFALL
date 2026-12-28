// File: ui/src/pages/InsideModelPage.tsx
// Purpose: One stored decision from inside the payment model, built only from POST /inside-model: every tree's vote,
// the questions of the picked tree, and the votes when one fact is changed. The API gives votes only when they add up
// to the stored score; otherwise this page shows its reason and no number.

import { useState } from "react";
import { Link, useParams } from "react-router";

import { fetchInsideModel } from "@/api/engine/insideModel";
import type { FactChange, InsideModelResponse } from "@/api/engine/insideModel";
import { ApiError } from "@/api/http";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { factWords, scoreOf, strongestTree, valueWords, voteText } from "@/lib/insideModel";
import type { ModelFact, ModelVotes } from "@/lib/insideModel";
import { formatRawScore } from "@/live/format";
import { FactChanger } from "@/model/FactChanger";
import { TreeQuestions } from "@/model/TreeQuestions";
import { VoteStrip } from "@/model/VoteStrip";

/** An answer that holds the votes. */
interface Votes {
  readonly start: number;
  readonly stored: number;
  readonly logged: ModelVotes;
  readonly facts: readonly ModelFact[];
}

/** The parts of an available answer, or null when one of them is missing. */
function votesOf(answer: InsideModelResponse): Votes | null {
  const { available, start, stored_score: stored, logged, facts } = answer;
  return available && start != null && stored != null && logged != null && facts != null ? { start, stored, logged, facts } : null;
}

/** One step of the sum: a small heading and a number. */
function Step({ label, value, testId }: { readonly label: string; readonly value: string; readonly testId: string }) {
  return (
    <div>
      <dt className="text-small text-muted">{label}</dt>
      <dd className="font-mono text-xl text-ink" data-testid={testId}>
        {value}
      </dd>
    </div>
  );
}

function Inside({ bank, paymentId, votes }: { readonly bank: string; readonly paymentId: string; readonly votes: Votes }) {
  const { start, stored, logged, facts } = votes;
  const [picked, setPicked] = useState(() => strongestTree(logged.trees));
  const [changed, setChanged] = useState<InsideModelResponse["changed"]>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const shown = changed ?? logged;
  const path = shown.trees[picked - 1];

  async function voteAgain(change: FactChange) {
    setBusy(true);
    setProblem(null);
    try {
      const answer = await fetchInsideModel(bank, paymentId, change);
      if (answer.changed == null) {
        setProblem(`The trees could not vote again: ${answer.reason ?? "no reason given"}.`);
      } else {
        setChanged(answer.changed);
      }
    } catch (error) {
      // An old result must not stay next to a new question that failed.
      setChanged(null);
      setProblem(error instanceof ApiError && error.apiMessage !== null ? error.apiMessage : "The API did not answer. Try again in a moment.");
    } finally {
      setBusy(false);
    }
  }

  const result =
    changed == null ? null : `Score ${formatRawScore(stored)} became ${formatRawScore(changed.score)}; ${changed.moved_trees.length} of ${logged.trees.length} trees changed their vote.`;

  // The facts the picked tree asks about come first in the list: changing one of them is what a reader wants to try.
  const asked = new Set(logged.trees[picked - 1]?.questions.map((question) => question.fact));
  const ordered = [...facts].sort((a, b) => Number(asked.has(b.name)) - Number(asked.has(a.name)));

  return (
    <div className="space-y-5">
      <section className="box overflow-hidden">
        <dl className="flex flex-wrap items-end gap-x-8 gap-y-3 px-5 py-4">
          <Step label="Score before any vote" value={formatRawScore(scoreOf(start))} testId="inside-start" />
          <Step label={`Sum of ${logged.trees.length} votes`} value={voteText(shown.margin - start)} testId="inside-sum" />
          <Step label={changed == null ? "Score, as stored" : "Score with the change"} value={formatRawScore(changed == null ? stored : changed.score)} testId="inside-score" />
          {changed == null ? null : <Step label="Score, as stored" value={formatRawScore(stored)} testId="inside-stored" />}
        </dl>
        <p className="min-h-6 px-5 pb-3 text-sm text-muted" data-testid="inside-summary" aria-live="polite">
          {changed == null
            ? `The model asked ${facts.length} facts. An orange vote raises the score, a blue one lowers it. Pick a vote to see why.`
            : `${factWords(changed.fact)} from ${valueWords(changed.before)} to ${valueWords(changed.after)}: ${changed.moved_trees.length} of ${logged.trees.length} trees vote differently. White marks show their stored votes.`}
        </p>
        <VoteStrip start={start} logged={logged} changed={changed ?? null} movedTrees={changed?.moved_trees ?? []} picked={picked} onPick={setPicked} />
        <p className="px-5 pb-4 text-small text-label">Below the votes: the score after each of them, from the first tree to the last.</p>
      </section>
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        {path === undefined ? null : <TreeQuestions path={path} facts={facts} treeCount={logged.trees.length} onPick={setPicked} />}
        <FactChanger facts={ordered} busy={busy} problem={problem} result={result} onChange={(change) => void voteAgain(change)} onReset={() => { setChanged(null); setProblem(null); }} />
      </div>
      <div className="hidden" data-testid="ready-count">
        {logged.trees.length}
      </div>
    </div>
  );
}

/** The page. */
export function InsideModelPage() {
  const { paymentId } = useParams<{ paymentId: string }>();
  const { bank } = useBank();
  const payment = paymentId ?? "";
  const state = useEndpoint<InsideModelResponse>({
    key: `inside:${bank}:${payment}`,
    load: () => fetchInsideModel(bank, payment, null),
    // An answer without votes still carries a reason, which this page has to show itself.
    isEmpty: () => false,
  });
  const votes = state.kind === "ready" ? votesOf(state.data) : null;
  return (
    <article>
      <PageHeading title="Inside the model" description="How the trees of the payment model voted on this one payment." detail={payment} />
      <p className="mb-5">
        <Link className="ctl" to={`/engine/payments/${encodeURIComponent(payment)}?bank=${encodeURIComponent(bank)}`}>
          Back to the payment
        </Link>
      </p>
      {state.kind === "loading" ? <Loading label="votes" /> : null}
      {state.kind === "ready" && votes === null ? (
        <Empty title="No votes to show" message={`The votes are unavailable: ${state.data.reason ?? "the API gave no reason"}.`} />
      ) : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
      {votes === null ? null : <Inside key={`${bank}:${payment}`} bank={bank} paymentId={payment} votes={votes} />}
    </article>
  );
}
