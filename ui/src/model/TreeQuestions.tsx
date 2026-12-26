// File: ui/src/model/TreeQuestions.tsx
// Purpose: The way one payment took through one tree: its questions in order, each with the fact's value and the
// answer, and the vote at the end.

import { factWords, questionWords, shortNumber, voteText } from "@/lib/insideModel";
import type { ModelFact, TreePath, TreeQuestion } from "@/lib/insideModel";

/** The value a question looked at. A word is shown as itself, not as its place in the model's list. */
function lookedAt(question: TreeQuestion, fact: ModelFact | undefined): string {
  if (question.value === null) {
    return "not known";
  }
  return fact?.words == null ? shortNumber(question.value) : (fact.words[question.value] ?? "—").replaceAll("_", " ");
}

const ANSWERS: Record<TreeQuestion["answer"], string> = { yes: "Yes", no: "No", unknown: "Not known; the tree has a way for that" };

/** One tree's questions and vote. */
export function TreeQuestions({ path, facts, treeCount, onPick }: {
  readonly path: TreePath;
  readonly facts: readonly ModelFact[];
  readonly treeCount: number;
  readonly onPick: (tree: number) => void;
}) {
  const byName = new Map(facts.map((fact) => [fact.name, fact]));
  return (
    <section className="box p-5" data-testid="tree-questions">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="font-display text-section text-ink">
          Tree {path.tree} of {treeCount}
        </h2>
        <div className="flex gap-2">
          <button type="button" className="ctl" disabled={path.tree === 1} onClick={() => onPick(path.tree - 1)}>
            Previous
          </button>
          <button type="button" className="ctl" disabled={path.tree === treeCount} onClick={() => onPick(path.tree + 1)}>
            Next
          </button>
        </div>
      </div>
      <ol className="mt-4">
        {path.questions.map((question, index) => {
          const fact = byName.get(question.fact);
          return (
            <li key={index} className="relative border-l border-line pb-5 pl-5" data-testid="tree-question">
              <span aria-hidden="true" className="absolute -left-[5px] top-1.5 h-2.5 w-2.5 rounded-full border-2 border-muted bg-panel" />
              <p className="text-sm text-ink" title={fact?.definition ?? undefined}>
                {factWords(question.fact)} {questionWords(question, fact)}
              </p>
              <p className="mt-0.5 text-small text-muted">
                <span className="font-mono text-ink">{lookedAt(question, fact)}</span>
                <span className="mx-2 text-label">·</span>
                {ANSWERS[question.answer]}
              </p>
            </li>
          );
        })}
        <li className="relative pl-5">
          <span aria-hidden="true" className={`absolute -left-[5px] top-1.5 h-2.5 w-2.5 rounded-full ${path.vote >= 0 ? "bg-ember" : "bg-blue"}`} />
          <p className="text-sm text-ink">
            Its vote: <span className="font-mono" data-testid="tree-vote">{voteText(path.vote)}</span>
          </p>
          <p className="mt-0.5 text-small text-muted">{path.vote >= 0 ? "Raises the score" : "Lowers the score"}</p>
        </li>
      </ol>
    </section>
  );
}
