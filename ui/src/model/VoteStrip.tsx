// File: ui/src/model/VoteStrip.tsx
// Purpose: Every tree's vote as a bar, in the model's order, and under it the score as it grows from vote to vote. A
// bar is picked with the mouse, a finger or the arrow keys. With a changed fact the new votes and line lie over the old.

import type { KeyboardEvent } from "react";

import { runningScores, voteText } from "@/lib/insideModel";
import type { ModelVotes } from "@/lib/insideModel";

const BARS_HEIGHT = 150;
const LINE_HEIGHT = 110;

interface VoteStripProps {
  readonly start: number;
  readonly logged: ModelVotes;
  /** The votes with one fact changed, or null. */
  readonly changed: ModelVotes | null;
  readonly movedTrees: readonly number[];
  readonly picked: number;
  readonly onPick: (tree: number) => void;
}

/** The points of a running-score line in a box of 100 by 100. */
function linePoints(scores: readonly number[]): string {
  return scores.map((score, index) => `${(index / (scores.length - 1)) * 100},${(1 - score) * 100}`).join(" ");
}

/** The bars and the running line. */
export function VoteStrip({ start, logged, changed, movedTrees, picked, onPick }: VoteStripProps) {
  const shown = changed ?? logged;
  const count = logged.trees.length;
  const strongest = Math.max(...[...logged.trees, ...shown.trees].map((tree) => Math.abs(tree.vote)), Number.EPSILON);
  const moved = new Set(movedTrees);

  function onKey(event: KeyboardEvent) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      onPick(Math.min(Math.max(picked + step, 1), count));
    }
  }

  return (
    <div className="overflow-x-auto px-4 pb-4">
      <div className="min-w-[760px]">
        <div
          role="slider"
          tabIndex={0}
          aria-label="Tree"
          aria-valuemin={1}
          aria-valuemax={count}
          aria-valuenow={picked}
          aria-valuetext={`Tree ${picked}, vote ${voteText(shown.trees[picked - 1]?.vote ?? 0)}`}
          onKeyDown={onKey}
          className="relative flex cursor-pointer rounded-md"
          style={{ height: BARS_HEIGHT }}
          data-testid="vote-strip"
        >
          <div className="pointer-events-none absolute inset-x-0 top-1/2 h-px bg-line" />
          {shown.trees.map((tree, index) => {
            const share = (Math.abs(tree.vote) / strongest) * 50;
            const before = logged.trees[index]?.vote ?? 0;
            const beforeShare = (Math.abs(before) / strongest) * 50;
            return (
              <div
                key={tree.tree}
                className={`relative h-full flex-1 ${tree.tree === picked ? "bg-ink/15" : "hover:bg-ink/8"}`}
                onClick={() => onPick(tree.tree)}
                data-testid="vote-bar"
                data-tree={tree.tree}
                data-vote={tree.vote}
                data-moved={moved.has(tree.tree)}
                title={`Tree ${tree.tree}: ${voteText(tree.vote)}`}
              >
                <div
                  className={`absolute inset-x-px rounded-[2px] ${tree.vote >= 0 ? "bg-ember" : "bg-blue"} ${changed !== null && !moved.has(tree.tree) ? "opacity-35" : ""}`}
                  style={tree.vote >= 0 ? { bottom: "50%", height: `${share}%` } : { top: "50%", height: `${share}%` }}
                />
                {/* Where the stored vote ended, for a tree that votes differently now. */}
                {moved.has(tree.tree) ? (
                  <div className="absolute inset-x-0 h-0.5 bg-ink" style={before >= 0 ? { bottom: `${50 + beforeShare}%` } : { top: `${50 + beforeShare}%` }} />
                ) : null}
              </div>
            );
          })}
        </div>
        <div className="relative mt-3 border-y border-line-subtle" style={{ height: LINE_HEIGHT }}>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" role="img" aria-label="The score after each vote, from 0 at the bottom to 1 at the top">
            <polyline points={linePoints(runningScores(start, logged.trees))} fill="none" className={changed === null ? "stroke-ink" : "stroke-label"} strokeWidth={1.75} vectorEffect="non-scaling-stroke" />
            {changed === null ? null : (
              <polyline points={linePoints(runningScores(start, changed.trees))} fill="none" className="stroke-violet" strokeWidth={2} vectorEffect="non-scaling-stroke" />
            )}
          </svg>
          <div className="pointer-events-none absolute inset-y-0 w-px bg-muted" style={{ left: `${(picked / count) * 100}%` }} />
          <span className="absolute left-1 top-0.5 font-mono text-small text-label">1</span>
          <span className="absolute bottom-0.5 left-1 font-mono text-small text-label">0</span>
        </div>
      </div>
    </div>
  );
}
