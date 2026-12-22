// File: ui/src/live/TimeStrip.tsx
// Purpose: The last 30 minutes as bars from GET /decision-counts, with a glass window that says which stretch the
// chart shows. Drag the window to look back, drag its edges to zoom; arrows move it, + and - zoom, End is live.

import { useRef } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent } from "react";

import type { DecisionCountsResponse } from "@/api/engine/client";
import { clockIst, dragView, lensOf, STRIP_MS, viewBetween } from "@/lib/liveview";
import type { View } from "@/lib/liveview";

const HEIGHT = 50;

interface TimeStripProps {
  readonly counts: DecisionCountsResponse;
  readonly view: View;
  readonly newestMs: number;
  readonly onViewChange: (view: View) => void;
}

/** The strip and its glass window. */
export function TimeStrip({ counts, view, newestMs, onViewChange }: TimeStripProps) {
  const stripRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; view: View; part: "move" | "start" | "end" } | null>(null);
  const lens = lensOf(view, newestMs);
  const slices = counts.slices;
  const totals = slices.map((slice) => slice.allow + slice.warn + slice.hold + slice.unscored);
  const tallest = Math.max(1, ...totals);

  function start(event: ReactPointerEvent<HTMLDivElement>): void {
    const strip = stripRef.current;
    if (strip === null) {
      return;
    }
    const target = event.target as HTMLElement;
    let from = view;
    // A press outside the window first centres it on the pointer.
    if (target.closest("[data-lens]") === null) {
      const box = strip.getBoundingClientRect();
      const at = newestMs - STRIP_MS * (1 - (event.clientX - box.left) / box.width);
      from = viewBetween(at - view.spanMs / 2, at + view.spanMs / 2, newestMs);
      onViewChange(from);
    }
    const part = (target.dataset.edge as "start" | "end" | undefined) ?? "move";
    drag.current = { x: event.clientX, view: from, part };
    strip.setPointerCapture(event.pointerId);
    event.preventDefault();
  }

  function move(event: ReactPointerEvent): void {
    const begun = drag.current;
    const strip = stripRef.current;
    if (begun !== null && strip !== null) {
      const delta = ((event.clientX - begun.x) / strip.clientWidth) * STRIP_MS;
      onViewChange(dragView(begun.view, begun.part, delta, newestMs));
    }
  }

  function key(event: ReactKeyboardEvent): void {
    const step = view.spanMs / 4;
    let next: View | null = null;
    if (event.key === "ArrowLeft") {
      next = dragView(view, "move", -step, newestMs);
    } else if (event.key === "ArrowRight") {
      next = dragView(view, "move", step, newestMs);
    } else if (event.key === "+" || event.key === "=") {
      next = dragView(view, "start", step, newestMs);
    } else if (event.key === "-") {
      next = dragView(view, "start", -step, newestMs);
    } else if (event.key === "End") {
      next = { spanMs: view.spanMs, endMs: null };
    }
    if (next !== null) {
      event.preventDefault();
      onViewChange(next);
    }
  }

  const end = view.endMs ?? newestMs;
  return (
    <div className="px-4 pb-3 pt-1">
      <div
        ref={stripRef}
        className="relative cursor-pointer touch-none select-none overflow-hidden rounded-control border border-line-subtle bg-ground"
        style={{ height: HEIGHT + 8 }}
        onPointerDown={start}
        onPointerMove={move}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
      >
        <svg
          aria-hidden="true"
          viewBox={`0 0 ${slices.length || 1} ${HEIGHT}`}
          preserveAspectRatio="none"
          className="h-full w-full"
        >
          {slices.map((slice, index) => (
            <g key={index}>
              <rect
                x={index + 0.1}
                y={HEIGHT - (totals[index] / tallest) * (HEIGHT - 10)}
                width={0.8}
                height={(totals[index] / tallest) * (HEIGHT - 10)}
                className="fill-blue/45"
              />
              {slice.hold > 0 ? <rect x={index + 0.2} y={4} width={0.6} height={HEIGHT - 4} className="fill-ember" /> : null}
              {slice.warn > 0 ? <rect x={index} y={1} width={1} height={4} className="fill-amber" /> : null}
            </g>
          ))}
        </svg>
        <div
          data-lens
          data-testid="time-lens"
          role="slider"
          tabIndex={0}
          aria-label="Visible time range"
          aria-valuemin={0}
          aria-valuemax={STRIP_MS / 1000}
          aria-valuenow={Math.round((STRIP_MS - (newestMs - end)) / 1000)}
          aria-valuetext={`${clockIst(end - view.spanMs)} to ${view.endMs === null ? "now" : clockIst(end)} IST`}
          onKeyDown={key}
          className="absolute inset-y-1 min-w-11 cursor-grab rounded-control border border-ink/30 bg-ink/10"
          style={{ left: `min(${lens.left * 100}%, calc(100% - 44px))`, width: `${lens.width * 100}%` }}
        >
          <span data-lens data-edge="start" className="absolute inset-y-0 left-0 w-3 cursor-ew-resize" />
          <span data-lens data-edge="end" className="absolute inset-y-0 right-0 w-3 cursor-ew-resize" />
        </div>
      </div>
      <p className="pt-1.5 text-small text-label">
        Last 30 minutes. Drag the glass to look back; pull its edges to zoom.
      </p>
    </div>
  );
}
