// File: ui/src/live/StatusShape.tsx
// Purpose: A decision's status as colour, shape and word together: tick for Allow, triangle for Warn, two bars for
// Hold, a dash for Unscored. The value is the API's "decision" field.

import { Check, Minus, Pause, TriangleAlert } from "lucide-react";
import type { LucideIcon } from "lucide-react";

const STATUS: Record<string, { word: string; chip: string; Shape: LucideIcon }> = {
  allow: { word: "Allow", chip: "chip-allow", Shape: Check },
  warn: { word: "Warn", chip: "chip-warn", Shape: TriangleAlert },
  hold: { word: "Hold", chip: "chip-hold", Shape: Pause },
  unscored: { word: "Unscored", chip: "chip-unscored", Shape: Minus },
};

/** The word for a decision; a dash when the value is missing or not one of the four. */
export function statusWord(decision: string | null | undefined): string {
  return STATUS[decision ?? ""]?.word ?? "—";
}

/** The colour class for a decision. */
export function statusColour(decision: string | null | undefined): string {
  return STATUS[decision ?? ""]?.chip ?? "chip-unscored";
}

/** Just the shape, for places that write the word themselves. */
export function StatusIcon({ decision, className }: { readonly decision: string; readonly className?: string }) {
  const entry = STATUS[decision];
  return entry === undefined ? null : <entry.Shape aria-hidden="true" className={className ?? "h-3.5 w-3.5"} />;
}

/** Shape and word in the status colour. */
export function StatusChip({ decision }: { readonly decision: string }) {
  return (
    <span className={`chip ${statusColour(decision)}`}>
      <StatusIcon decision={decision} />
      {statusWord(decision)}
    </span>
  );
}
