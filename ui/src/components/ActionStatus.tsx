// File: ui/src/components/ActionStatus.tsx
// Purpose: An action row's status as colour, shape and word together. The value is the API's "status" field.

import { Check, Clock, Minus, TriangleAlert, X } from "lucide-react";
import type { LucideIcon } from "lucide-react";

const STATUS: Record<string, { word: string; chip: string; Shape: LucideIcon }> = {
  active: { word: "Active", chip: "chip-allow", Shape: Check },
  pending_approval: { word: "Needs approval", chip: "chip-warn", Shape: TriangleAlert },
  released: { word: "Released", chip: "chip-unscored", Shape: Minus },
  rejected: { word: "Rejected", chip: "chip-unscored", Shape: X },
  expired: { word: "Expired", chip: "chip-unscored", Shape: Clock },
};

/** Shape and word for one status; an unknown value is shown as it came rather than given a meaning. */
export function ActionStatus({ status }: { readonly status: string }) {
  const entry = STATUS[status];
  if (entry === undefined) {
    return <span className="chip chip-unscored">{status}</span>;
  }
  return (
    <span className={`chip whitespace-nowrap ${entry.chip}`}>
      <entry.Shape aria-hidden="true" className="h-3.5 w-3.5" />
      {entry.word}
    </span>
  );
}
