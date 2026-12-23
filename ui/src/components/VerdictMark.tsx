// File: ui/src/components/VerdictMark.tsx
// Purpose: A verdict or outcome as colour, shape and word together: an ember triangle for a mule, a blue tick for a
// genuine account, and a grey clock while nothing is known. The value is the API's "verdict" or "outcome" field.

import { Check, Clock, OctagonAlert } from "lucide-react";

import { verdictWord } from "@/lib/cases";

/** The mark for one verdict, or for none. */
export function VerdictMark({ verdict, unknown }: { readonly verdict: string | null; readonly unknown: string }) {
  if (verdict === null) {
    return (
      <span className="chip chip-unscored">
        <Clock aria-hidden="true" className="h-3.5 w-3.5" />
        {unknown}
      </span>
    );
  }
  const fraud = verdict === "fraud";
  const Shape = fraud ? OctagonAlert : Check;
  return (
    <span className={`chip ${fraud ? "chip-hold" : "chip-allow"}`}>
      <Shape aria-hidden="true" className="h-3.5 w-3.5" />
      {verdictWord(verdict)}
    </span>
  );
}
