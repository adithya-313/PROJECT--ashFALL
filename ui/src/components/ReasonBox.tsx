// File: ui/src/components/ReasonBox.tsx
// Purpose: The required "why" of a case verdict and of an approval answer: a text box with its limit, used by both
// so a reason is asked for and checked the same way.

import { useId } from "react";

import { REASON_LIMIT } from "@/lib/cases";

interface ReasonBoxProps {
  readonly value: string;
  readonly disabled: boolean;
  readonly onChange: (value: string) => void;
}

/** The reason field. */
export function ReasonBox({ value, disabled, onChange }: ReasonBoxProps) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="text-small text-muted">
        Why? This is stored with your answer.
      </label>
      <textarea
        id={id}
        value={value}
        disabled={disabled}
        maxLength={REASON_LIMIT}
        rows={3}
        onChange={(event) => onChange(event.target.value)}
        className="mt-1 w-full resize-y rounded-control border border-line bg-surface px-3 py-2 text-sm text-ink disabled:text-label"
        placeholder="What you checked and what it showed"
      />
    </div>
  );
}
