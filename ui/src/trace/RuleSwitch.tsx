// File: ui/src/trace/RuleSwitch.tsx
// Purpose: The switch between the two allocation rules. It only picks which stored amounts are shown.

import type { Rule } from "@/lib/trace";

const RULES: readonly { readonly rule: Rule; readonly label: string }[] = [
  { rule: "fifo", label: "Oldest first (FIFO)" },
  { rule: "proportional", label: "In proportion" },
];

/** Two buttons, one pressed. */
export function RuleSwitch({ rule, onChange }: { readonly rule: Rule; readonly onChange: (rule: Rule) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <span className="text-small text-muted" id="rule-question">
        Whose money leaves an account first?
      </span>
      <div className="seg" role="group" aria-labelledby="rule-question">
        {RULES.map((item) => (
          <button key={item.rule} type="button" className="seg-item" aria-pressed={rule === item.rule} onClick={() => onChange(item.rule)}>
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
}
