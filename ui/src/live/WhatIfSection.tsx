// File: ui/src/live/WhatIfSection.tsx
// Purpose: The What if tab: the switches GET /decisions/{payment} offers, plus "Model server is down" for a model
// decision. Every switch that is on is replayed together by POST /what-if; an error shows the API's message.

import type { DecisionDetailResponse } from "@/api/engine/client";
import { MODEL_DOWN_SWITCH } from "@/lib/liveview";

interface WhatIfSectionProps {
  readonly detail: DecisionDetailResponse;
  readonly activeSwitches: ReadonlySet<string>;
  readonly message: string | null;
  readonly onToggle: (feature: string) => void;
}

/** One switch row. */
function Switch({ label, note, checked, onChange }: {
  readonly label: string;
  readonly note: string;
  readonly checked: boolean;
  readonly onChange: () => void;
}) {
  return (
    <label className="flex min-h-14 cursor-pointer items-center gap-3 border-b border-line-subtle text-sm text-ink">
      <span>
        {label}
        <span className="block text-small text-muted">{note}</span>
      </span>
      <input type="checkbox" checked={checked} onChange={onChange} className="ml-auto h-6 w-6 accent-ink" />
    </label>
  );
}

/** The what-if switches. */
export function WhatIfSection({ detail, activeSwitches, message, onToggle }: WhatIfSectionProps) {
  const loggedValues = (detail as { logged_values?: Record<string, unknown> | null }).logged_values ?? null;
  const offered = (detail.switches ?? []).filter((item) => {
    // A switch whose logged value is null has nothing to change, so it is not offered.
    const own = item as { logged_value?: unknown };
    return own.logged_value !== null && loggedValues?.[item.feature] !== null;
  });
  return (
    <>
      <p className="text-small text-muted">Replays this payment with changes. Nothing is saved.</p>
      {message === null ? null : <p className="mt-2 text-sm text-amber">{message}</p>}
      {offered.map((item) => (
        <Switch
          key={item.feature}
          label={item.label}
          note={item.change}
          checked={activeSwitches.has(item.feature)}
          onChange={() => onToggle(item.feature)}
        />
      ))}
      {detail.decision_path === "model" ? (
        <Switch
          label="Model server is down"
          note="answers through the rules"
          checked={activeSwitches.has(MODEL_DOWN_SWITCH)}
          onChange={() => onToggle(MODEL_DOWN_SWITCH)}
        />
      ) : null}
    </>
  );
}
