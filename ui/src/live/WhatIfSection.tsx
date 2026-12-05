// File: ui/src/live/WhatIfSection.tsx
// Purpose: Section 05 of the X-ray panel: the what-if switches, including the model-server-down switch for
// model decisions.

import type { DecisionDetailResponse } from "@/api/engine/client";

type WhatIfSectionProps = {
  detail: DecisionDetailResponse;
  activeSwitches: Set<string>;
  rateLimitMessage: string | null;
  onToggle: (feature: string) => void;
};

export function WhatIfSection({ detail, activeSwitches, rateLimitMessage, onToggle }: WhatIfSectionProps) {
  const showModelSwitch = detail.decision_path === "model";
  const loggedValues = (detail as { logged_values?: Record<string, unknown> | null }).logged_values ?? null;

  function loggedValueFor(feature: string): unknown {
    const fromSwitch = (detail.switches ?? []).find((item) => item.feature === feature) as
      | { logged_value?: unknown }
      | undefined;
    if (fromSwitch && Object.prototype.hasOwnProperty.call(fromSwitch, "logged_value")) {
      return fromSwitch.logged_value;
    }
    if (loggedValues && Object.prototype.hasOwnProperty.call(loggedValues, feature)) {
      return loggedValues[feature];
    }
    return undefined; // unknown -> offer (preserve existing behaviour)
  }

  const editableSwitches = (detail.switches ?? []).filter((item) => {
    const value = loggedValueFor(item.feature);
    return value !== null; // hide only when explicitly null
  });

  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs font-semibold text-label">05 WHAT IF</p>
      {rateLimitMessage !== null ? <p className="mt-2 text-sm text-muted">{rateLimitMessage}</p> : null}
      <div className="mt-3 space-y-2">
        {editableSwitches.map((item) => (
          <label key={item.feature} className="flex items-center gap-2 text-sm text-ink">
            <input type="checkbox" checked={activeSwitches.has(item.feature)} onChange={() => onToggle(item.feature)} />
            <span>{item.label}</span>
            <span className="text-xs text-muted">{item.change}</span>
          </label>
        ))}
        {showModelSwitch ? (
          <label className="flex items-center gap-2 text-sm text-ink">
            <input type="checkbox" checked={activeSwitches.has("model_server_down")} onChange={() => onToggle("model_server_down")} />
            <span>Model server is down</span>
          </label>
        ) : null}
      </div>
    </section>
  );
}
