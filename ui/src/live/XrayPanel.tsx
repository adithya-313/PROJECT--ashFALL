// File: ui/src/live/XrayPanel.tsx
// Purpose: Composes the five X-ray sections into one aside, keeping LivePage free of section-level markup.

import { AnswerSection } from "./AnswerSection";
import { ScoreSection } from "./ScoreSection";
import { ReasonsSection } from "./ReasonsSection";
import { TimeSection } from "./TimeSection";
import { WhatIfSection } from "./WhatIfSection";
import type { LiveModel } from "./types";
import type { DecisionDetailResponse, ExplainResponse } from "@/api/engine/client";

type XrayPanelProps = {
  detail: DecisionDetailResponse;
  displayDetail: DecisionDetailResponse;
  isWhatIf: boolean;
  model: LiveModel | null;
  explain: ExplainResponse | null;
  explainLoading: boolean;
  thresholds: { hold: number; warn: number } | undefined;
  activeSwitches: Set<string>;
  rateLimitMessage: string | null;
  onRestore: () => void;
  onToggle: (feature: string) => void;
};

export function XrayPanel({
  detail,
  displayDetail,
  isWhatIf,
  model,
  explain,
  explainLoading,
  thresholds,
  activeSwitches,
  rateLimitMessage,
  onRestore,
  onToggle,
}: XrayPanelProps) {
  return (
    <aside className="space-y-4">
      <AnswerSection detail={detail} displayDetail={displayDetail} isWhatIf={isWhatIf} onRestore={onRestore} />
      <ScoreSection displayDetail={displayDetail} thresholds={thresholds} />
      <ReasonsSection detail={detail} model={model} explain={explain} explainLoading={explainLoading} />
      <TimeSection detail={detail} />
      <WhatIfSection detail={detail} activeSwitches={activeSwitches} rateLimitMessage={rateLimitMessage} onToggle={onToggle} />
    </aside>
  );
}
