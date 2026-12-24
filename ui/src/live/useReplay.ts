// File: ui/src/live/useReplay.ts
// Purpose: The what-if replay of one payment, shared by the live side card and the Investigate screen. Every switch
// that is on goes to POST /what-if in one request, and changing any of them asks again with the rest. Nothing is
// stored by a replay, and turning every switch off brings the real decision back.

import { useCallback, useEffect, useState } from "react";

import { postWhatIf } from "@/api/engine/client";
import type { WhatIfResponse } from "@/api/engine/client";
import { ApiError } from "@/api/http";
import { whatIfRequest } from "@/lib/liveview";

/** What the replay currently shows and how to change it. */
export interface Replay {
  readonly switches: ReadonlySet<string>;
  /** The replayed answer, or null while the real decision is shown. */
  readonly replay: WhatIfResponse | null;
  /** Why a replay is not available, in words. */
  readonly message: string | null;
  readonly toggle: (feature: string) => void;
  readonly setSwitches: (switches: ReadonlySet<string>) => void;
  /** Turns every switch off. */
  readonly restore: () => void;
}

/** Replays one payment whenever its switches change. */
export function useReplay(bank: string, paymentId: string): Replay {
  const [switches, setSwitches] = useState<ReadonlySet<string>>(new Set());
  const [replay, setReplay] = useState<WhatIfResponse | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    const body = whatIfRequest(switches);
    setReplay(null);
    setMessage(null);
    if (body === null) {
      return;
    }
    const controller = new AbortController();
    postWhatIf(bank, paymentId, body, controller.signal)
      .then((result) => setReplay(result))
      .catch((error: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        if (error instanceof ApiError && error.status === 429) {
          setMessage(`Rate limited. Try again in ${error.retryAfter ?? 60} seconds.`);
        } else {
          setMessage(error instanceof Error ? error.message : "What-if replay is unavailable right now.");
        }
      });
    return () => controller.abort();
  }, [bank, paymentId, switches]);

  const restore = useCallback(() => setSwitches(new Set()), []);

  function toggle(feature: string): void {
    const next = new Set(switches);
    if (!next.delete(feature)) {
      next.add(feature);
    }
    setSwitches(next);
  }

  return { switches, replay, message, toggle, setSwitches, restore };
}
