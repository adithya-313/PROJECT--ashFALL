// File: ui/src/hooks/useBanks.ts
// Purpose: Loads the bank identifiers the console offers from the engine API once per mount, and reports loading,
// success or failure without keeping stale data.

import { useEffect, useState } from "react";

import { fetchBanks } from "@/api/engine/client";
import type { BanksState } from "@/context/BankContext";

/**
 * Loads /v1/console/banks through the typed engine client.
 *
 * @returns The loading, ready or unavailable state; an aborted request leaves no state change behind.
 */
export function useBanks(): BanksState {
  const [state, setState] = useState<BanksState>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();

    async function load(): Promise<void> {
      try {
        const body = await fetchBanks(controller.signal);
        setState({ kind: "ready", banks: body.banks });
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setState({ kind: "unavailable" });
      }
    }

    void load();
    return () => controller.abort();
  }, []);

  return state;
}
