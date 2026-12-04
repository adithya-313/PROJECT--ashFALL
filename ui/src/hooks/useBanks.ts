// File: ui/src/hooks/useBanks.ts
// Purpose: Loads the bank identifiers the console offers from the engine API once per mount, and reports loading,
// success or failure without keeping stale data.

import { useEffect, useState } from "react";

import type { BanksState } from "@/context/BankContext";

/**
 * Loads /v1/console/banks through the dev proxy.
 *
 * @returns The loading, ready or unavailable state; an aborted request leaves no state change behind.
 */
export function useBanks(): BanksState {
  const [state, setState] = useState<BanksState>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();

    async function load(): Promise<void> {
      try {
        const response = await fetch("/api/engine/v1/console/banks", {
          signal: controller.signal,
          headers: { accept: "application/json" },
        });
        if (!response.ok) {
          setState({ kind: "unavailable" });
          return;
        }
        const body: unknown = await response.json();
        if (!isBanksBody(body)) {
          setState({ kind: "unavailable" });
          return;
        }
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

/** Checks that a parsed response really carries a string list under "banks". */
function isBanksBody(value: unknown): value is { banks: string[] } {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const banks = (value as { banks?: unknown }).banks;
  return Array.isArray(banks) && banks.every((bank) => typeof bank === "string");
}
