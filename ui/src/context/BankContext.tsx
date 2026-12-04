// File: ui/src/context/BankContext.tsx
// Purpose: Shares the selected bank, the offered banks and the select action with the shell and every page.
// A page never reads local storage or a global variable; it asks this context.

import { createContext, useContext } from "react";

/** The result of loading the bank list. */
export type BanksState =
  | { readonly kind: "loading" }
  | { readonly kind: "ready"; readonly banks: readonly string[] }
  | { readonly kind: "unavailable" };

/** What every screen can read about the bank selection. */
export interface BankContextValue {
  /** The bank in the URL, or DEFAULT_BANK when the URL names none that exists. */
  readonly bank: string;
  /** The bank list and whether it has loaded. */
  readonly banks: BanksState;
  /** Selects a bank by writing it to the URL. */
  readonly selectBank: (bank: string) => void;
}

const BankContext = createContext<BankContextValue | null>(null);

/**
 * Returns the bank selection. Throws when used outside the provider, so a screen can never quietly render another
 * bank's data because the provider was forgotten.
 */
export function useBank(): BankContextValue {
  const value = useContext(BankContext);
  if (value === null) {
    throw new Error("useBank must be used inside the bank provider");
  }
  return value;
}

/** Provides the bank selection to the shell and the pages. */
export const BankContextProvider = BankContext.Provider;
