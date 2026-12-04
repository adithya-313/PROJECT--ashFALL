// File: ui/src/lib/bank.ts
// Purpose: Reads and writes the selected bank in the URL query string. The bank is only ever remembered in the
// URL, never in local storage, so a copied link shows the same bank and an old tab cannot silently keep another.

import { DEFAULT_BANK } from "@/routes";

/**
 * Reads the bank named in a query string.
 *
 * @param search A query string such as "?bank=bank_1" (with or without the leading "?").
 * @param knownBanks The banks the console actually offers.
 * @returns The requested bank when it is known, otherwise DEFAULT_BANK.
 */
export function readBankFromSearch(search: string, knownBanks: readonly string[]): string {
  const requested = new URLSearchParams(search).get("bank");
  if (requested !== null && knownBanks.includes(requested)) {
    return requested;
  }
  return DEFAULT_BANK;
}

/**
 * Returns the query string with the bank set, keeping every other parameter.
 *
 * @param search The current query string (with or without the leading "?").
 * @param bank The bank to select.
 * @returns A query string that starts with "?".
 */
export function writeBankToSearch(search: string, bank: string): string {
  const params = new URLSearchParams(search);
  params.set("bank", bank);
  return `?${params.toString()}`;
}
