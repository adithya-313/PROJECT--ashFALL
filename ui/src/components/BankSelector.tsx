// File: ui/src/components/BankSelector.tsx
// Purpose: Lets the reader choose which bank the console shows. The bank names come from the engine API's bank list
// through the bank context, and the choice lives in the URL. While the list loads, or if it cannot be read, this
// says so in words instead of offering a menu.

import { Dropdown } from "@/components/ui/Dropdown";
import { useBank } from "@/context/BankContext";

/** A dropdown of the banks the API offers. */
export function BankSelector() {
  const { bank, banks, selectBank } = useBank();

  if (banks.kind === "loading") {
    return (
      <span className="text-sm text-muted" role="status">
        Banks loading…
      </span>
    );
  }

  if (banks.kind === "unavailable") {
    return <span className="text-sm text-muted">Banks unavailable</span>;
  }

  return <Dropdown label="Bank" value={bank} options={banks.banks} onChange={selectBank} />;
}
