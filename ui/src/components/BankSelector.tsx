// File: ui/src/components/BankSelector.tsx
// Purpose: Lets the reader choose which bank the console shows. The choice lives in the URL through the bank
// context; this component only renders the state of the bank list and reports a new choice.

import { useBank } from "@/context/BankContext";

/** A labelled select of the banks the API offers. */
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

  return (
    <label className="flex items-center gap-2 text-sm text-muted">
      <span className="text-label">Bank</span>
      <select
        value={bank}
        onChange={(event) => selectBank(event.target.value)}
        className="h-11 rounded-control border border-line bg-surface px-3 font-mono text-sm text-ink"
      >
        {banks.banks.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
    </label>
  );
}
