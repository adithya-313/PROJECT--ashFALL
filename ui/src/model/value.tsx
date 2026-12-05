// File: ui/src/model/value.tsx
// Purpose: One stored value. Scalars print as they are stored; a SHA-256 digest is shortened to 12 characters
// with the full value in the title and a copy button; an object or array goes back through DefinitionList.

import { isSha256, shortSha } from "./format";
import { DefinitionList } from "./DefinitionList";

/** Renders one stored value, never printing JSON punctuation. */
export function DefinitionListValue({ value }: { value: unknown }) {
  if (value === null || value === undefined) {
    return <span className="text-muted">—</span>;
  }
  if (isSha256(value)) {
    return (
      <span className="font-mono" title={value}>
        {shortSha(value)}
        <button
          type="button"
          className="ml-2 text-xs text-muted hover:text-ink"
          title={`copy ${value}`}
          onClick={() => void navigator.clipboard?.writeText(value)}
        >
          copy
        </button>
      </span>
    );
  }
  if (typeof value === "boolean" || typeof value === "number" || typeof value === "string") {
    return <span className="font-mono">{String(value)}</span>;
  }
  return <DefinitionList value={value} />;
}
