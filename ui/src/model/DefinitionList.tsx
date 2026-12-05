// File: ui/src/model/DefinitionList.tsx
// Purpose: Renders a saved model file's values as definition lists and small tables, so the page never prints
// raw JSON. A SHA-256 digest is shortened to 12 characters, with the full value in the title and a copy button.

import { DefinitionListValue } from "./value";

/** True for a plain JSON object (not null, not an array). */
export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Renders any stored value: object → definition list, array of objects → table, other arrays → list. */
export function DefinitionList({ value, testId }: { value: unknown; testId?: string }) {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return (
        <p className="text-xs text-muted" data-testid={testId}>
          empty
        </p>
      );
    }
    if (value.every(isPlainObject)) {
      const keys = Array.from(new Set(value.flatMap((row) => Object.keys(row as Record<string, unknown>))));
      return (
        <div className="overflow-x-auto" data-testid={testId}>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-muted">
                {keys.map((key) => (
                  <th key={key} className="py-1 pr-3 font-normal">
                    {key}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {value.map((row, index) => (
                <tr key={index} className="border-t border-line">
                  {keys.map((key) => (
                    <td key={key} className="py-1 pr-3 align-top">
                      <DefinitionListValue value={(row as Record<string, unknown>)[key]} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }
    return (
      <ul className="space-y-1 text-xs" data-testid={testId}>
        {value.map((item, index) => (
          <li key={index}>
            <DefinitionListValue value={item} />
          </li>
        ))}
      </ul>
    );
  }

  if (isPlainObject(value)) {
    const entries = Object.entries(value);
    if (entries.length === 0) {
      return (
        <p className="text-xs text-muted" data-testid={testId}>
          empty
        </p>
      );
    }
    return (
      <dl className="space-y-1 text-xs" data-testid={testId}>
        {entries.map(([key, entry]) => (
          <div key={key} className="flex flex-wrap gap-2">
            <dt className="text-muted">{key}</dt>
            <dd className="min-w-0 break-words text-ink">
              <DefinitionListValue value={entry} />
            </dd>
          </div>
        ))}
      </dl>
    );
  }

  return (
    <p className="text-xs text-ink" data-testid={testId}>
      <DefinitionListValue value={value} />
    </p>
  );
}
