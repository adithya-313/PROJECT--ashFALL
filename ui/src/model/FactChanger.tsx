// File: ui/src/model/FactChanger.tsx
// Purpose: One fact gets another value, and the trees vote again. The API works it out and writes nothing.

import { useState } from "react";

import type { FactChange } from "@/api/engine/insideModel";
import { factWords, typedNumber, valueWords } from "@/lib/insideModel";
import type { ModelFact } from "@/lib/insideModel";

interface FactChangerProps {
  readonly facts: readonly ModelFact[];
  readonly busy: boolean;
  /** The API's refusal or a failed request, in words. */
  readonly problem: string | null;
  /** What the last change led to, in one line; null while the stored facts are shown. */
  readonly result: string | null;
  readonly onChange: (change: FactChange) => void;
  readonly onReset: () => void;
}

const FIELD = "min-h-11 w-full rounded-lg border border-line bg-raised px-3 text-sm text-ink";

/** The form. It opens on the fact the parent lists first. */
export function FactChanger({ facts, busy, problem, result, onChange, onReset }: FactChangerProps) {
  const [name, setName] = useState(facts[0]?.name ?? "");
  const [text, setText] = useState("");
  const fact = facts.find((item) => item.name === name);
  if (fact === undefined) {
    return null;
  }
  const words = fact.words ?? null;
  const value = words === null ? typedNumber(text) : text === "" ? null : text;
  return (
    <form
      className="box p-5"
      data-testid="fact-changer"
      onSubmit={(event) => {
        event.preventDefault();
        if (value !== null) {
          onChange({ fact: name, value });
        }
      }}
    >
      <h2 className="font-display text-section text-ink">Change one fact</h2>
      <p className="mt-1 text-small text-muted">The trees vote again. The stored decision stays as it is.</p>
      <label className="mt-4 block text-small text-muted" htmlFor="fact-name">
        Fact
      </label>
      <select
        id="fact-name"
        className={`${FIELD} mt-1`}
        value={name}
        onChange={(event) => {
          setName(event.target.value);
          setText("");
        }}
      >
        {facts.map((item) => (
          <option key={item.name} value={item.name}>
            {factWords(item.name)}
          </option>
        ))}
      </select>
      <p className="mt-2 text-small text-label">
        It was <span className="font-mono text-ink">{valueWords(fact.value)}</span>. {fact.definition ?? "The account model's stored score of the receiving account."}
      </p>
      <label className="mt-4 block text-small text-muted" htmlFor="fact-value">
        New value
      </label>
      {words === null ? (
        <input id="fact-value" className={`${FIELD} mt-1 font-mono`} inputMode="decimal" autoComplete="off" value={text} onChange={(event) => setText(event.target.value)} />
      ) : (
        <select id="fact-value" className={`${FIELD} mt-1`} value={text} onChange={(event) => setText(event.target.value)}>
          <option value="">Choose</option>
          {words.map((word) => (
            <option key={word} value={word}>
              {word.replaceAll("_", " ")}
            </option>
          ))}
        </select>
      )}
      <div className="mt-4 flex flex-wrap gap-2">
        <button type="submit" className="btn" disabled={busy || value === null}>
          Vote again
        </button>
        <button type="button" className="ctl" disabled={busy} onClick={() => onChange({ fact: name, value: null })}>
          Take it as not known
        </button>
        {result !== null ? (
          <button type="button" className="ctl" disabled={busy} onClick={onReset}>
            Back to the stored facts
          </button>
        ) : null}
      </div>
      {/* The votes stand above this form and may be out of sight, so the outcome is said here as well. */}
      <p className={`mt-3 min-h-5 text-small ${problem === null ? "text-ink" : "text-ember-text"}`} role="status" data-testid="change-result">
        {problem ?? result}
      </p>
    </form>
  );
}
