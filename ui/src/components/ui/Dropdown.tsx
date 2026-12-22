// File: ui/src/components/ui/Dropdown.tsx
// Purpose: The console's one dropdown: a button that opens a listbox. It supports the keyboard fully, jumps as you
// type, adds a search box above seven options and becomes a bottom sheet on phones. The keyboard rules live in
// lib/dropdown.ts; this file draws the list and moves focus. The options are whatever the caller passes in.

import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";

import { Check, ChevronDown } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";

import { CLOSED, dropdownKey, filterOptions, openOn, SEARCH_ABOVE } from "@/lib/dropdown";

/** Space between the button and its panel, in pixels. */
const PANEL_GAP = 6;

/** Props of the dropdown. */
interface DropdownProps {
  /** What is being chosen, read out before the value (for example "Bank"). */
  readonly label: string;
  /** The current value. */
  readonly value: string;
  /** Every value on offer. */
  readonly options: readonly string[];
  /** Called with the newly chosen value. */
  readonly onChange: (value: string) => void;
}

/** A labelled button that opens a list of values. */
export function Dropdown({ label, value, options, onChange }: DropdownProps) {
  const [state, setState] = useState(CLOSED);
  const [query, setQuery] = useState("");
  const [position, setPosition] = useState({ top: 0, right: 0 });
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const reducedMotion = useReducedMotion();
  const id = useId();

  const searchable = options.length > SEARCH_ABOVE;
  const shown = searchable ? filterOptions(options, query) : options;

  function close(returnFocus: boolean): void {
    setState(CLOSED);
    setQuery("");
    if (returnFocus) {
      triggerRef.current?.focus();
    }
  }

  function choose(next: string): void {
    close(true);
    if (next !== value) {
      onChange(next);
    }
  }

  // The panel is drawn on the body, because the glass top bar would otherwise trap a fixed element inside itself.
  useLayoutEffect(() => {
    const trigger = triggerRef.current;
    if (!state.open || trigger === null) {
      return;
    }
    const box = trigger.getBoundingClientRect();
    setPosition({ top: box.bottom + PANEL_GAP, right: document.documentElement.clientWidth - box.right });
  }, [state.open]);

  useEffect(() => {
    if (state.open) {
      (searchable ? searchRef.current : listRef.current)?.focus();
    }
  }, [state.open, searchable]);

  useEffect(() => {
    if (!state.open) {
      return;
    }
    function handlePointerDown(event: PointerEvent): void {
      const target = event.target as Node;
      if (!panelRef.current?.contains(target) && !triggerRef.current?.contains(target)) {
        setState(CLOSED);
        setQuery("");
      }
    }
    window.addEventListener("pointerdown", handlePointerDown);
    return () => window.removeEventListener("pointerdown", handlePointerDown);
  }, [state.open]);

  function handleKeyDown(event: ReactKeyboardEvent): void {
    const step = dropdownKey(state, event.key, shown, value, event.timeStamp, searchable);
    if (step.handled) {
      event.preventDefault();
      event.stopPropagation();
    }
    setState(step.state);
    if (step.chosen !== undefined) {
      choose(step.chosen);
    } else if (state.open && !step.state.open) {
      // Focus goes back to the button first, so Tab then moves on from where the reader was.
      close(true);
    }
  }

  const activeId = shown[state.active] === undefined ? undefined : `${id}-${state.active}`;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={state.open}
        aria-label={`${label}: ${value}`}
        onClick={() => (state.open ? close(false) : setState(openOn(shown, value)))}
        onKeyDown={handleKeyDown}
        className="ctl justify-between font-mono text-ink"
      >
        {value}
        <ChevronDown aria-hidden="true" className="h-4 w-4 text-muted" />
      </button>

      {state.open
        ? createPortal(
            <motion.div
              ref={panelRef}
              className="dropdown-panel glass fixed z-50 min-w-[210px] rounded-panel p-1.5"
              style={{ top: position.top, right: position.right }}
              initial={reducedMotion === true ? false : { opacity: 0, scale: 0.96 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.18 }}
            >
              {searchable ? (
                <input
                  ref={searchRef}
                  value={query}
                  aria-label={`Search ${label}`}
                  aria-controls={`${id}-list`}
                  aria-activedescendant={activeId}
                  onChange={(event) => {
                    setQuery(event.target.value);
                    setState((current) => ({ ...current, active: 0 }));
                  }}
                  onKeyDown={handleKeyDown}
                  className="mb-1.5 h-11 w-full rounded-control border border-line bg-ground px-3 text-base text-ink"
                />
              ) : null}
              <ul
                ref={listRef}
                id={`${id}-list`}
                role="listbox"
                tabIndex={-1}
                aria-label={label}
                aria-activedescendant={activeId}
                onKeyDown={searchable ? undefined : handleKeyDown}
                className="max-h-[min(330px,46vh)] overflow-y-auto overscroll-contain"
              >
                {shown.map((option, index) => (
                  <li
                    key={option}
                    id={`${id}-${index}`}
                    role="option"
                    aria-selected={option === value}
                    onClick={() => choose(option)}
                    onPointerMove={() => setState((current) => ({ ...current, active: index }))}
                    className={`flex min-h-12 cursor-pointer items-center justify-between gap-3 rounded-control px-3 font-mono text-sm text-ink ${
                      index === state.active ? "bg-ink/15" : ""
                    }`}
                  >
                    {option}
                    {option === value ? <Check aria-hidden="true" className="h-4 w-4" /> : null}
                  </li>
                ))}
              </ul>
              {shown.length === 0 ? <p className="px-3 py-3 text-sm text-muted">No match.</p> : null}
            </motion.div>,
            document.body,
          )
        : null}
    </>
  );
}
