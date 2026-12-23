// File: ui/src/lib/dropdown.ts
// Purpose: The keyboard rules of the console's dropdown, as pure functions so Vitest can prove them without a
// browser: open and close, arrow and Home/End movement, type-to-jump, and the filter used when a list is long.
// Nothing here reads an API or holds state; the component keeps the state and applies the answers.

/** A list longer than this gets a search box instead of type-to-jump. */
export const SEARCH_ABOVE = 7;

/** Keys typed closer together than this belong to the same type-to-jump word. */
export const TYPEAHEAD_GAP_MS = 600;

/** What the dropdown remembers between key presses. */
export interface DropdownState {
  /** Whether the list is showing. */
  readonly open: boolean;
  /** The highlighted position in the list that is showing. */
  readonly active: number;
  /** The letters typed so far for type-to-jump. */
  readonly typed: string;
  /** When the last of those letters was typed, in milliseconds. */
  readonly typedAt: number;
}

/** A closed dropdown with nothing typed. */
export const CLOSED: DropdownState = { open: false, active: 0, typed: "", typedAt: 0 };

/** What one key press leads to. */
export interface DropdownStep {
  /** The next state. */
  readonly state: DropdownState;
  /** The option the reader chose with this key, when they chose one. */
  readonly chosen?: string;
  /** True when the dropdown used the key, so the browser must not act on it too. */
  readonly handled: boolean;
}

/**
 * Keeps the options that contain the search text, ignoring case.
 *
 * @param options Every option.
 * @param query The text in the search box.
 * @returns The matching options, in their original order.
 */
export function filterOptions(options: readonly string[], query: string): string[] {
  const wanted = query.trim().toLowerCase();
  return options.filter((option) => option.toLowerCase().includes(wanted));
}

/**
 * Opens the list with the current value highlighted.
 *
 * @param options The options that will show.
 * @param value The current value.
 * @returns The open state; the first option is highlighted when the value is not listed.
 */
export function openOn(options: readonly string[], value: string): DropdownState {
  return { ...CLOSED, open: true, active: Math.max(0, options.indexOf(value)) };
}

/** True for a single printed character, which type-to-jump uses. */
function isCharacter(key: string): boolean {
  return key.length === 1 && key !== " ";
}

/** Finds the option the typed letters jump to, starting after the current one for a fresh word. */
function jumpTarget(options: readonly string[], typed: string, active: number): number {
  const first = typed.length === 1 ? active + 1 : active;
  for (let step = 0; step < options.length; step += 1) {
    const index = (first + step) % options.length;
    if (options[index].toLowerCase().startsWith(typed)) {
      return index;
    }
  }
  return active;
}

/**
 * Applies one key press.
 *
 * @param state The current state.
 * @param key The KeyboardEvent key.
 * @param options The options showing (already filtered when there is a search box).
 * @param value The current value.
 * @param now The time of the key press in milliseconds.
 * @param searchable True when the list has a search box, which then owns typed characters and Space.
 * @returns The next state, the chosen option if any, and whether the key was used.
 */
export function dropdownKey(
  state: DropdownState,
  key: string,
  options: readonly string[],
  value: string,
  now: number,
  searchable: boolean,
): DropdownStep {
  if (!state.open) {
    if (key === "ArrowDown" || key === "ArrowUp" || key === "Enter" || key === " ") {
      return { state: openOn(options, value), handled: true };
    }
    if (isCharacter(key) && !searchable) {
      return dropdownKey(openOn(options, value), key, options, value, now, searchable);
    }
    return { state, handled: false };
  }

  if (key === "Escape") {
    return { state: CLOSED, handled: true };
  }
  if (key === "Tab") {
    // Not marked handled: focus must still move on.
    return { state: CLOSED, handled: false };
  }
  const last = Math.max(0, options.length - 1);
  if (key === "ArrowDown") {
    return { state: { ...state, active: Math.min(last, state.active + 1) }, handled: true };
  }
  if (key === "ArrowUp") {
    return { state: { ...state, active: Math.max(0, state.active - 1) }, handled: true };
  }
  if (key === "Home") {
    return { state: { ...state, active: 0 }, handled: true };
  }
  if (key === "End") {
    return { state: { ...state, active: last }, handled: true };
  }
  if (key === "Enter" || (key === " " && !searchable)) {
    const chosen = options[state.active];
    return chosen === undefined ? { state, handled: true } : { state: CLOSED, chosen, handled: true };
  }
  if (isCharacter(key) && !searchable) {
    const typed = (now - state.typedAt > TYPEAHEAD_GAP_MS ? "" : state.typed) + key.toLowerCase();
    const active = jumpTarget(options, typed, state.active);
    return { state: { ...state, active, typed, typedAt: now }, handled: true };
  }
  return { state, handled: false };
}
