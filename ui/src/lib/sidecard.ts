// File: ui/src/lib/sidecard.ts
// Purpose: The close rules of the side card, as pure functions so Vitest can prove them without a browser. The card
// closes by its button, by Escape, or by dragging its header: sideways (to the right) on a desktop and downwards on
// a phone. Distances are screen pixels from the pointer events; nothing here reads an API.

/** At and below this window width the card is a bottom sheet, so it is dragged down instead of sideways. */
export const SHEET_MAX_WIDTH = 1080;

/** A drag longer than this closes the card. */
export const CLOSE_DRAG_PX = 120;

/**
 * Turns a pointer movement into how far the card follows it.
 *
 * @param dx Pixels moved right since the drag began.
 * @param dy Pixels moved down since the drag began.
 * @param sheet True when the card is a bottom sheet.
 * @returns The offset along the closing direction; the card never moves the opposite way.
 */
export function dragOffset(dx: number, dy: number, sheet: boolean): number {
  return Math.max(0, sheet ? dy : dx);
}

/**
 * Says whether releasing at this offset closes the card.
 *
 * @param offset The offset from dragOffset.
 * @returns True past CLOSE_DRAG_PX; shorter drags spring back.
 */
export function dragCloses(offset: number): boolean {
  return offset > CLOSE_DRAG_PX;
}

/**
 * Says whether a key press closes the card.
 *
 * @param key The KeyboardEvent key.
 * @param alreadyUsed True when a menu or dialog above the card already acted on the key.
 * @returns True only for an unused Escape.
 */
export function keyCloses(key: string, alreadyUsed: boolean): boolean {
  return key === "Escape" && !alreadyUsed;
}
