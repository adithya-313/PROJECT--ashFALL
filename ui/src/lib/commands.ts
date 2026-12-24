// File: ui/src/lib/commands.ts
// Purpose: Builds the command menu's entries from the route list and from what the reader types. The filtering
// is pure, so the menu and its tests agree on exactly which entries a query produces.

import { ROUTES } from "@/routes";

/** One entry in the command menu: a label and the console path it opens. */
export interface Command {
  /** Stable identifier, unique within one list. */
  readonly id: string;
  /** Text the reader sees. */
  readonly label: string;
  /** The path the menu navigates to. */
  readonly path: string;
  /** Words the filter searches, in addition to the label. */
  readonly keywords: readonly string[];
}

/** Every route that opens by itself as a command, in the route list's order. A path with a ":" needs an id first. */
export function routeCommands(): Command[] {
  return ROUTES.filter((route) => !route.path.includes(":")).map((route) => ({
    id: route.id,
    label: route.label,
    path: route.path,
    keywords: route.keywords,
  }));
}

/**
 * Filters the route commands by a typed query. An empty query keeps every route; otherwise a command matches when
 * the query appears in its label or in one of its keywords, ignoring case.
 *
 * @param query What the reader has typed so far.
 * @returns Matching route commands, in the route list's order.
 */
export function filterRouteCommands(query: string): Command[] {
  const trimmed = query.trim().toLowerCase();
  if (trimmed === "") {
    return routeCommands();
  }
  return routeCommands().filter((command) => {
    if (command.label.toLowerCase().includes(trimmed)) {
      return true;
    }
    return command.keywords.some((keyword) => keyword.toLowerCase().includes(trimmed));
  });
}

/**
 * Turns a typed "payment <id>" or "account <id>" into the matching command. Anything else produces no entry.
 * The account command needs only an id; the payment command opens the live feed with the id in the query, because
 * a dedicated payment page is not part of this round.
 *
 * @param query What the reader has typed so far.
 * @returns Zero or one direct-navigation command.
 */
export function directCommands(query: string): Command[] {
  const words = query.trim().split(/\s+/);
  if (words.length < 2) {
    return [];
  }
  const target = words[0]?.toLowerCase();
  const identifier = words.slice(1).join(" ").trim();
  if (identifier === "") {
    return [];
  }
  if (target === "payment") {
    return [
      {
        id: `payment:${identifier}`,
        label: `Payment ${identifier}`,
        path: `/engine/live?payment=${encodeURIComponent(identifier)}`,
        keywords: [],
      },
    ];
  }
  if (target === "account") {
    return [
      {
        id: `account:${identifier}`,
        label: `Account ${identifier}`,
        path: `/engine/accounts/${encodeURIComponent(identifier)}`,
        keywords: [],
      },
    ];
  }
  return [];
}
