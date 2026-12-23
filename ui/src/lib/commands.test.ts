// File: ui/src/lib/commands.test.ts
// Purpose: Proves the command menu finds routes by label or keyword, returns nothing when nothing matches, and
// turns only a complete "payment <id>" or "account <id>" into a direct jump.

import { describe, expect, it } from "vitest";

import { directCommands, filterRouteCommands } from "@/lib/commands";
import { ROUTES } from "@/routes";

describe("filterRouteCommands", () => {
  it("keeps every route that opens without an id for an empty query", () => {
    const openable = ROUTES.filter((route) => !route.path.includes(":"));
    expect(openable.length).toBeLessThan(ROUTES.length);
    expect(filterRouteCommands("").map((command) => command.id)).toEqual(openable.map((route) => route.id));
  });

  it("finds a route by part of its label, ignoring case", () => {
    expect(filterRouteCommands("MOD").map((command) => command.id)).toEqual(["engine-model"]);
  });

  it("finds a route by one of its keywords", () => {
    expect(filterRouteCommands("showcase").map((command) => command.id)).toEqual(["testbed-proof"]);
  });

  it("returns nothing when nothing matches", () => {
    expect(filterRouteCommands("zzzz")).toEqual([]);
  });
});

describe("directCommands", () => {
  it("opens an account page for a typed account id", () => {
    expect(directCommands("account acc_42").map((command) => command.path)).toEqual([
      "/engine/accounts/acc_42",
    ]);
  });

  it("opens the live feed for a typed payment id", () => {
    expect(directCommands("payment pmt_9").map((command) => command.path)).toEqual([
      "/engine/live?payment=pmt_9",
    ]);
  });

  it("needs an id after the word", () => {
    expect(directCommands("account")).toEqual([]);
    expect(directCommands("payments pmt_9")).toEqual([]);
  });
});
