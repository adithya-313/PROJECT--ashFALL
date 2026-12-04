// File: ui/test/importGuard.test.ts
// Purpose: Proves the ESLint import restriction is real: the engine side may not import the Testbed client, the
// Testbed side may not import the engine client, and the opposite direction of each is accepted.
//
// HOW: ESLint's Node API lints text with a virtual file path, so the same flat config that `npm run lint` uses
// decides the result without adding a deliberately broken file to the source tree.

import { ESLint } from "eslint";
import { describe, expect, it } from "vitest";

const eslint = new ESLint({ cwd: process.cwd() });
const TESTBED_IMPORT = 'import { fetchShowcase } from "@/api/testbed/client";\n';
const ENGINE_IMPORT = 'import { fetchModel } from "@/api/engine/client";\n';
const RULE = "no-restricted-imports";

/** Returns the rule ids ESLint reported for one virtual file. */
async function lintRuleIds(source: string, filePath: string): Promise<string[]> {
  const results = await eslint.lintText(source, { filePath });
  const messages = results[0]?.messages ?? [];
  return messages.map((message) => message.ruleId ?? "unknown");
}

describe("the engine/testbed import guard", () => {
  it("refuses a Testbed client import from an engine file", async () => {
    const ruleIds = await lintRuleIds(TESTBED_IMPORT, "src/engine/importGuardFixture.ts");
    expect(ruleIds).toContain(RULE);
  });

  it("allows an engine client import from an engine file", async () => {
    const ruleIds = await lintRuleIds(ENGINE_IMPORT, "src/engine/importGuardFixture.ts");
    expect(ruleIds).not.toContain(RULE);
  });

  it("refuses an engine client import from a Testbed file", async () => {
    const ruleIds = await lintRuleIds(ENGINE_IMPORT, "src/testbed/importGuardFixture.ts");
    expect(ruleIds).toContain(RULE);
  });

  it("allows a Testbed client import from a Testbed file", async () => {
    const ruleIds = await lintRuleIds(TESTBED_IMPORT, "src/testbed/importGuardFixture.ts");
    expect(ruleIds).not.toContain(RULE);
  });
});
