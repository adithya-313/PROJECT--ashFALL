// File: ui/scripts/types-check.mjs
// Purpose: Regenerates both TypeScript schema files into a temporary folder and fails when either differs from the
// committed file. It never rewrites the committed files, so a stale type cannot pass CI by accident.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const cli = join(process.cwd(), "node_modules", "openapi-typescript", "bin", "cli.js");
const pairs = [
  { document: "openapi/engine.json", committed: "src/api/engine/schema.ts" },
  { document: "openapi/testbed.json", committed: "src/api/testbed/schema.ts" },
];

const workDir = mkdtempSync(join(tmpdir(), "ashfall-types-"));
let drifted = false;

try {
  for (const pair of pairs) {
    const regenerated = join(workDir, pair.committed.replaceAll("/", "-"));
    execFileSync(process.execPath, [cli, pair.document, "-o", regenerated], { stdio: "inherit" });
    if (!readFileSync(regenerated).equals(readFileSync(pair.committed))) {
      console.error(`${pair.committed} differs from ${pair.document}; run npm run types:generate.`);
      drifted = true;
    }
  }
} finally {
  rmSync(workDir, { recursive: true, force: true });
}

if (drifted) {
  process.exit(1);
}

console.log("Generated types match the committed OpenAPI documents.");
