// File: ui/playwright.showcase.config.ts
// Purpose: Runs only the Level 20 part u browser checks against the production build and the two loopback APIs
// (the console API on 8100 and the Testbed API on 8200), writing one JSON report whose path the showcase passes in.

import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  testMatch: ["showcase-u.spec.ts", "showcase-u21.spec.ts"],
  outputDir: "test-results/showcase-u-artifacts",
  fullyParallel: false,
  workers: 1,
  timeout: 120_000,
  reporter: [
    ["json", { outputFile: process.env.SHOWCASE_PLAYWRIGHT_JSON ?? "test-results/showcase-u/report.json" }],
    ["list"],
  ],
  use: {
    baseURL: "http://127.0.0.1:4173",
    trace: "off",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    command: "npm run preview -- --port 4173 --strictPort",
    url: "http://127.0.0.1:4173",
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
