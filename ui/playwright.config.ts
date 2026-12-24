// File: ui/playwright.config.ts
// Purpose: Runs the end-to-end state tests against the production build served by `vite preview` on loopback,
// using only Chromium. Screenshots and traces go under test-results/, which git ignores.

import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  outputDir: "test-results",
  fullyParallel: false,
  timeout: 30_000,
  reporter: [["list"]],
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
    // The Level 22u and 23u showcases start and stop the preview themselves, so their checks never race a server still closing.
    reuseExistingServer: process.env.SHOWCASE_U22_OBSERVED_DIR !== undefined || process.env.SHOWCASE_U23_OBSERVED_DIR !== undefined,
    timeout: 120_000,
  },
});
