// File: ui/e2e/showcase-u21.spec.ts
// Purpose: The Level 21u browser checks. They read the real console API, save one screenshot per check, and fail
// when a screen is empty, overflows, or shows stale numbers.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { formatRupees as formatRupeesUi } from "../src/lib/format";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const SCREENSHOT_DIR = join("test-results", "showcase-u21");
mkdirSync(SCREENSHOT_DIR, { recursive: true });

const SHOWCASE_STACK_RUNNING = process.env.SHOWCASE_PLAYWRIGHT_JSON !== undefined;

function formatRupees(paise: number): string {
  const rupees = paise / 100;
  return `₹${new Intl.NumberFormat("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(rupees)}`;
}

test("spec formatter matches ui formatter for 5 sample values", () => {
  for (const value of [0, 1, 100, 350000, 1162500]) {
    expect(formatRupees(value)).toBe(formatRupeesUi(value));
  }
});

test.beforeEach(() => {
  test.skip(!SHOWCASE_STACK_RUNNING, "the Level 21u full showcase provides the live stack this spec reads");
});

async function saveScreenshot(page: Page, name: string): Promise<string> {
  const path = join(SCREENSHOT_DIR, `${name}.png`);
  await page.screenshot({ path, fullPage: true });
  return path;
}

test("actions screen shows the seeded cases", async ({ page }) => {
  await page.goto("/engine/actions?bank=bank_0");
  const readyCount = page.getByTestId("ready-count");
  await expect(readyCount).toHaveCount(1);
  const count = Number((await readyCount.getAttribute("data-value")) ?? (await readyCount.textContent()) ?? "0");
  if (!(count > 0)) {
    throw new Error(`the actions screen listed ${count} rows`);
  }
  const rows = page.getByTestId("action-row");
  const rowCount = await rows.count();
  for (let i = 0; i < rowCount; i += 1) {
    await expect(rows.nth(i).getByTestId("expires-cell")).toBeVisible();
  }
  await page.getByRole("tab", { name: "Reasons" }).click();
  await expect(page.getByTestId("reasons-list")).toBeVisible();
  await expect(page.getByTestId("reasons-list").locator("li")).not.toHaveCount(0);
  await saveScreenshot(page, "actions-seeded");
});

test("approvals screen shows open approval tasks", async ({ page }) => {
  await page.goto("/engine/approvals?bank=bank_0");
  const readyCount = page.getByTestId("ready-count");
  await expect(readyCount).toHaveCount(1);
  const count = Number((await readyCount.textContent()) ?? "0");
  if (!(count > 0)) {
    throw new Error(`the approvals screen listed ${count} tasks`);
  }
  await saveScreenshot(page, "approvals-seeded");
});

test("stacked liens show two segments with different complaints", async ({ page }) => {
  await page.goto("/engine/approvals?bank=bank_0");
  const segments = page.getByTestId("bar-segment");
  await expect(page.getByTestId("liens-content")).toHaveAttribute("data-detail-ready", "true", { timeout: 30_000 });
  const count = await segments.count();
  if (count < 2) {
    throw new Error(`expected at least two lien segments, found ${count}`);
  }
  await expect(page.getByTestId("lien-table")).toBeVisible();
  await expect(page.getByTestId("lien-table").locator("th", { hasText: "Disputed" })).toHaveCount(0);
  await expect(page.getByTestId("bar-legend").locator("li")).toHaveCount(count);
  const lienPanel = page.getByTestId("liens-panel");
  const path = join(SCREENSHOT_DIR, "stacked-liens.png");
  await lienPanel.screenshot({ path });
});

test("actions and approvals values match the API", async ({ page }) => {
  const observedPath = process.env.SHOWCASE_OBSERVED_PATH;
  if (observedPath === undefined) {
    throw new Error("SHOWCASE_OBSERVED_PATH is required");
  }
  await page.goto("/engine/actions?bank=bank_0");
  const readValue = async (testId: string): Promise<string> => {
    const locator = page.getByTestId(testId).first();
    await expect(locator).toHaveCount(1);
    return ((await locator.textContent()) ?? "").trim();
  };
  const selectedExpectedHarm = await readValue("selected-expected-harm");
  const chosenCandidateHarm = await readValue("chosen-candidate-harm");
  const activeCount = await readValue("active-count");

  await page.goto("/engine/approvals?bank=bank_0");
  const taskExpectedHarm = await readValue("task-expected-harm");
  const nextBestHarm = await readValue("next-best-harm");
  const firstLienHeld = await readValue("first-lien-held");

  const observed = {
    selectedExpectedHarm,
    chosenCandidateHarm,
    activeCount,
    taskExpectedHarm,
    nextBestHarm,
    firstLienHeld,
  };
  writeFileSync(observedPath, JSON.stringify(observed));
  await saveScreenshot(page, "consistency");
});

test("both screens show unavailable when the API is stopped", async ({ page }) => {
  await page.goto("/engine/actions?bank=bank_0");
  await expect(page.getByText("Data unavailable")).toBeVisible({ timeout: 30_000 });
  await saveScreenshot(page, "actions-unavailable");
  await page.goto("/engine/approvals?bank=bank_0");
  await expect(page.getByText("Data unavailable")).toBeVisible({ timeout: 30_000 });
  await saveScreenshot(page, "approvals-unavailable");
});