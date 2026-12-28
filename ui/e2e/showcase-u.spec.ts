// File: ui/e2e/showcase-u.spec.ts
// Purpose: The Level 20 part u browser checks. They read the real console API and Testbed API (no page.route
// mocks), save one screenshot per check, and fail with the measured number when a screen overflows or is empty.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const SCREENSHOT_DIR = join("test-results", "showcase-u");
mkdirSync(SCREENSHOT_DIR, { recursive: true });

// Only the Level 20u full showcase starts the live stack these checks read; the console's own Playwright suite has
// no API, so it skips this file instead of failing on empty screens.
const SHOWCASE_STACK_RUNNING = process.env.SHOWCASE_PLAYWRIGHT_JSON !== undefined;

test.beforeEach(() => {
  test.skip(!SHOWCASE_STACK_RUNNING, "the Level 20u full showcase provides the live stack this spec reads");
});

/** Saves one full-page screenshot and returns its path. */
async function saveScreenshot(page: Page, name: string): Promise<string> {
  const path = join(SCREENSHOT_DIR, `${name}.png`);
  await page.screenshot({ path, fullPage: true });
  return path;
}

test("live screen shows the run's decisions", async ({ page }) => {
  await page.goto("/engine/live?bank=bank_0");
  const readyCount = page.getByTestId("ready-count");
  await expect(readyCount).toHaveCount(1);
  const count = Number((await readyCount.textContent()) ?? "0");
  if (!(count > 0)) {
    throw new Error(`the live screen listed ${count} decisions, so it proves nothing`);
  }
  await saveScreenshot(page, "live-decisions");
});

test("x-ray shows each model decision's stored raw score", async ({ page }) => {
  const casesText = process.env.SHOWCASE_SCORE_RAW_CASES;
  const observedPath = process.env.SHOWCASE_SCORE_RAW_OBSERVED;
  if (casesText === undefined || observedPath === undefined) {
    throw new Error("SHOWCASE_SCORE_RAW_CASES and SHOWCASE_SCORE_RAW_OBSERVED are required");
  }
  const cases: Array<{ payment_id: string; expected_text: string }> = JSON.parse(casesText);
  if (cases.length === 0) {
    throw new Error("SHOWCASE_SCORE_RAW_CASES listed no model decision");
  }
  const observed: Array<{ payment_id: string; screen_text: string }> = [];
  for (const item of cases) {
    await page.goto(`/engine/live?bank=bank_0&payment=${encodeURIComponent(item.payment_id)}`);
    const locator = page.getByTestId("score-raw");
    await expect(locator).toBeVisible();
    const text = ((await locator.textContent()) ?? "").trim();
    observed.push({ payment_id: item.payment_id, screen_text: text });
    await page.screenshot({ path: join(SCREENSHOT_DIR, `score-raw-${item.payment_id}.png`), fullPage: true });
    if (text !== item.expected_text) {
      throw new Error(
        `${item.payment_id} shows ${JSON.stringify(text)}, the API score formats to ${JSON.stringify(item.expected_text)}`,
      );
    }
  }
  writeFileSync(observedPath, JSON.stringify(observed));
});

test("account with a long history has no horizontal overflow", async ({ page }) => {
  const account = process.env.SHOWCASE_ACCOUNT_ID;
  if (account === undefined || account === "") {
    throw new Error("SHOWCASE_ACCOUNT_ID is required for the long-history account check");
  }
  await page.goto(`/engine/accounts/${account}?bank=bank_0`);
  await expect(page.getByTestId("account-chart")).toBeVisible();
  await expect(page.getByTestId("ready-count")).toHaveCount(1);
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  await saveScreenshot(page, "account-long-history");
  if (overflow > 0) {
    throw new Error(`the account page overflows horizontally by ${overflow} px`);
  }
});

test("proof tab lists every built level", async ({ page }) => {
  await page.goto("/testbed/proof?bank=bank_0");
  await expect(page.getByTestId("proof-table")).toBeVisible();
  const rows = page.getByTestId("proof-row");
  const count = await rows.count();
  await saveScreenshot(page, "proof-tab");
  if (count === 0) {
    throw new Error("the proof tab listed no level");
  }
});

test("console shows unavailable while the API is stopped", async ({ page }) => {
  await page.goto("/engine/live?bank=bank_0");
  await expect(page.getByText("Data unavailable")).toBeVisible({ timeout: 30_000 });
  await saveScreenshot(page, "console-unavailable");
});

test("inside the model shows every vote, or says why it cannot", async ({ page }) => {
  const payment = process.env.SHOWCASE_INSIDE_PAYMENT;
  const observedPath = process.env.SHOWCASE_INSIDE_OBSERVED;
  if (payment === undefined || observedPath === undefined) {
    throw new Error("SHOWCASE_INSIDE_PAYMENT and SHOWCASE_INSIDE_OBSERVED are required");
  }
  await page.goto(`/engine/payments/${encodeURIComponent(payment)}/model?bank=bank_0`);
  await expect(page.getByTestId("vote-strip").or(page.getByText("No votes to show"))).toBeVisible();
  const votes = await page.getByTestId("vote-bar").evaluateAll((bars) => bars.map((bar) => Number(bar.getAttribute("data-vote"))));
  await saveScreenshot(page, `inside-model-${process.env.SHOWCASE_INSIDE_LABEL ?? "page"}`);
  const text = ((await page.getByRole("article").textContent()) ?? "").trim();
  writeFileSync(observedPath, JSON.stringify({ bars: votes.length, voteSum: votes.reduce((sum, vote) => sum + vote, 0), text }));
});
