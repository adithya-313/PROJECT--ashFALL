// File: ui/e2e/showcase-u25.spec.ts
// Purpose: The Level 25u browser checks, run by showcase/level_25_u.py against the real console API. What the panel
// showed is written to a file, and the showcase compares it with the database; this file never decides that a value
// is right.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

/** Set by the showcase: the folders for screenshots and observed values, and the address of the case. */
const SCREENSHOT_DIR = process.env.SHOWCASE_U25_SCREENSHOT_DIR ?? "";
const OBSERVED_DIR = process.env.SHOWCASE_U25_OBSERVED_DIR;
const CASE = process.env.SHOWCASE_U25_CASE ?? "";

test.beforeEach(() => {
  test.skip(OBSERVED_DIR === undefined, "the Level 25u showcase provides the API and the cases");
});

/** Saves the whole page. */
async function save(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: join(SCREENSHOT_DIR, `${name}.png`), fullPage: true });
}

/** Hands what a screen showed to the showcase. */
function observed(name: string, values: unknown): void {
  writeFileSync(join(OBSERVED_DIR ?? "", `${name}.json`), JSON.stringify(values));
}

/** What the panel shows of a checked text. The words for screen readers are cut off from each value. */
async function checkedPanel(page: Page) {
  await page.goto(CASE);
  const panel = page.getByTestId("copilot");
  await expect(panel.getByTestId("copilot-text")).toBeVisible();
  await panel.getByTestId("copilot-summary").click();
  return {
    values: await panel.getByTestId("copilot-value").evaluateAll((items) =>
      items.map((item) => ({
        text: (item.firstChild?.textContent ?? "").trim(),
        verified: item.getAttribute("data-verified") === "true",
      })),
    ),
    listed: await panel.locator("details li > span:first-child").allTextContents(),
    text: await panel.getByTestId("copilot-text").textContent(),
    cautions: await panel.getByTestId("copilot-cautions").locator("li").allTextContents(),
    summary: ((await panel.getByTestId("copilot-summary").textContent()) ?? "").trim(),
    score: await panel.getByTestId("copilot-score").textContent(),
  };
}

test("25u-1 the panel shows the stored explanation", async ({ page }) => {
  const seen = await checkedPanel(page);
  const sinceThen = await page.getByTestId("copilot-since-then").textContent();
  await save(page, "explained");
  observed("25u-1", { ...seen, sinceThen });
});

test("25u-2 little evidence looks like little evidence", async ({ page }) => {
  const seen = await checkedPanel(page);
  await save(page, "little-evidence");
  observed("25u-2", seen);
});

test("25u-3 the case is decided without the copilot", async ({ page }) => {
  await page.goto(CASE);
  const panel = page.getByTestId("copilot");
  await expect(panel).toContainText("No explanation has been written");
  const state = await panel.getAttribute("data-state");
  const values = await panel.getByTestId("copilot-value").count();
  await save(page, "without-copilot");
  const decide = page.getByTestId("decide-panel");
  await decide.getByRole("radio", { name: /honest customer/ }).check();
  await decide.getByRole("textbox").fill("SIMULATED: salary account, checked with the customer");
  await decide.getByRole("button").click();
  await expect(page.getByTestId("recorded-verdict")).toBeVisible();
  observed("25u-3", { state, values });
});
