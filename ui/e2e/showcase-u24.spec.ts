// File: ui/e2e/showcase-u24.spec.ts
// Purpose: The Level 24u browser checks, run by showcase/level_24_u.py against the real console API. What the screens
// showed is written to a file, and the showcase compares it with the saved report and the stored scores; this file
// never decides by itself that a number is right.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

/** Set by the showcase: the folders for screenshots and observed values. */
const SCREENSHOT_DIR = process.env.SHOWCASE_U24_SCREENSHOT_DIR ?? "";
const OBSERVED_DIR = process.env.SHOWCASE_U24_OBSERVED_DIR;

test.beforeEach(() => {
  test.skip(OBSERVED_DIR === undefined, "the Level 24u showcase provides the API, the report and the scores");
});

/** Saves the whole page. */
async function save(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: join(SCREENSHOT_DIR, `${name}.png`), fullPage: true });
}

/** Hands what a screen showed to the showcase. */
function observed(name: string, values: unknown): void {
  writeFileSync(join(OBSERVED_DIR ?? "", `${name}.json`), JSON.stringify(values));
}

/** Every row of a table as the texts of its cells, the row's own heading included. */
async function rows(page: Page, testId: string): Promise<string[][]> {
  return page
    .getByTestId(testId)
    .locator("tbody tr")
    .evaluateAll((items) => items.map((row) => Array.from(row.children, (cell) => (cell.textContent ?? "").trim())));
}

/** What the Ops page shows, as text. */
async function opsPage(page: Page) {
  await page.goto("/engine/ops?bank=bank_0");
  await expect(page.getByTestId("load-table")).toBeVisible();
  const load = await page
    .getByTestId("load-table")
    .locator("tbody tr")
    .evaluateAll((items) =>
      items.map((row) => ({
        name: (row.querySelector("th")?.textContent ?? "").trim(),
        peak: (row.querySelector('[data-testid="load-peak"]')?.textContent ?? "").trim(),
        steps: Array.from(row.querySelectorAll('[data-testid="load-step"]'), (cell) => ({
          held: cell.getAttribute("data-held") === "true",
          p99: (cell.querySelector('[data-testid="load-p99"]')?.textContent ?? "").trim(),
          p50: (cell.querySelector('[data-testid="load-p50"]')?.textContent ?? "").trim(),
          text: (cell.textContent ?? "").trim(),
        })),
      })),
    );
  return {
    load,
    overload: await rows(page, "overload-table"),
    lag: await rows(page, "lag-table"),
    inProcess: ((await page.getByTestId("in-process").textContent()) ?? "").trim(),
  };
}

test("24u-1 the ops page shows the saved report", async ({ page, request }) => {
  const seen = await opsPage(page);
  await save(page, "ops");
  const pictures: Array<{ status: number; type: string }> = [];
  for (const link of await page.getByTestId("saved-charts").getByRole("link").all()) {
    const answer = await request.get((await link.getAttribute("href")) ?? "");
    pictures.push({ status: answer.status(), type: answer.headers()["content-type"] ?? "" });
  }
  // There is nothing to press on this page: it shows a report and controls nothing.
  const buttons = await page.getByRole("article").getByRole("button").count();
  observed("24u-1", { ...seen, pictures, buttons });
});

test("24u-2 the account page shows the stored scores apart from the payments", async ({ page }) => {
  await page.goto("/engine/accounts/acc_scored?bank=bank_0");
  const section = page.getByTestId("account-risk");
  await expect(section).toBeVisible();
  await save(page, "account-risk");
  observed("24u-2", {
    state: await section.getAttribute("data-state"),
    rows: await rows(page, "account-risk"),
    words: ((await section.textContent()) ?? "").trim(),
    headings: await page.getByRole("heading", { level: 2 }).allTextContents(),
  });
});

test("24u-3 a bad report looks bad", async ({ page }) => {
  const seen = await opsPage(page);
  await save(page, "ops-bad-report");
  observed("24u-3", seen);
});

test("24u-4 nothing stored is said in words", async ({ page }) => {
  await page.goto("/engine/ops?bank=bank_0");
  await expect(page.getByText("No load report yet")).toBeVisible();
  const tables = await page.getByRole("table").count();
  await save(page, "ops-no-report");
  await page.goto("/engine/accounts/acc_unscored?bank=bank_0");
  const unscored = page.getByTestId("account-risk");
  await expect(unscored).toBeVisible();
  await save(page, "account-unscored");
  observed("24u-4", { tables, state: await unscored.getAttribute("data-state"), rows: await page.getByTestId("account-risk-row").count(), words: await unscored.textContent() });
});

test("24u-5 a silent score store is not the same as no score", async ({ page }) => {
  await page.goto("/engine/accounts/acc_scored?bank=bank_0");
  const section = page.getByTestId("account-risk");
  await expect(section).toBeVisible();
  await save(page, "account-store-down");
  observed("24u-5", {
    state: await section.getAttribute("data-state"),
    rows: await page.getByTestId("account-risk-row").count(),
    payments: await page.getByTestId("recent-payments").locator("tbody tr").count(),
  });
});

test("24u-6 the pages say unavailable while the API is stopped", async ({ page }) => {
  let screens = 0;
  for (const address of ["/engine/ops?bank=bank_0", "/engine/accounts/acc_scored?bank=bank_0"]) {
    await page.goto(address);
    await expect(page.getByText("Data unavailable")).toBeVisible();
    await expect(page.getByTestId("ready-count")).toHaveCount(0);
    await expect(page.getByRole("table")).toHaveCount(0);
    screens += 1;
  }
  await save(page, "api-stopped");
  observed("24u-6", { screens });
});
