// File: ui/e2e/showcase-u22.spec.ts
// Purpose: The Level 22u browser checks, run by showcase/level_22_u.py against the real console API and its seeded,
// SIMULATED cases. Each test saves one screenshot. What the screens showed is written to a file, and the showcase
// compares it with the API; this file never decides by itself that a number is right.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

/** Set by the showcase: the folders for screenshots and observed values, the prepared case and its account. */
const SCREENSHOT_DIR = process.env.SHOWCASE_U22_SCREENSHOT_DIR ?? "";
const OBSERVED_DIR = process.env.SHOWCASE_U22_OBSERVED_DIR;
const CASE_ID = process.env.SHOWCASE_U22_CASE_ID ?? "";
const ACCOUNT_ID = process.env.SHOWCASE_U22_ACCOUNT_ID ?? "";

test.beforeEach(() => {
  test.skip(OBSERVED_DIR === undefined, "the Level 22u showcase provides the API and the cases these tests read");
});

/** Saves the visible window. */
async function save(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: join(SCREENSHOT_DIR, `${name}.png`) });
}

/** Hands what a screen showed to the showcase. */
function observed(name: string, values: unknown): void {
  writeFileSync(join(OBSERVED_DIR ?? "", `${name}.json`), JSON.stringify(values));
}

/** The text of every element with a test id, in page order. */
async function texts(page: Page, testId: string): Promise<string[]> {
  return (await page.getByTestId(testId).allTextContents()).map((text) => text.trim());
}

test("22u-1 the prepared case opens from the queue and shows its evidence", async ({ page }) => {
  await page.goto("/engine/cases?bank=bank_1");
  await page.getByTestId("case-row").getByRole("button", { name: ACCOUNT_ID }).click();
  await expect(page).toHaveURL(new RegExp(`/engine/cases/${CASE_ID}\\?bank=bank_1$`));
  await expect(page.getByRole("heading", { level: 1, name: ACCOUNT_ID })).toBeVisible();
  await expect(page.getByTestId("decide-panel")).toBeVisible();
  const evidence = {
    labels: await page.getByTestId("case-labels").locator("li").count(),
    actions: await page.getByTestId("case-actions").locator("li").count(),
    drawnPayments: await page.getByTestId("flow-payment").count(),
    folded: await texts(page, "flow-folded"),
  };
  await save(page, "case");

  await page.getByTestId("flow-payment").last().click();
  await expect(page).toHaveURL(/\/engine\/payments\//);
  await expect(page.getByTestId("verdict-word")).toBeVisible();
  observed("22u-1", {
    ...evidence,
    payment: {
      id: decodeURIComponent(new URL(page.url()).pathname.split("/").at(-1) ?? ""),
      decision: await texts(page, "verdict-word"),
      amount: await texts(page, "amount"),
      title: ((await page.getByRole("heading", { level: 2 }).first().textContent()) ?? "").trim(),
    },
  });
  await save(page, "investigate");
});

test("22u-3 the queue beyond capacity shows the overflow and the money at stake", async ({ page }) => {
  await page.goto("/engine/cases?bank=bank_0");
  await expect(page.getByTestId("capacity-row")).toBeVisible();
  observed("22u-3", {
    accounts: (await page.getByTestId("case-row").getByRole("button").allTextContents()).map((text) => text.trim()),
    harms: await texts(page, "waiting-harm"),
    totalOpen: await texts(page, "total-open"),
    capacity: await texts(page, "capacity"),
    overflowCount: await texts(page, "overflow-count"),
    overflowHarm: await texts(page, "overflow-harm"),
  });
  await save(page, "queue-overflow");

  await page.goto("/engine/cases?bank=bank_2");
  await expect(page.getByRole("heading", { name: "No case is waiting" })).toBeVisible();
  await save(page, "queue-empty");
});

test("22u-2 one verdict and one approval answer are given on screen", async ({ page }) => {
  await page.goto(`/engine/cases/${CASE_ID}?bank=bank_1`);
  const panel = page.getByTestId("decide-panel");
  await panel.getByRole("radio").nth(1).check();
  await panel.getByRole("textbox").fill("SIMULATED: salary account, checked with the customer");
  await panel.getByRole("button", { name: "Close as Genuine" }).click();
  await expect(page.getByTestId("recorded-verdict")).toContainText("Genuine");
  await save(page, "case-decided");

  await page.goto("/engine/shadow-log?bank=bank_1");
  await expect(page.getByTestId("log-table")).toBeVisible();
  const log = {
    total: await texts(page, "log-total"),
    known: await texts(page, "log-known"),
    rows: await texts(page, "log-row"),
  };
  await save(page, "shadow-log");

  await page.goto("/engine/approvals?bank=bank_0");
  const before = Number(await page.getByTestId("ready-count").textContent());
  const tasks = {
    accounts: await page.getByTestId("approval-item").getByRole("link", { name: /^sim-/ }).allTextContents(),
    probabilities: await texts(page, "task-probability"),
  };
  await page.getByRole("textbox").first().fill("SIMULATED: two complaints confirmed by phone");
  await page.getByRole("button", { name: "Approve" }).first().click();
  await expect(page.getByTestId("answer-notice")).toContainText("Active");
  await expect(page.getByTestId("ready-count")).toHaveText(String(before - 1));
  observed("22u-2", { log, tasks, answer: (await page.getByTestId("answer-notice").textContent()) ?? "" });
  await save(page, "approval-answered");
});

test("22u-4 every case screen says unavailable while the API is stopped", async ({ page }) => {
  const paths = ["/engine/cases", `/engine/cases/${CASE_ID}`, "/engine/shadow-log", "/engine/approvals"];
  let unavailable = 0;
  for (const path of paths) {
    await page.goto(`${path}?bank=bank_1`);
    await expect(page.getByText("Data unavailable")).toBeVisible();
    await expect(page.getByTestId("ready-count")).toHaveCount(0);
    unavailable += 1;
  }
  observed("22u-4", { screens: paths.length, unavailable });
  await save(page, "api-stopped");
});
