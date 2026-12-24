// File: ui/e2e/showcase-u23.spec.ts
// Purpose: The Level 23u browser checks, run by showcase/level_23_u.py against the real console API and its stored,
// SIMULATED traces. What the screens showed is written to a file, and the showcase compares it with the API; this file
// never decides by itself that a number is right.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

/** Set by the showcase: the folders for screenshots and observed values, and the trace ids. */
const SCREENSHOT_DIR = process.env.SHOWCASE_U23_SCREENSHOT_DIR ?? "";
const OBSERVED_DIR = process.env.SHOWCASE_U23_OBSERVED_DIR;
const IDS = JSON.parse(process.env.SHOWCASE_U23_TRACES ?? "{}") as Record<string, number>;

const HEADLINES = ["disputed", "present", "held-here", "held-elsewhere", "cash-out"] as const;

test.beforeEach(() => {
  test.skip(OBSERVED_DIR === undefined, "the Level 23u showcase provides the API and the traces these tests read");
});

/** Saves the whole page. */
async function save(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: join(SCREENSHOT_DIR, `${name}.png`), fullPage: true });
}

/** Hands what a screen showed to the showcase. */
function observed(name: string, values: unknown): void {
  writeFileSync(join(OBSERVED_DIR ?? "", `${name}.json`), JSON.stringify(values));
}

/** The text of every element with a test id, in page order. */
async function texts(page: Page, testId: string): Promise<string[]> {
  return (await page.getByTestId(testId).allTextContents()).map((text) => text.trim());
}

/** Opens one trace and waits for its picture. */
async function openTrace(page: Page, bank: string, id: number): Promise<void> {
  await page.goto(`/engine/traces/${id}?bank=${bank}`);
  await expect(page.getByTestId("trace-graph")).toBeVisible();
  await expect(page.getByTestId("trace-box").first()).toBeVisible();
}

/** The headline amounts, and the amount on every arrow by payment, as the screen shows them now. */
async function shown(page: Page) {
  const headlines: Record<string, string> = {};
  for (const name of HEADLINES) {
    headlines[name] = ((await page.getByTestId(name).textContent()) ?? "").trim();
  }
  const arrows = await page
    .getByTestId("trace-arrow")
    .evaluateAll((items) => items.map((item) => [item.getAttribute("data-ref") ?? "", (item.textContent ?? "").trim()]));
  return { headlines, arrows: Object.fromEntries(arrows) as Record<string, string>, ranked: await texts(page, "ranked-account") };
}

/** The words and kind of every box. */
async function boxes(page: Page): Promise<string[][]> {
  return page
    .getByTestId("trace-box")
    .evaluateAll((items) =>
      items.map((item) => [item.getAttribute("data-kind") ?? "", ...[...item.children].map((child) => (child.textContent ?? "").trim())]),
    );
}

test("23u-1 the money is followed from the victim's bank to the next two", async ({ page }) => {
  await openTrace(page, "bank_0", IDS.victim_bank);
  await save(page, "trace-victims-bank");
  await page.getByTestId("next-bank").click();
  await expect(page).toHaveURL(/\/engine\/traces\?bank=bank_1&complaint=/);
  await expect(page.getByTestId("trace-row")).toHaveCount(1);
  await page.getByTestId("trace-row").getByRole("button").click();
  await expect(page.getByTestId("trace-graph")).toBeVisible();
  const second = await boxes(page);
  const options = await texts(page, "trace-options");
  await save(page, "trace-second-bank");
  await page.locator('[data-testid="trace-box"][data-kind="other_bank"]').first().click();
  await expect(page.getByTestId("trace-hold")).toBeVisible();
  const hold = await texts(page, "trace-hold");
  await page.getByTestId("next-bank").click();
  await expect(page).toHaveURL(/bank=bank_2/);
  await expect(page.getByTestId("trace-row")).toHaveCount(2);
  const third = await texts(page, "trace-row");
  await page.goto("/engine/traces?bank=bank_1");
  await expect(page.getByTestId("recovery-chart")).toBeVisible();
  const chart = await page.getByTestId("recovery-chart").locator("title").allTextContents();
  await save(page, "traces-and-recovery");
  observed("23u-1", { second, options, hold, third, chart });
});

test("23u-2 both rules show the stored amounts", async ({ page }) => {
  await openTrace(page, "bank_1", IDS.story);
  const fifo = await shown(page);
  await page.getByRole("button", { name: "In proportion" }).click();
  await expect(page.getByRole("button", { name: "In proportion" })).toHaveAttribute("aria-pressed", "true");
  const proportional = await shown(page);
  await save(page, "trace-in-proportion");
  await page.getByTestId("ranked-account").first().click();
  await page.getByTestId("trace-panel").getByRole("link", { name: "Open the case" }).click();
  await expect(page.getByTestId("case-trace")).toBeVisible();
  const inCase = await shown(page);
  await save(page, "case-with-trace");
  observed("23u-2", { fifo, proportional, inCase });
});

test("23u-3 a cycle, cash and a large trace stay readable", async ({ page }) => {
  await openTrace(page, "bank_1", IDS.puzzle);
  const puzzle = { boxes: await boxes(page), arrows: (await shown(page)).arrows };
  await page.locator('[data-testid="trace-box"][data-kind="cash_out"]').click();
  await expect(page.getByTestId("trace-panel")).toContainText("Not recoverable");
  await save(page, "trace-cycle");
  await openTrace(page, "bank_1", IDS.large);
  const graph = page.getByTestId("trace-graph");
  const large = { boxes: Number(await graph.getAttribute("data-boxes")), arrows: Number(await graph.getAttribute("data-arrows")) };
  // The account ranked first is outside the first view; picking it in the list must bring it in.
  const first = page.getByTestId("ranked-account").nth(3);
  const name = ((await first.getByRole("button").textContent()) ?? "").trim();
  await first.click();
  await expect(page.getByTestId("trace-box").filter({ hasText: name })).toBeInViewport();
  await save(page, "trace-large");
  observed("23u-3", { puzzle, large, picked: name });
});

test("23u-4 an unfinished trace shows its state and no amount", async ({ page }) => {
  const states: Record<string, { status: string; amounts: number; text: string }> = {};
  for (const name of ["waiting", "cut", "broken"]) {
    await page.goto(`/engine/traces/${IDS[name]}?bank=bank_1`);
    const box = page.getByTestId("trace-unfinished");
    await expect(box).toBeVisible();
    states[name] = {
      status: (await texts(page, "trace-status")).join(),
      amounts: await page.getByText("₹").count(),
      text: ((await box.textContent()) ?? "").trim(),
    };
    await save(page, `trace-${name}`);
  }
  observed("23u-4", states);
});

test("23u-5 the trace screens say unavailable while the API is stopped", async ({ page }) => {
  const paths = ["/engine/traces", `/engine/traces/${IDS.story}`];
  for (const path of paths) {
    await page.goto(`${path}?bank=bank_1`);
    await expect(page.getByText("Data unavailable")).toBeVisible();
    await expect(page.getByText("₹")).toHaveCount(0);
  }
  await save(page, "api-stopped");
  observed("23u-5", { screens: paths.length });
});
