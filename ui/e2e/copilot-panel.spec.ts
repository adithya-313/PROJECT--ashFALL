// File: ui/e2e/copilot-panel.spec.ts
// Purpose: What a reviewer sees of the copilot, with a forced API: every stored value carries the result of its check,
// a case with little evidence says so, newer scores stand apart, and the case works when the copilot does not.

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

const WHEN = "2026-12-02T16:50:00+05:30";
/** An account name a fraudster could choose. */
const HOSTILE = "<img src=x onerror=alert(1)>";
const PAYERS = "the number of different payers in the last 24 hours was 18";

const CASE = {
  case_id: 1, bank_id: "bank_0", run_id: "run", account_id: "acc_0", account_type: "person", status: "open",
  opened_at: WHEN, closed_at: null, verdict: null, reason: null, reviewer: null,
  decision: {
    case_id: "acct:acc_0", case_kind: "account", mule_probability: 0.923, balance_paise: 10_000, complaint_ids: ["c_0"],
    chosen_action: "lien_on_disputed_amount", needs_approval: false, expected_harm_paise: 200, reasons: [],
    formula_note: null, candidates: [],
  },
  actions: [], approval_tasks: [], labels: [], verdict_choices: ["fraud", "not_fraud"], can_decide: true,
};

const words = (text: string) => ({ text, fact: null });
const value = (fact: string, text: string) => ({ text, fact });
const claim = (fact: string, shown: string, table: string, verified = true) => ({ fact, shown, verified, table, column: fact });

const EXPLANATION = {
  case_id: 1, state: "checked",
  sentences: [
    [words("The account was scored "), value("score", "92.3%"), words(", from "), value("score_origin", "a live score made during the day"), words(".")],
    [words("The strongest reason is that "), value("reason_a", PAYERS), words(".")],
  ],
  cautions: [] as unknown[],
  claims: [
    claim("score", "92.3%", "decisions"), claim("score_origin", "a live score made during the day", "decisions"),
    claim("reason_a", PAYERS, "case_reasons"),
  ],
  reasons: "verified", score: { probability: 0.923, source: "live", scored_at: WHEN, raw_score: 0.81 },
  since_then: { state: "none", points: [] as unknown[] }, written_at: WHEN, model: "m", prompt: "analyst_copilot v1",
};

/** Opens the case with this answer for the explanation, or with an error of this status. */
async function open(page: Page, explanation: unknown, status = 200): Promise<void> {
  const answers: Record<string, unknown> = {
    "/v1/console/banks": { banks: ["bank_0"] },
    "/cases/1": CASE,
    "/accounts/acc_0": { sent: [], received: [], labels: [], recent_payments: [], sent_truncated: false, received_truncated: false },
    "/traces": { bank_id: "bank_0", total: 0, truncated: false, items: [] },
  };
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/explanation")) {
      await route.fulfill({ status, json: explanation });
      return;
    }
    const key = Object.keys(answers).find((ending) => path.endsWith(ending));
    if (key === undefined) {
      throw new Error(`the test has no answer for ${path}`);
    }
    await route.fulfill({ json: answers[key] });
  });
  await page.goto("/engine/cases/1?bank=bank_0");
}

test("every stored value carries its check, and the record behind it can be opened", async ({ page }) => {
  await open(page, EXPLANATION);
  const panel = page.getByTestId("copilot");
  await expect(panel.getByTestId("copilot-text")).toContainText("The account was scored 92.3%");
  await expect(panel.getByTestId("copilot-value")).toHaveCount(3);
  await expect(panel.locator("[data-verified=false]")).toHaveCount(0);
  await expect(panel.getByTestId("copilot-score")).toContainText("Live score, made during the day");
  await expect(panel.getByTestId("copilot-cautions")).toHaveCount(0);
  await expect(panel.getByTestId("copilot-since-then")).toHaveCount(0);

  await expect(panel.getByText("The account's facts at the time, verified")).toBeHidden();
  await panel.getByTestId("copilot-summary").click();
  await expect(panel.getByTestId("copilot-summary")).toHaveText("All 3 values match the stored records");
  await expect(panel.getByText("The account's facts at the time, verified")).toBeVisible();
});

test("a value that was not verified is marked and counted", async ({ page }) => {
  const claims = [{ ...EXPLANATION.claims[0], verified: false }, ...EXPLANATION.claims.slice(1)];
  await open(page, { ...EXPLANATION, claims });
  await expect(page.locator("[data-verified=false]")).toHaveText(/92\.3%.*not verified/);
  await expect(page.getByTestId("copilot-summary")).toHaveText("2 of 3 values match the stored records");
});

test("little evidence is said in its own part, and stored text is never markup", async ({ page }) => {
  await open(page, {
    ...EXPLANATION,
    sentences: [[words("The account "), value("account", HOSTILE), words(" was scored.")]],
    cautions: [
      [words("The reasons for the score could not be verified, so none are given.")],
      [words("Another bank was asked to hold "), value("unanswered", "₹15,000.00"), words(" and has not answered yet.")],
    ],
    claims: [claim("account", HOSTILE, "decisions"), claim("unanswered", "₹15,000.00", "trace_holds")],
    reasons: "not_verified",
  });
  const cautions = page.getByTestId("copilot-cautions");
  await expect(cautions).toContainText("could not be verified");
  await expect(cautions).toContainText("₹15,000.00");
  await expect(page.getByTestId("copilot-text")).toContainText(HOSTILE);
  await expect(page.locator("img[src=x]")).toHaveCount(0);
});

test("newer scores stand apart from the explanation", async ({ page }) => {
  await open(page, {
    ...EXPLANATION,
    since_then: { state: "scored", points: [{ moment: "2026-12-03T09:00:00+05:30", source: "live", raw_score: 0.1234, rules_fired: 0 }] },
  });
  const later = page.getByTestId("copilot-since-then");
  await expect(later).toContainText("They had no part in this decision");
  await expect(later).toContainText("0.123");
  await expect(page.getByTestId("copilot-text")).not.toContainText("0.123");
});

for (const [name, answer, status, text] of [
  ["waiting", { ...EXPLANATION, state: "waiting", sentences: [], claims: [], written_at: null }, 200, "No explanation has been written"],
  ["refused", { ...EXPLANATION, state: "refused", sentences: [], claims: [] }, 200, "did not pass the check"],
  ["unavailable", { error: { code: "x", message: "y" } }, 503, "The rest of the case is not affected"],
] as const) {
  test(`the case can still be decided when the copilot is ${name}`, async ({ page }) => {
    await open(page, answer, status);
    await expect(page.getByTestId("copilot")).toContainText(text);
    await expect(page.getByTestId("copilot-text")).toHaveCount(0);
    const decide = page.getByTestId("decide-panel");
    await decide.getByRole("radio").nth(1).check();
    await decide.getByRole("textbox").fill("salary account");
    await expect(decide.getByRole("button")).toBeEnabled();
  });
}

for (const [width, height] of [[1440, 900], [768, 1024], [390, 844]] as const) {
  test(`nothing is cut off or too small to touch at ${width} pixels`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await open(page, {
      ...EXPLANATION,
      cautions: [[words("Another bank was asked to hold "), value("unanswered", "₹15,000.00"), words(" and has not answered yet.")]],
      claims: [...EXPLANATION.claims, claim("unanswered", "₹15,000.00", "trace_holds")],
      since_then: { state: "scored", points: [{ moment: WHEN, source: "day_close", raw_score: 0.5, rules_fired: 0 }] },
    });
    const summary = page.getByTestId("copilot-summary");
    await summary.click();
    const box = await summary.boundingBox();
    expect(box!.height).toBeGreaterThanOrEqual(44);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBe(0);
    const outside = await page.getByTestId("copilot").evaluate((panel) => {
      const edge = panel.getBoundingClientRect().right;
      return [...panel.querySelectorAll("*")].filter((part) => !part.classList.contains("sr-only") && part.getBoundingClientRect().right > edge + 1).length;
    });
    expect(outside).toBe(0);
    if (process.env.COPILOT_SHOTS) {
      await page.getByTestId("copilot").screenshot({ path: `${process.env.COPILOT_SHOTS}/copilot-${width}.png` });
    }
  });
}
