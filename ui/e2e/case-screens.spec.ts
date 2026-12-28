// File: ui/e2e/case-screens.spec.ts
// Purpose: What a reader can do on the Investigate, case and approvals screens, with a forced API: the fact board
// answers clicks, a verdict needs a choice and a reason and is sent once, a refusal keeps what was typed, nothing can
// be sent while the API says writes are off, and text from a complaint is shown as text, never as markup.

import { expect, test } from "@playwright/test";
import type { Page, Request } from "@playwright/test";

const WHEN = "2026-12-02T16:50:00+05:30";
/** Text a fraudster could write into a report. */
const HOSTILE = "<img src=x onerror=alert(1)>";

const DECISION = {
  case_id: "acct:acc_0",
  case_kind: "account",
  mule_probability: 0.9,
  balance_paise: 10_000,
  complaint_ids: ["c_0"],
  chosen_action: "lien_on_disputed_amount",
  needs_approval: false,
  expected_harm_paise: 200,
  reasons: [],
  formula_note: null,
  candidates: [],
};

const OPEN_CASE = {
  case_id: 1,
  bank_id: "bank_0",
  run_id: "run",
  account_id: "acc_0",
  account_type: "person",
  status: "open",
  opened_at: WHEN,
  closed_at: null as string | null,
  verdict: null as string | null,
  reason: null as string | null,
  reviewer: null as string | null,
  decision: DECISION,
  actions: [],
  approval_tasks: [],
  labels: [{ source: "complaint", label_id: "run-1", verdict: "fraud", claimed_type: HOSTILE, payment_ids: [], arrival_time: WHEN }],
  verdict_choices: ["fraud", "not_fraud"],
  can_decide: true,
};

const ACCOUNT = { sent: [], received: [], labels: [], recent_payments: [], sent_truncated: false, received_truncated: false };

/** The copilot has not written about these cases; ui/e2e/copilot-panel.spec.ts tests its panel. */
const NO_EXPLANATION = {
  case_id: 1, state: "waiting", sentences: [], cautions: [], claims: [], reasons: null, written_at: null, model: null, prompt: null,
  score: { probability: 0.9, source: null, scored_at: null, raw_score: null }, since_then: { state: "none", points: [] },
};

/** No money trace reached the account of these cases. */
const NO_TRACES = { bank_id: "bank_0", total: 0, truncated: false, items: [] };

type Answer = { readonly status?: number; readonly body: unknown };

/** Answers every API request from the first matching path ending; an unlisted path fails the test loudly. */
async function mock(page: Page, answers: Record<string, (request: Request) => Answer>): Promise<void> {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/v1/console/banks")) {
      await route.fulfill({ json: { banks: ["bank_0", "bank_1"] } });
      return;
    }
    const key = Object.keys(answers).find((ending) => path.endsWith(ending));
    if (key === undefined) {
      throw new Error(`the test has no answer for ${path}`);
    }
    const { status = 200, body } = answers[key]!(route.request());
    await route.fulfill({ status, json: body });
  });
}

test("a verdict needs a choice and a reason, is sent once, and shows what the API stored", async ({ page }) => {
  const sent: unknown[] = [];
  await mock(page, {
    "/cases/1": () => ({ body: OPEN_CASE }),
    "/cases/1/explanation": () => ({ body: NO_EXPLANATION }),
    "/accounts/acc_0": () => ({ body: ACCOUNT }),
    "/traces": () => ({ body: NO_TRACES }),
    "/cases/1/decision": (request) => {
      sent.push(request.postDataJSON());
      return {
        body: { ...OPEN_CASE, status: "closed", can_decide: false, verdict: "not_fraud", reason: HOSTILE, reviewer: "console_reviewer", closed_at: WHEN },
      };
    },
  });
  await page.goto("/engine/cases/1?bank=bank_0");
  await expect(page.getByText(HOSTILE)).toBeVisible();
  await expect(page.locator("img[src=x]")).toHaveCount(0);

  const panel = page.getByTestId("decide-panel");
  await expect(panel.getByRole("button")).toBeDisabled();
  await panel.getByRole("radio").nth(1).check();
  await expect(panel.getByRole("button")).toBeDisabled();
  await panel.getByRole("textbox").fill("   ");
  await expect(panel.getByRole("button")).toBeDisabled();
  await panel.getByRole("textbox").fill("  salary account ");
  await panel.getByRole("button", { name: "Close as Genuine" }).click();

  await expect(page.getByTestId("recorded-verdict")).toContainText(HOSTILE);
  await expect(page.locator("img[src=x]")).toHaveCount(0);
  await expect(page.getByTestId("decide-panel")).toHaveCount(0);
  expect(sent).toEqual([{ verdict: "not_fraud", reason: "salary account" }]);
});

test("a refused verdict shows the API's words and keeps the typed reason", async ({ page }) => {
  await mock(page, {
    "/cases/1": () => ({ body: OPEN_CASE }),
    "/cases/1/explanation": () => ({ body: NO_EXPLANATION }),
    "/accounts/acc_0": () => ({ status: 404, body: { error: { code: "account_not_found", message: "no account" } } }),
    "/traces": () => ({ body: NO_TRACES }),
    "/cases/1/decision": () => ({ status: 409, body: { error: { code: "case_already_decided", message: "case 1 is already closed" } } }),
  });
  await page.goto("/engine/cases/1?bank=bank_0");
  await expect(page.getByText("This bank holds no payments for the account.")).toBeVisible();
  const panel = page.getByTestId("decide-panel");
  await panel.getByRole("radio").first().check();
  await panel.getByRole("textbox").fill("seen before");
  await panel.getByRole("button").click();
  await expect(panel.getByRole("alert")).toContainText("case 1 is already closed");
  await expect(panel.getByRole("textbox")).toHaveValue("seen before");
});

test("nothing can be sent while the API says console writes are off", async ({ page }) => {
  await mock(page, {
    "/cases/1": () => ({ body: { ...OPEN_CASE, can_decide: false } }),
    "/cases/1/explanation": () => ({ body: NO_EXPLANATION }),
    "/accounts/acc_0": () => ({ body: ACCOUNT }),
    "/traces": () => ({ body: NO_TRACES }),
  });
  await page.goto("/engine/cases/1?bank=bank_0");
  const panel = page.getByTestId("decide-panel");
  await expect(panel).toContainText("switched off");
  await expect(panel.getByRole("radio").first()).toBeDisabled();
  await expect(panel.getByRole("textbox")).toBeDisabled();
});

test("an approval is answered with its reason, then the list is read again", async ({ page }) => {
  const sent: unknown[] = [];
  const action = {
    action_id: 5, decision_id: 1, run_id: "run", account_id: "acc_0", account_type: "person", action: "full_account_freeze",
    complaint_id: "c_0", amount_paise: 100, expected_harm_paise: 200, status: "pending_approval", decided_at: WHEN,
    expires_at: WHEN, released_at: null, has_open_appeal: false,
  };
  const task = {
    task_id: 9, created_at: WHEN, action, mule_probability: 0.9, complaint_count: 1,
    next_best_action: "suspend_digital_services", next_best_expected_harm_paise: 300,
  };
  const totals = { active: 0, pending_approval: 1, released: 0, rejected: 0, expired: 0, open_appeals: 0, expiring_24h: 0 };
  await mock(page, {
    "/approvals": () => ({ body: { can_decide: true, items: sent.length === 0 ? [task] : [] } }),
    "/actions": () => ({ body: { items: [], truncated: false, totals } }),
    "/approvals/9/decision": (request) => {
      sent.push(request.postDataJSON());
      return { body: { task_id: 9, status: "rejected", action_id: 5, action_status: "rejected", resolved_at: WHEN } };
    },
  });
  await page.goto("/engine/approvals?bank=bank_0");
  await expect(page.getByRole("button", { name: "Approve" })).toBeDisabled();
  await page.getByRole("textbox").fill("complaint withdrawn");
  await page.getByRole("button", { name: "Reject" }).click();
  await expect(page.getByTestId("answer-notice")).toContainText("Rejected");
  await expect(page.getByRole("button", { name: "Approve" })).toHaveCount(0);
  expect(sent).toEqual([{ decision: "reject", reason: "complaint withdrawn" }]);
});

test("the fact board ranks by push and explains the fact that is picked", async ({ page }) => {
  const fact = (feature: string, contribution: number, group: string | null) => ({
    feature, value: 3, contribution, group, definition: group === null ? null : `definition of ${feature}`,
  });
  await mock(page, {
    "/decisions/pmt_0": () => ({
      body: {
        payment_id: "pmt_0", sender_account_id: "acc_0", receiver_vpa: "shop@bank1", amount_paise: 100, event_time: WHEN,
        decision: "hold", decision_path: "model", fallback_reason: null, score_raw: 0.9, score_calibrated: 0.9,
        reason_codes: [], stage_times_ms: null,
      },
    }),
    "/accounts/acc_0": () => ({ body: ACCOUNT }),
    "/traces": () => ({ body: NO_TRACES }),
    "/decisions": () => ({
      body: {
        decisions: [
          { payment_id: "other", event_time: WHEN, amount_paise: 200, sender_account_id: "x", receiver_vpa: "shop@bank1", decision: "warn" },
          { payment_id: "elsewhere", event_time: WHEN, amount_paise: 300, sender_account_id: "x", receiver_vpa: "b@bank1", decision: "warn" },
        ],
      },
    }),
    "/model": () => ({ status: 503, body: {} }),
    "/explain": () => ({
      body: {
        payment_id: "pmt_0", available: true, base_value: 0, raw_sum: 1,
        contributions: [fact("small_push", 0.1, "inflow"), fact("big_push", -0.8, "outflow"), fact("payee_risk_score", 0.4, null)],
      },
    }),
  });
  await page.goto("/engine/payments/pmt_0?bank=bank_0");
  await expect(page.getByTestId("flow-payment")).toHaveCount(1);
  const detail = page.getByTestId("fact-detail");
  await expect(detail).toContainText("definition of big_push");
  await expect(detail).toContainText("−0.800 towards Allow, number 1 of 3");
  await detail.getByRole("button", { name: "Weaker" }).click();
  await expect(detail).toContainText("payee_risk_score");
  await page.getByRole("button", { name: /^Small push/ }).click();
  await expect(detail).toContainText("number 3 of 3");
  await expect(detail.getByRole("button", { name: "Weaker" })).toBeDisabled();
});
