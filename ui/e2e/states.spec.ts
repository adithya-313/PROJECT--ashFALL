// File: ui/e2e/states.spec.ts
// Purpose: Walks every route in routes.ts that has an endpoint and forces each shared state through page.route():
// an empty answer shows Empty, a delayed answer shows Loading first, a 503 and an aborted request show Unavailable
// and clear the previous numbers. The one route with no endpoint shows its designed empty state. One screenshot per
// route and state is saved under ui/test-results/ (gitignored).
//
// The test runs against the production build served by `vite preview` (see playwright.config.ts).

import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { join } from "node:path";

import { ROUTES } from "../src/routes";

/** The banks the mocked API offers, so the shell can build its selector. */
const BANKS = ["bank_0", "bank_1"];

/** The states forced on one route, in the order the tests declare them. */
type ForcedState = "empty" | "loading" | "error" | "abort";

/** The bodies one route answers with when the state is empty or ready. */
interface PageFixture {
  readonly empty: unknown;
  /** Ready bodies carry seven items, so the ready marker shows the number 7 on every route. */
  readonly ready: unknown;
}

/** The action totals a list answer carries. */
const ACTION_TOTALS = {
  active: 7,
  pending_approval: 0,
  released: 0,
  rejected: 0,
  expired: 0,
  open_appeals: 0,
  expiring_24h: 0,
};

/** Seven placeholder items for a ready answer. */
function sevenItems(): Array<{ payment_id: string }> {
  return Array.from({ length: 7 }, (_unused, index) => ({ payment_id: `pmt_${index}` }));
}

/** One way the plant was run, as the Ops page gets it. */
const LOAD_ANSWERS = { requests: 240, by_model: 240, by_rules: 0, lost: 0 };
const LOAD_CONFIGURATION = {
  name: "run_0",
  with_pipeline: true,
  with_live_facts: true,
  peak_per_second: 4,
  steps: [
    { per_second: 4, answers: LOAD_ANSWERS, not_sent_in_time: 0, p50_ms: 31.2, p99_ms: 64.8, not_reached_because: [] },
    { per_second: 8, answers: { ...LOAD_ANSWERS, by_model: 200, by_rules: 40 }, not_sent_in_time: 0, p50_ms: 70.1, p99_ms: 164.8, not_reached_because: ["p99 is 164.8 ms, the budget is 100.0 ms"] },
  ],
  overload: { per_second: 240, during: { requests: 1000, by_model: 200, by_rules: 780, lost: 20 }, afterwards: LOAD_ANSWERS },
  lag: [{ title: "Age of the facts a decision may use", unit: "s", highest: 7.5 }],
};
const LOAD_REPORT = {
  recorded_at: "2026-12-27T04:00:00+00:00",
  recorded_on: "Windows",
  commit: "0123456789abcdef",
  budget_ms: 100,
  model_share_min: 0.99,
  in_process: { payments_per_second: { over_http: 30, in_process: 60, in_process_without_isolation: 62 }, isolation_cost_ms_per_payment: 0.9 },
};

/** The marker for "this API answers 404": a page about one payment or case is empty when the bank has no such row. */
const NOT_FOUND = "answer 404";

/** One stored action decision, shared by the action detail and the case page. */
const DECISION_SAMPLE = {
  case_id: "case_0",
  case_kind: "account",
  mule_probability: 0.9,
  balance_paise: 10000,
  complaint_ids: ["c_0"],
  chosen_action: "lien_on_disputed_amount",
  needs_approval: false,
  expected_harm_paise: 200,
  reasons: ["sample reason"],
  formula_note: "costs changed since this decision",
  candidates: [
    {
      action: "lien_on_disputed_amount",
      precondition_met: true,
      unmet_reason: null,
      protected_paise: 10000,
      fraud_harm_paise: 5000,
      genuine_harm_paise: 200,
      review_cost_paise: 0,
      expected_harm_paise: 200,
      needs_approval: false,
    },
    {
      action: "no_action",
      precondition_met: true,
      unmet_reason: null,
      protected_paise: 0,
      fraud_harm_paise: 9000,
      genuine_harm_paise: 0,
      review_cost_paise: 0,
      expected_harm_paise: 9000,
      needs_approval: false,
    },
  ],
};

const NO_MONEY = { fifo_paise: 0, proportional_paise: 0 };
const SOME_MONEY = { fifo_paise: 100, proportional_paise: 90 };

/** One finished trace as the list shows it. */
const TRACE_SUMMARY = {
  trace_id: 1,
  run_id: "run",
  complaint_id: "run-L0",
  origin: "complaint",
  from_bank_id: null,
  status: "complete",
  as_of: "2026-12-02T16:50:00+05:30",
  disputed: SOME_MONEY,
  present: SOME_MONEY,
  account_count: 7,
  hold_count: 0,
};

/** What each endpoint route answers with. A route without a fixture fails at collection, never silently. */
const FIXTURES: Record<string, PageFixture> = {
  "engine-live": {
    empty: { decisions: [] },
    ready: { decisions: sevenItems() },
  },
  "engine-account": {
    empty: { sent: [], received: [], labels: [], recent_payments: [] },
    ready: {
      sent: Array.from({ length: 7 }, (_unused, index) => ({
        payment_id: `pmt_${index}`,
        event_time: "2026-10-28T11:59:00+05:30",
        decision: "allow",
        decision_path: "model",
        score_calibrated: 0.1,
        reason_codes: [],
      })),
      received: [],
      labels: [],
      account_risk: {
        state: "scored",
        points: [
          { moment: "2026-10-28T00:00:00+05:30", source: "day_close", raw_score: 0.12, rules_fired: 0 },
          { moment: "2026-10-28T11:59:00+05:30", source: "live", raw_score: 0.81, rules_fired: 2 },
        ],
      },
      recent_payments: [],
      sent_truncated: false,
      received_truncated: false,
    },
  },
  "engine-model": {
    empty: {},
    ready: {
      comparison: {},
      calibration: {},
      hidden_depth: {},
      reason_codes: {},
      model_cards: { payment: {}, account: {} },
      scoring_modes: {},
      generated_at: "2026-12-02T16:50:00+00:00",
    },
  },
  "engine-actions": {
    empty: { items: [], truncated: false, totals: { ...ACTION_TOTALS, active: 0 } },
    ready: {
      totals: ACTION_TOTALS,
      items: Array.from({ length: 7 }, (_unused, index) => ({
        action_id: index + 1,
        decision_id: 1,
        run_id: "run",
        account_id: `acc_${index}`,
        account_type: "person",
        action: "lien_on_disputed_amount",
        complaint_id: `c_${index}`,
        amount_paise: 100,
        expected_harm_paise: 200,
        status: "active",
        decided_at: "2026-12-02T16:50:00+05:30",
        expires_at: "2026-12-03T16:50:00+05:30",
        released_at: null,
        has_open_appeal: false,
      })),
      truncated: false,
    },
  },
  "engine-approvals": {
    empty: { items: [], can_decide: false },
    ready: {
      can_decide: true,
      items: Array.from({ length: 7 }, (_unused, index) => ({
        task_id: index + 1,
        created_at: "2026-12-02T16:50:00+05:30",
        action: {
          action_id: index + 1,
          decision_id: 1,
          run_id: "run",
          account_id: `acc_${index}`,
          account_type: "person",
          action: "full_account_freeze",
          complaint_id: `c_${index}`,
          amount_paise: 100,
          expected_harm_paise: 200,
          status: "pending_approval",
          decided_at: "2026-12-02T16:50:00+05:30",
          expires_at: "2026-12-03T16:50:00+05:30",
          released_at: null,
          has_open_appeal: false,
        },
        mule_probability: 0.9,
        complaint_count: 1,
        next_best_action: "suspend_digital_services",
        next_best_expected_harm_paise: 100,
      })),
    },
  },
  "engine-payment": {
    empty: NOT_FOUND,
    // The same body also answers the account request, whose seven sent payments give the ready number.
    ready: {
      payment_id: "pmt_0",
      sender_account_id: "acc_0",
      receiver_vpa: "shop@bank1",
      amount_paise: 100,
      event_time: "2026-10-28T11:59:00+05:30",
      decision: "allow",
      decision_path: "rules",
      fallback_reason: null,
      score_raw: null,
      score_calibrated: null,
      reason_codes: ["R1"],
      stage_times_ms: null,
      sent: sevenItems(),
      received: [],
      labels: [],
      recent_payments: [],
      decisions: [],
    },
  },
  "engine-cases": {
    empty: { bank_id: "bank_0", run_id: null, capacity: 5, total_open: 0, overflow_count: 0, overflow_harm_paise: 0, items: [] },
    ready: {
      bank_id: "bank_0",
      run_id: "run",
      capacity: 5,
      total_open: 7,
      overflow_count: 2,
      overflow_harm_paise: 300,
      items: Array.from({ length: 7 }, (_unused, index) => ({
        case_id: index + 1,
        rank: index + 1,
        over_capacity: index >= 5,
        account_id: `acc_${index}`,
        account_type: "person",
        chosen_action: "lien_on_disputed_amount",
        mule_probability: 0.9,
        complaint_count: 1,
        waiting_harm_paise: (7 - index) * 100,
        opened_at: "2026-12-02T16:50:00+05:30",
      })),
    },
  },
  "engine-case": {
    empty: NOT_FOUND,
    ready: {
      case_id: 1,
      bank_id: "bank_0",
      run_id: "run",
      account_id: "acc_0",
      account_type: "person",
      status: "open",
      opened_at: "2026-12-02T16:50:00+05:30",
      closed_at: null,
      verdict: null,
      reason: null,
      reviewer: null,
      decision: DECISION_SAMPLE,
      actions: [],
      approval_tasks: [],
      labels: Array.from({ length: 7 }, (_unused, index) => ({
        source: "complaint",
        label_id: `run-${index}`,
        verdict: "fraud",
        claimed_type: null,
        payment_ids: [],
        arrival_time: "2026-12-02T16:50:00+05:30",
      })),
      verdict_choices: ["fraud", "not_fraud"],
      can_decide: true,
      sent: [],
      received: [],
      recent_payments: [],
    },
  },
  "engine-inside-model": {
    empty: { available: false, reason: "model file not available" },
    ready: {
      available: true,
      tree_count: 7,
      fact_count: 2,
      start: -2,
      stored_score: 0.31,
      changed: null,
      logged: {
        margin: -0.8,
        score: 0.31,
        trees: Array.from({ length: 7 }, (_unused, index) => ({
          tree: index + 1,
          vote: index % 2 === 0 ? 0.4 : -0.1,
          questions: [{ fact: "payee_risk", value: 0.9, limit: 0.31, answer: "no" }],
        })),
      },
      facts: [
        { name: "payee_risk", value: 0.9, group: null, definition: null, words: null },
        { name: "channel", value: "upi_app", group: "Channel", definition: "How it was paid.", words: ["atm", "upi_app"] },
      ],
    },
  },
  "engine-ops": {
    empty: { report: null },
    ready: { report: { ...LOAD_REPORT, configurations: Array.from({ length: 7 }, (_unused, index) => ({ ...LOAD_CONFIGURATION, name: `run_${index}` })) } },
  },
  "engine-traces": {
    empty: { bank_id: "bank_0", total: 0, truncated: false, items: [] },
    ready: {
      bank_id: "bank_0",
      total: 7,
      truncated: false,
      items: Array.from({ length: 7 }, (_unused, index) => ({
        ...TRACE_SUMMARY,
        trace_id: index + 1,
        complaint_id: `run-L${index}`,
      })),
    },
  },
  "engine-trace": {
    empty: NOT_FOUND,
    ready: {
      ...TRACE_SUMMARY,
      attempts: 1,
      failure_reason: null,
      hold_rule: "fifo",
      stopped: { shop: NO_MONEY, cash_out: NO_MONEY, other_bank: NO_MONEY, refunded: NO_MONEY, not_followed: NO_MONEY },
      accounts: Array.from({ length: 7 }, (_unused, index) => ({
        rank: index + 1,
        account_id: `acc_${index}`,
        account_type: "person",
        depth: index + 1,
        received: SOME_MONEY,
        present: SOME_MONEY,
        balance_paise: 100,
        first_traced_at: "2026-12-02T16:50:00+05:30",
        last_traced_at: "2026-12-02T16:50:00+05:30",
      })),
      hops: Array.from({ length: 7 }, (_unused, index) => ({
        ref: `run-${index}`,
        at: "2026-12-02T16:50:00+05:30",
        depth: index + 1,
        kind: "account",
        from_account: index === 0 ? null : `acc_${index - 1}`,
        to_account: `acc_${index}`,
        to_bank_id: "bank_0",
        amount_paise: 100,
        traced: SOME_MONEY,
        note: "",
      })),
      proposals: [],
      holds: [],
      answer: null,
      held_here_paise: 0,
      held_elsewhere_paise: 0,
    },
  },
  "engine-shadow-log": {
    empty: { bank_id: "bank_0", total: 0, with_outcome: 0, truncated: false, items: [] },
    ready: {
      bank_id: "bank_0",
      total: 7,
      with_outcome: 0,
      truncated: false,
      items: Array.from({ length: 7 }, (_unused, index) => ({
        decision_kind: "payment",
        run_id: "run",
        reference: `pmt_${index}`,
        account_id: "acc_0",
        decided_at: "2026-12-02T16:50:00+05:30",
        answer: "allow",
        decision_path: "model",
        probability: 0.1,
        feature_status: "ok",
        outcome: null,
        outcome_source: null,
        outcome_arrived_at: null,
      })),
    },
  },
  "testbed-proof": {
    empty: { levels: [] },
    ready: { levels: Array.from({ length: 7 }, () => ({ level: 7 })) },
  },
};

/** Sample data for the action detail endpoint, so the detail panel renders in the ready state. */
const ACTION_DETAIL_SAMPLE = {
  action_id: 1,
  decision_id: 1,
  run_id: "run",
  account_id: "acc_0",
  account_type: "person",
  action: "lien_on_disputed_amount",
  complaint_id: "c_0",
  amount_paise: 100,
  expected_harm_paise: 200,
  status: "active",
  decided_at: "2026-12-02T16:50:00+05:30",
  expires_at: "2026-12-03T16:50:00+05:30",
  released_at: null,
  has_open_appeal: false,
  decision: DECISION_SAMPLE,
  sibling_actions: [],
  appeals: [],
  approval_task: null,
};

/** Every route that reads an endpoint. */
const ENDPOINT_ROUTES = ROUTES.filter((route) => route.api !== "none");

/** The routes with no endpoint yet. */
const NO_ENDPOINT_ROUTES = ROUTES.filter((route) => route.api === "none");
const EXPERIMENT_ROUTE = NO_ENDPOINT_ROUTES.find((route) => route.id === "testbed-experiment");
const PAST_RUNS_ROUTE = NO_ENDPOINT_ROUTES.find((route) => route.id === "testbed-past-runs");

/**
 * Builds the URL for a route, using a concrete id where the route has a parameter.
 *
 * @param path The route path from routes.ts.
 * @returns An absolute path with a bank selected.
 */
function concretePath(path: string): string {
  const concrete = path.replace(":accountId", "acc_demo_01").replace(":paymentId", "pmt_0").replace(":caseId", "1").replace(":traceId", "1");
  return `${concrete}?bank=bank_0`;
}

/**
 * Installs the mocking route and returns a function that switches the forced state.
 *
 * @param page The Playwright page.
 * @param fixture The bodies this route answers with.
 * @returns The setter the test uses to change the state.
 */
async function mockApi(page: Page, fixture: PageFixture): Promise<(state: ForcedState) => void> {
  let state: ForcedState | "ready" = "ready";

  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ banks: BANKS }),
      });
      return;
    }
    if (state === "loading") {
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
    if (url.includes("/decision-counts") && (state === "ready" || state === "empty" || state === "loading")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ slices: [] }) });
      return;
    }
    if (state === "abort") {
      await route.abort("failed");
      return;
    }
    if (state === "error") {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ error: { code: "console_unavailable", message: "unavailable" } }),
      });
      return;
    }
    if (state === "empty" && fixture.empty === NOT_FOUND) {
      await route.fulfill({
        status: 404,
        contentType: "application/json",
        body: JSON.stringify({ error: { code: "not_found", message: "not found" } }),
      });
      return;
    }
    // Parts of a page with a request of their own: the recovery chart, and the traces and the explanation of a case.
    if (url.includes("/v1/console/recovery")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ points: [] }) });
      return;
    }
    if (url.endsWith("/explanation")) {
      const waiting = {
        case_id: 1, state: "waiting", sentences: [], cautions: [], claims: [], reasons: null, written_at: null, model: null, prompt: null,
        score: { probability: 0.9, source: null, scored_at: null, raw_score: null }, since_then: { state: "none", points: [] },
      };
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(waiting) });
      return;
    }
    if (url.includes("/traces?") && url.includes("account_id=")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ total: 0, items: [] }) });
      return;
    }
    // sample data for the action detail endpoint
    if (/\/v1\/console\/[^/]+\/actions\/\d+(?:\?|$)/.test(url)) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(ACTION_DETAIL_SAMPLE),
      });
      return;
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(state === "empty" ? fixture.empty : fixture.ready),
    });
  });

  return (nextState: ForcedState) => {
    state = nextState;
  };
}

/** Picks a bank from the top bar's dropdown. */
async function chooseBank(page: Page, bank: string): Promise<void> {
  await page.getByRole("button", { name: /^Bank:/ }).click();
  await page.getByRole("option", { name: bank }).click();
}

/** Saves one screenshot for this route and state. */
async function saveScreenshot(page: Page, routeId: string, stateName: string): Promise<void> {
  await page.screenshot({
    path: join("test-results", "states", `${routeId}-${stateName}.png`),
    fullPage: true,
  });
}

for (const route of ENDPOINT_ROUTES) {
  const fixture = FIXTURES[route.id];
  if (fixture === undefined) {
    throw new Error(`No state fixture exists for the endpoint route ${route.id}`);
  }

  test.describe(route.label, () => {
    test("empty answer shows the empty state", async ({ page }) => {
      const setState = await mockApi(page, fixture);
      setState("empty");

      await page.goto(concretePath(route.path));

      await expect(page.getByRole("heading", { level: 2 }).first()).toBeVisible();
      await expect(page.getByTestId("ready-count")).toHaveCount(0);
      await saveScreenshot(page, route.id, "empty");
    });

    test("delayed answer shows loading first, then ready", async ({ page }) => {
      const setState = await mockApi(page, fixture);
      setState("loading");

      await page.goto(concretePath(route.path));

      await expect(page.getByText(/^Loading /)).toBeVisible();
      await saveScreenshot(page, route.id, "loading");
      await expect(page.getByTestId("ready-count")).toHaveText("7");
    });

    test("503 shows unavailable and clears the previous numbers", async ({ page }) => {
      const setState = await mockApi(page, fixture);

      await page.goto(concretePath(route.path));
      await expect(page.getByTestId("ready-count")).toHaveText("7");

      setState("error");
      await chooseBank(page, "bank_1");

      await expect(page.getByText("Data unavailable")).toBeVisible();
      await expect(page.getByTestId("ready-count")).toHaveCount(0);
      await saveScreenshot(page, route.id, "error");
    });

    test("aborted request shows unavailable and clears the previous numbers", async ({ page }) => {
      const setState = await mockApi(page, fixture);

      await page.goto(concretePath(route.path));
      await expect(page.getByTestId("ready-count")).toHaveText("7");

      setState("abort");
      await chooseBank(page, "bank_1");

      await expect(page.getByText("Data unavailable")).toBeVisible();
      await expect(page.getByTestId("ready-count")).toHaveCount(0);
      await saveScreenshot(page, route.id, "abort");
    });
  });
}

test("the experiment page shows its designed empty state", async ({ page }) => {
  if (EXPERIMENT_ROUTE === undefined) {
    throw new Error("routes.ts has no experiment route without an endpoint");
  }

  await page.goto(concretePath(EXPERIMENT_ROUTE.path));

  await expect(page.getByText("The lab arrives in Part 28u")).toBeVisible();
  await saveScreenshot(page, EXPERIMENT_ROUTE.id, "designed-empty");
});

test("the past runs page shows its designed empty state", async ({ page }) => {
  if (PAST_RUNS_ROUTE === undefined) {
    throw new Error("routes.ts has no past runs route without an endpoint");
  }

  await page.goto(concretePath(PAST_RUNS_ROUTE.path));

  await expect(page.getByText("Past runs arrive in Part 28u")).toBeVisible();
  await saveScreenshot(page, PAST_RUNS_ROUTE.id, "designed-empty");
});
