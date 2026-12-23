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
    empty: { items: [] },
    ready: {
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
  decision: {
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
  },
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
 * Builds the URL for a route, using a concrete account id where the route has a parameter.
 *
 * @param path The route path from routes.ts.
 * @returns An absolute path with a bank selected.
 */
function concretePath(path: string): string {
  return `${path.replace(":accountId", "acc_demo_01")}?bank=bank_0`;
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
