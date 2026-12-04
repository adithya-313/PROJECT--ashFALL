import { expect, test, type Page, type Route } from "@playwright/test";
import { join } from "node:path";

const BANKS = ["bank_0"];

const OVERVIEW = {
  bank_id: "bank_0",
  window_minutes: null,
  window_seconds: 30,
  total: 2,
  allow: 1,
  warn: 0,
  hold: 1,
  unscored: 0,
  recorded: 2,
  not_recorded: 0,
  p50_measured_stage_ms: 40,
  p95_measured_stage_ms: 60,
};

const MODEL = {
  comparison: {},
  calibration: {},
  hidden_depth: {},
  reason_codes: {},
  model_cards: { payment: {}, account: {} },
  scoring_modes: { bank_0: "models_with_fallback" },
  thresholds: { hold: 0.7, warn: 0.4, applies_to: "raw_score", source: "config/decision_thresholds.yaml" },
  explanations: { enabled: true, reason: null, booster_sha256: null, onnx_sha256: null, card_booster_sha256: null, card_onnx_sha256: null },
};

const DECISIONS = [
  {
    payment_id: "pmt_hold_1",
    event_time: "2026-10-28T11:59:00+05:30",
    amount_paise: 4850000,
    sender_account_id: "acc_1",
    receiver_vpa: "shop@bank",
    decision: "hold",
    decision_path: "model",
    score_calibrated: 0.91,
    score_raw: 0.82,
    measured_stage_ms: 60,
  },
  {
    payment_id: "pmt_allow_1",
    event_time: "2026-10-28T11:58:00+05:30",
    amount_paise: 100000,
    sender_account_id: "acc_2",
    receiver_vpa: "shop2@bank",
    decision: "allow",
    decision_path: "model",
    score_calibrated: 0.12,
    score_raw: 0.11,
    measured_stage_ms: 40,
  },
];

const DETAIL_HOLD = {
  payment_id: "pmt_hold_1",
  event_time: "2026-10-28T11:59:00+05:30",
  amount_paise: 4850000,
  sender_account_id: "acc_1",
  receiver_vpa: "shop@bank",
  decision: "hold",
  decision_path: "model",
  score_calibrated: 0.91,
  score_raw: 0.82,
  measured_stage_ms: 60,
  mode: "shadow",
  reason_codes: null,
  fallback_reason: null,
  stage_times: [
    { name: "decision.registry_wait", group: "waiting_on_others", ms: 2 },
    { name: "decision.feature_compute", group: "own_code", ms: 10 },
    { name: "decision.model_scoring", group: "waiting_on_others", ms: 30 },
    { name: "decision.action", group: "own_code", ms: 4 },
  ],
  model_features: ["first_payment_to_payee"],
  switches: [{ feature: "first_payment_to_payee", label: "First payment to payee", change: "flips the logged value" }],
};

const EXPLAIN_AVAILABLE = {
  available: true,
  label: "contribution to the score (XGBoost TreeSHAP on the logged features)",
  explanation_note: "explanation computed from the logged features",
  bias: 0.1,
  contributions: [
    { feature: "first_payment_to_payee", value: true, contribution: 0.5 },
    { feature: "amount", value: 100, contribution: -0.2 },
  ],
  recomputed: 0.82,
  stored: 0.82,
  abs_diff: 0.000001,
};

const EXPLAIN_UNAVAILABLE = {
  available: false,
  reason: "the logged features do not reproduce the stored score",
  recomputed: 0.5,
  stored: 0.82,
};

function mockApi(page: Page, options?: { decisions?: unknown[]; explain?: unknown }) {
  const decisions = options?.decisions ?? DECISIONS;
  const explain = options?.explain ?? EXPLAIN_AVAILABLE;
  return page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(MODEL) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(OVERVIEW) });
      return;
    }
    if (url.includes("/explain")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(explain) });
      return;
    }
    if (url.includes("/what-if")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          what_if: true,
          logged: { decision: "hold", decision_path: "model", score_raw: 0.82, score_calibrated: 0.91, fallback_reason: null, reason_codes: null },
          replayed: { decision: "allow", decision_path: "model", score_raw: 0.2, score_calibrated: 0.3, fallback_reason: null, reason_codes: null },
          changes_applied: { first_payment_to_payee: { from: true, to: false } },
          model_unavailable: false,
        }),
      });
      return;
    }
    if (url.includes("/decisions/pmt_hold_1")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(DETAIL_HOLD) });
      return;
    }
    if (url.includes("decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [DECISIONS[0]] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
}

test("live consistency and edge cases", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  // (a) consistency: verdict, calibrated %, stage names/ms, measured total, contribution values.
  await expect(page.getByText("HOLD", { exact: true })).toBeVisible();
  await expect(page.getByText("91.0%")).toBeVisible();
  await expect(page.getByText("decision.registry_wait")).toBeVisible();
  await expect(page.getByText("60.0 / 100 ms")).toBeVisible();
  await expect(page.getByText("0.5")).toBeVisible();
  await expect(page.getByText("0.7")).toBeVisible(); // threshold label

  // readouts equal overview JSON
  await expect(page.getByText("2", { exact: true }).first()).toBeVisible();

  await page.screenshot({ path: join("test-results", "live", "a-consistency.png"), fullPage: true });

  // (b) null stage_times
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/decisions/pmt_null")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ ...DETAIL_HOLD, payment_id: "pmt_null", measured_stage_ms: null, stage_times: null }),
      });
      return;
    }
    // fall through by re-invoking? Simpler: handle banks/overview/model
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(MODEL) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...OVERVIEW, not_recorded: 1 }) });
      return;
    }
    if (url.includes("/decisions?decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions: [{ ...DECISIONS[0], payment_id: "pmt_null", measured_stage_ms: null }] }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_null");
  await expect(page.getByText("not recorded").first()).toBeVisible();
  await expect(page.getByText("1 not recorded")).toBeVisible();
  await page.screenshot({ path: join("test-results", "live", "b-null.png"), fullPage: true });

  // (c) explain unavailable
  await mockApi(page, { explain: EXPLAIN_UNAVAILABLE });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");
  await expect(page.getByText("explanation unavailable")).toBeVisible();
  await expect(page.getByText("the logged features do not reproduce the stored score")).toBeVisible();
  await page.screenshot({ path: join("test-results", "live", "c-explain-unavailable.png"), fullPage: true });

  // (d) rules-path and unscored
  const rulesDetail = { ...DETAIL_HOLD, decision_path: "rules", reason_codes: ["payee_risk_high"] };
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(MODEL) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(OVERVIEW) });
      return;
    }
    if (url.includes("/decisions/pmt_rules")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...rulesDetail, payment_id: "pmt_rules" }) });
      return;
    }
    if (url.includes("/decisions/pmt_unscored")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...DETAIL_HOLD, payment_id: "pmt_unscored", decision: "unscored", decision_path: "unscored", score_calibrated: null, reason_codes: null }) });
      return;
    }
    if (url.includes("decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions: [{ payment_id: "pmt_rules", decision: "hold", event_time: "2026-10-28T11:59:00+05:30", amount_paise: 1000, measured_stage_ms: 60 }] }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_rules");
  await expect(page.getByText("reason codes at decision time (rules path)")).toBeVisible();
  await expect(page.getByText("payee_risk_high")).toBeVisible();
  await page.goto("/engine/live?bank=bank_0&payment=pmt_unscored");
  await expect(page.getByText("none")).toBeVisible();

  // (e) what-if
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");
  const requestPromise = page.waitForRequest((request) => request.url().includes("/what-if"));
  await page.getByLabel("First payment to payee").check();
  const request = await requestPromise;
  expect(request.postDataJSON()).toMatchObject({ changes: { first_payment_to_payee: false }, model_unavailable: false });
  await expect(page.getByText("WHAT-IF PREVIEW")).toBeVisible();
  await expect(page.getByText("ALLOW", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Back to the real decision" }).click();
  await expect(page.getByText("HOLD", { exact: true })).toBeVisible();
  await page.screenshot({ path: join("test-results", "live", "e-whatif.png"), fullPage: true });

  // (f) stream
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/stream")) {
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: "event: decision\ndata: {\"payment_id\":\"pmt_stream_1\",\"event_time\":\"2026-10-28T11:59:30+05:30\",\"amount_paise\":1000,\"decision\":\"hold\",\"measured_stage_ms\":10,\"score_calibrated\":0.1}\n\nevent: decision\ndata: {\"payment_id\":\"pmt_stream_1\",\"event_time\":\"2026-10-28T11:59:30+05:30\",\"amount_paise\":1000,\"decision\":\"hold\",\"measured_stage_ms\":10,\"score_calibrated\":0.1}\n\n",
      });
      return;
    }
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(MODEL) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(OVERVIEW) });
      return;
    }
    if (url.includes("decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions: [] }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
  await page.goto("/engine/live?bank=bank_0");
  await expect(page.locator("table tbody tr")).toHaveCount(1);

  // (g) large data
  const largeDecisions = Array.from({ length: 5000 }, (_, index) => ({
    payment_id: `pmt_large_${index}`,
    event_time: "2026-10-28T11:59:00+05:30",
    amount_paise: 100000,
    sender_account_id: "acc_1",
    receiver_vpa: "shop@bank",
    decision: "allow",
    decision_path: "model",
    score_calibrated: 0.1,
    measured_stage_ms: 10,
  }));
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(MODEL) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...OVERVIEW, total: 5000 }) });
      return;
    }
    if (url.includes("decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [DECISIONS[0]] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 5000, before: null, decisions: largeDecisions }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
  await page.goto("/engine/live?bank=bank_0");
  const chartBox = await page.locator("canvas").boundingBox();
  const viewport = page.viewportSize();
  if (chartBox !== null && viewport !== null) {
    expect(chartBox.x + chartBox.width).toBeLessThanOrEqual(viewport.width + 1);
  }
  await page.getByRole("button", { name: "Show more" }).click();
  await page.screenshot({ path: join("test-results", "live", "g-large.png"), fullPage: true });

  // (h) keyboard
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");
  const dot = page.getByRole("button", { name: /Explain held payment/ }).first();
  await dot.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("pmt_hold_1")).toBeVisible();
});