import { expect, test, type Page, type Route, type Locator } from "@playwright/test";
import type {
  DecisionDetailResponse,
  OverviewResponse,
  ExplainResponse,
  DecisionListResponse,
  ModelResponse,
} from "@/api/engine/client";

async function visibleValue(locator: Locator, expected: string): Promise<void> {
  await expect(locator).toBeVisible();
  await expect(locator).not.toHaveClass(/sr-only/);
  await expect(locator).toHaveText(expected);
}

const BANKS = ["bank_0"];

const OVERVIEW: OverviewResponse = {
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

const MODEL: ModelResponse = {
  comparison: {},
  calibration: {},
  hidden_depth: {},
  reason_codes: {},
  model_cards: { payment: {}, account: {} },
  scoring_modes: { bank_0: "models_with_fallback" },
  thresholds: { hold: 0.7, warn: 0.4, applies_to: "raw_score", source: "config/decision_thresholds.yaml" },
  operating_points: [],
  score_readers: [],
  explanations: { enabled: true, reason: null, booster_sha256: null, onnx_sha256: null, card_booster_sha256: null, card_onnx_sha256: null },
};

const DECISIONS: DecisionListResponse["decisions"] = [
  {
    payment_id: "pmt_hold_1",
    event_time: "2026-10-28T11:59:00+05:30",
    amount_paise: 4850000,
    sender_account_id: "acc_1",
    receiver_vpa: "shop@bank",
    decision: "hold",
    decision_path: "model",
    score_raw: 0.82,
    score_calibrated: 0.91,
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
    score_raw: 0.15,
    score_calibrated: 0.12,
    measured_stage_ms: 40,
  },
];

const DETAIL_HOLD: DecisionDetailResponse = {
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

const DETAIL_SCORE_ORDER: DecisionDetailResponse = {
  ...DETAIL_HOLD,
  score_raw: 0.55,
  score_calibrated: 0.6,
};

const EXPLAIN_AVAILABLE: ExplainResponse = {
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

const EXPLAIN_SIX: ExplainResponse = {
  available: true,
  label: "contribution to the score (XGBoost TreeSHAP on the logged features)",
  explanation_note: "explanation computed from the logged features",
  bias: 0.1,
  contributions: [
    { feature: "f_small", value: 1, contribution: 0.1 },
    { feature: "f_big_neg", value: 2, contribution: -0.9 },
    { feature: "f_mid", value: 3, contribution: 0.3 },
    { feature: "f_small_neg", value: 4, contribution: -0.2 },
    { feature: "f_large", value: 5, contribution: 0.5 },
    { feature: "f_mid_neg", value: 6, contribution: -0.4 },
  ],
  recomputed: 0.82,
  stored: 0.82,
  abs_diff: 0.000002,
};

const EXPLAIN_UNAVAILABLE: ExplainResponse = {
  available: false,
  reason: "the logged features do not reproduce the stored score",
  recomputed: 0.5,
  stored: 0.82,
};

/** The strip's counts: one slice is enough for a screen test. */
const COUNTS = { bank_id: "bank_0", window_minutes: 30, slice_seconds: 10, slices: [{ start: null, allow: 1, warn: 0, hold: 1, unscored: 0 }] };

function mockApi(page: Page, options?: { decisions?: unknown[]; explain?: unknown }) {
  const decisions = options?.decisions ?? DECISIONS;
  const explain = options?.explain ?? EXPLAIN_AVAILABLE;
  return page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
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
    if (url.includes("/decisions/pmt_score")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...DETAIL_SCORE_ORDER, payment_id: "pmt_score" }) });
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

test("a1 readouts match overview", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  await visibleValue(page.getByTestId("readout-total"), "2");
  await visibleValue(page.getByTestId("readout-held"), "1");
  await visibleValue(page.getByTestId("readout-warn"), "0");
  await visibleValue(page.getByTestId("readout-p95"), "60.0 ms");
});

test("a2 score and thresholds", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decisions/pmt_score")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...DETAIL_SCORE_ORDER, payment_id: "pmt_score" }) });
      return;
    }
    if (url.includes("/decisions/pmt_hold_1")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(DETAIL_HOLD) });
      return;
    }
    await route.fallback();
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_score");

  await visibleValue(page.getByTestId("score-raw"), "raw score 0.5500");
  await visibleValue(page.getByTestId("score-calibrated"), "60.0%");
  await visibleValue(page.getByTestId("threshold-hold"), "hold 0.7000");
  await visibleValue(page.getByTestId("threshold-warn"), "warn 0.4000");

  const needleBox = await page.getByTestId("score-needle").boundingBox();
  const warnBox = await page.getByTestId("threshold-warn").boundingBox();
  const holdBox = await page.getByTestId("threshold-hold").boundingBox();
  if (needleBox !== null && warnBox !== null && holdBox !== null) {
    expect(needleBox.x).toBeGreaterThan(warnBox.x);
    expect(needleBox.x).toBeLessThan(holdBox.x);
  }
});

test("a3 stages and total", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");
  await page.getByRole("tab", { name: "Timing" }).click();

  const stages = DETAIL_HOLD.stage_times ?? [];
  for (const stage of stages) {
    await visibleValue(page.getByTestId(`stage-${stage.name}-ms`), `${Number(stage.ms).toFixed(1)} ms`);
  }
  await visibleValue(page.getByTestId("stage-total"), "60.0 / 100 ms");
});

test("a4 contributions and check", async ({ page }) => {
  await mockApi(page, { explain: EXPLAIN_SIX });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  const sorted = [...(EXPLAIN_SIX.contributions ?? [])].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  for (const contribution of sorted) {
    await visibleValue(page.getByTestId(`contribution-${contribution.feature}-value`), `${contribution.contribution >= 0 ? "+" : ""}${contribution.contribution.toFixed(2)}`);
  }
  await expect(page.getByTestId("explanation-check")).toContainText("0.000002");
});

test("b null stage times", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decisions/pmt_null")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ ...DETAIL_HOLD, payment_id: "pmt_null", measured_stage_ms: null, stage_times: null }),
      });
      return;
    }
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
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
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...OVERVIEW, not_recorded: 1 }) });
      return;
    }
    if (url.includes("decision=hold")) {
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
  await page.getByRole("tab", { name: "Timing" }).click();

  await visibleValue(page.getByText("not recorded", { exact: true }), "not recorded");
  await visibleValue(page.getByTestId("chart-not-recorded"), "1 not recorded");
  await expect(page.locator("[data-testid^='stage-']")).toHaveCount(0);
});

test("c explanation unavailable", async ({ page }) => {
  await mockApi(page, { explain: EXPLAIN_UNAVAILABLE });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  await expect(page.getByText("explanation unavailable:")).toBeVisible();
  await expect(page.getByText("0.500000")).toBeVisible();
  await expect(page.getByText("0.820000")).toBeVisible();
  await expect(page.locator("[data-testid^='contribution-']")).toHaveCount(0);
});

test("d rules path and unscored", async ({ page }) => {
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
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
    if (url.includes("/decisions/pmt_rules")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...DETAIL_HOLD, payment_id: "pmt_rules", decision_path: "rules", reason_codes: ["payee_risk_high"], score_raw: null, score_calibrated: null }) });
      return;
    }
    if (url.includes("/decisions/pmt_unscored")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...DETAIL_HOLD, payment_id: "pmt_unscored", decision: "unscored", decision_path: "unscored", score_raw: null, score_calibrated: null, reason_codes: null }) });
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
  await visibleValue(page.getByText("reason codes at decision time (rules path)"), "reason codes at decision time (rules path)");
  await visibleValue(page.getByText("payee_risk_high"), "payee_risk_high");
  await expect(page.getByText("contribution to the score")).toHaveCount(0);

  await page.goto("/engine/live?bank=bank_0&payment=pmt_unscored");
  await visibleValue(page.getByText("none"), "none");
  await expect(page.getByTestId("score-needle")).toHaveCount(0);
  await expect(page.locator("[data-testid^='contribution-']")).toHaveCount(0);
});

test("i missing amount shows dash", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decisions/pmt_no_amount")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ...DETAIL_HOLD,
          payment_id: "pmt_no_amount",
          amount_paise: undefined,
        } as unknown as DecisionDetailResponse),
      });
      return;
    }
    await route.fallback();
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_no_amount");

  await visibleValue(page.getByTestId("amount"), "—");
  await expect(page.getByText("₹0")).toHaveCount(0);
});

test("j null stage ms shows not recorded", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decisions/pmt_null_stage")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ...DETAIL_HOLD,
          payment_id: "pmt_null_stage",
          stage_times: [
            { name: "decision.feature_compute", group: "own_code", ms: null },
          ] as unknown as DecisionDetailResponse["stage_times"],
        }),
      });
      return;
    }
    await route.fallback();
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_null_stage");
  await page.getByRole("tab", { name: "Timing" }).click();

  await visibleValue(page.getByTestId("stage-decision.feature_compute-ms"), "not recorded");
  await expect(page.getByTestId("stage-decision.feature_compute-ms")).not.toHaveText("0.0 ms");
});

test("k overview failure shows unavailable", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ detail: "boom" }) });
      return;
    }
    await route.fallback();
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  await expect(page.getByText("Data unavailable")).toBeVisible();
  await expect(page.locator("[data-testid^='readout-']")).toHaveCount(0);
});

test("e what-if replay and restore", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");
  await page.getByRole("tab", { name: "What if" }).click();

  const requestPromise = page.waitForRequest((request) => request.url().includes("/what-if"));
  await page.getByLabel("First payment to payee").check();
  const request = await requestPromise;
  expect(request.postDataJSON()).toMatchObject({ changes: { first_payment_to_payee: false }, model_unavailable: false });
  await expect(page.getByTestId("whatif-banner")).toBeVisible();
  await visibleValue(page.getByTestId("verdict-word"), "Allow");

  await page.getByRole("button", { name: "Back to the real decision" }).click();
  await visibleValue(page.getByTestId("verdict-word"), "Hold");

  await page.getByLabel("First payment to payee").check();
  await expect(page.getByTestId("whatif-banner")).toBeVisible();
  await page.keyboard.press("Escape");
  await visibleValue(page.getByTestId("verdict-word"), "Hold");
});

test("f stream deduplicates", async ({ page }) => {
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/stream")) {
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: "event: decision\ndata: {\"payment_id\":\"pmt_stream_1\",\"event_time\":\"2026-10-28T11:59:30+05:30\",\"amount_paise\":1000,\"decision\":\"hold\",\"measured_stage_ms\":10,\"score_calibrated\":0.1}\n\nevent: decision\ndata: {\"payment_id\":\"pmt_stream_1\",\"event_time\":\"2026-10-28T11:59:30+05:30\",\"amount_paise\":1000,\"decision\":\"hold\",\"measured_stage_ms\":10,\"score_calibrated\":0.1}\n\n",
      });
      return;
    }
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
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
  await expect(page.getByTestId("held-row-pmt_stream_1")).toHaveCount(1);
});

test("g large data and show more", async ({ page }) => {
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

  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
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
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...OVERVIEW, total: 5000 }) });
      return;
    }
    if (url.includes("decision=hold")) {
      const before = new URL(url).searchParams.get("before");
      if (before === null) {
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before: null, decisions: [DECISIONS[0]] }) });
      } else {
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 4, before, decisions: [{ ...DECISIONS[0], payment_id: "pmt_hold_2" }] }) });
      }
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 5000, before: null, decisions: largeDecisions }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });

  await page.goto("/engine/live?bank=bank_0");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);
  expect(overflow).toBe(true);

  const requestPromise = page.waitForRequest((request) => request.url().includes("decision=hold") && request.url().includes("before="));
  await page.getByRole("button", { name: "Show 10 more" }).click();
  const request = await requestPromise;
  expect(request.url()).toContain("before=");
  await expect(page.getByTestId("held-row-pmt_hold_2")).toBeVisible();
});

test("h keyboard selects held dot", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_hold_1");

  const dot = page.getByRole("button", { name: /Explain held payment/ }).first();
  for (let index = 0; index < 50; index += 1) {
    if (await dot.evaluate((element) => element === document.activeElement)) {
      break;
    }
    await page.keyboard.press("Tab");
  }
  await expect(dot).toBeFocused();
  await page.keyboard.press("Enter");
  await visibleValue(page.getByTestId("payment-id"), "pmt_hold_1");
});
