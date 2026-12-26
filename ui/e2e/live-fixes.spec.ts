// File: ui/e2e/live-fixes.spec.ts
// Purpose: The seven fixes from the live click-through, plus the model page's calibration point count. Every test
// answers with a typed mock of the console API, so it checks the page's own rendering and not a live stack.
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { expect, test, type Locator, type Page, type Route } from "@playwright/test";
import type {
  AccountResponse,
  DecisionDetailResponse,
  DecisionListResponse,
  ModelResponse,
  OverviewResponse,
} from "@/api/engine/client";

/** Reads a saved report from the repository, whichever directory the test run starts in. */
function readReport(relative: string): unknown {
  const candidates = [resolve(process.cwd(), "..", relative), resolve(process.cwd(), relative)];
  const found = candidates.find((path) => existsSync(path));
  if (found === undefined) {
    throw new Error(`cannot find ${relative} from ${process.cwd()}`);
  }
  return JSON.parse(readFileSync(found, "utf8")) as unknown;
}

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
  total: 3,
  allow: 2,
  warn: 0,
  hold: 1,
  unscored: 0,
  recorded: 3,
  not_recorded: 0,
  p50_measured_stage_ms: 1.26,
  p95_measured_stage_ms: 1.5,
};

const DECISIONS: DecisionListResponse["decisions"] = [
  {
    payment_id: "pmt_1",
    event_time: "2026-10-28T11:59:00+05:30",
    amount_paise: 4850000,
    sender_account_id: "acc_1",
    receiver_vpa: "shop@bank",
    decision: "hold",
    decision_path: "model",
    score_raw: 0.82,
    score_calibrated: 0.91,
    measured_stage_ms: 1.26,
  },
  {
    payment_id: "pmt_2",
    event_time: "2026-10-28T11:58:30+05:30",
    amount_paise: 100000,
    sender_account_id: "acc_2",
    receiver_vpa: "shop2@bank",
    decision: "allow",
    decision_path: "model",
    score_raw: 0.15,
    score_calibrated: 0.12,
    measured_stage_ms: 1.5,
  },
  {
    payment_id: "pmt_3",
    event_time: "2026-10-28T11:58:00+05:30",
    amount_paise: 250000,
    sender_account_id: "acc_3",
    receiver_vpa: "shop3@bank",
    decision: "allow",
    decision_path: "rules",
    score_raw: null,
    score_calibrated: 0.2,
    measured_stage_ms: 2,
  },
];

const DETAIL: DecisionDetailResponse = {
  payment_id: "pmt_1",
  event_time: "2026-10-28T11:59:00+05:30",
  amount_paise: 4850000,
  sender_account_id: "acc_1",
  receiver_vpa: "shop@bank",
  decision: "hold",
  decision_path: "model",
  score_raw: 0.82,
  score_calibrated: 0.91,
  measured_stage_ms: 100,
  mode: "shadow",
  reason_codes: null,
  fallback_reason: null,
  stage_times: [
    { name: "queue", group: "waiting_on_others", ms: 40 },
    { name: "score", group: "own_code", ms: 60 },
  ],
  model_features: ["f_payee_first_seen"],
  switches: [],
};

const DETAIL_NULL_SWITCH = {
  ...DETAIL,
  switches: [
    { feature: "f_payee_first_seen", label: "Payee first seen", change: "turn off", logged_value: true },
    { feature: "f_null_logged", label: "Null logged feature", change: "turn off", logged_value: null },
  ],
} as unknown as DecisionDetailResponse;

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
  explanations: {
    enabled: true,
    reason: null,
    booster_sha256: null,
    onnx_sha256: null,
    card_booster_sha256: null,
    card_onnx_sha256: null,
  },
};

/** The comparison file's shape, with two deciders and all five metrics. */
const COMPARISON: Record<string, unknown> = {
  data: {
    decision_cut: {
      key: "manifest.xgboost_cut",
      source: "runs/full/run_a320_stage5c/extra_reporting.json",
      value: 0.9631869778454679,
    },
    stress: {
      rules: {
        genuine_restriction_rate: { median: 0.047058823529411764, p10: 0.029411764705882353, p90: 0.06178292555960438, unit: "fraction", world_count: 120 },
        median_time_to_detection_hours: { median: 20.208333333333336, p10: 5.633333333333335, p90: 144.66333333333333, unit: "hours", world_count: 118 },
        recall_at_capacity: { median: 0.28285714285714286, p10: 0.1111111111111111, p90: 0.4404166666666669, unit: "fraction", world_count: 120 },
        yield_measured: { median: 0.2727272727272727, p10: 0.09340659340659341, p90: 0.5, unit: "fraction", world_count: 120 },
        yield_reweighted: { median: 0.00924479359203021, p10: 0.0024893529745624436, p90: 0.028546174667386084, unit: "fraction", world_count: 120 },
      },
      xgboost: {
        genuine_restriction_rate: { median: 0.01764705882352941, p10: 0.0059666061384472295, p90: 0.02733876683203404, unit: "fraction", world_count: 120 },
        median_time_to_detection_hours: { median: 34.36666666666667, p10: 0.0, p90: 1100.6033333333335, unit: "hours", world_count: 43 },
        recall_at_capacity: { median: 0.0, p10: 0.0, p90: 0.08333333333333333, unit: "fraction", world_count: 120 },
        yield_measured: { median: 0.0, p10: 0.0, p90: 0.25, unit: "fraction", world_count: 119 },
        yield_reweighted: { median: 0.0, p10: 0.0, p90: 0.009282499555088848, unit: "fraction", world_count: 119 },
      },
    },
  },
};

/** 38 points with no calibrated score at all. */
const ACCOUNT_NULL_SCORES: AccountResponse = {
  bank_id: "bank_0",
  account_id: "acc_1",
  sent: [],
  received: [],
  sent_truncated: false,
  received_truncated: false,
  labels: [],
  recent_payments: [],
  account_risk: { state: "none", points: [] },
};
for (let index = 0; index < 38; index += 1) {
  const minutes = String(index).padStart(2, "0");
  ACCOUNT_NULL_SCORES.sent.push({
    payment_id: `pmt_null_${index}`,
    event_time: `2026-10-28T10:${minutes}:00+05:30`,
    decision: index % 2 === 0 ? "allow" : "warn",
    decision_path: "rules",
    score_calibrated: null,
    reason_codes: ["ROUTINE_LIFE"],
  });
}

/** The strip's counts: one slice is enough for a screen test. */
const COUNTS = { bank_id: "bank_0", window_minutes: 30, slice_seconds: 10, slices: [{ start: null, allow: 1, warn: 0, hold: 1, unscored: 0 }] };

type MockOptions = {
  overview?: OverviewResponse;
  decisions?: DecisionListResponse["decisions"];
  held?: DecisionListResponse["decisions"];
  detail?: DecisionDetailResponse;
  model?: ModelResponse;
  account?: AccountResponse;
  showcase?: unknown;
  whatIf?: { status: number; body: unknown };
};

function mockApi(page: Page, options: MockOptions = {}) {
  const overview = options.overview ?? OVERVIEW;
  const decisions = options.decisions ?? DECISIONS;
  const held = options.held ?? [];
  const detail = options.detail ?? DETAIL;
  const modelResponse = options.model ?? MODEL;
  const account = options.account ?? ACCOUNT_NULL_SCORES;
  const showcase = options.showcase ?? { levels: [] };
  const whatIf = options.whatIf ?? {
    status: 200,
    body: {
      what_if: true,
      logged: { decision: "hold", decision_path: "model", score_raw: 0.82, score_calibrated: 0.91, fallback_reason: null, reason_codes: null },
      replayed: { decision: "allow", decision_path: "model", score_raw: 0.2, score_calibrated: 0.3, fallback_reason: null, reason_codes: null },
      changes_applied: {},
      model_unavailable: false,
    },
  };

  return page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    if (url.includes("/decision-counts")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(COUNTS) });
      return;
    }
    if (url.includes("decision=hold")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 20, before: null, decisions: held }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(modelResponse) });
      return;
    }
    if (url.includes("/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(overview) });
      return;
    }
    if (url.includes("/what-if")) {
      await route.fulfill({ status: whatIf.status, contentType: "application/json", body: JSON.stringify(whatIf.body) });
      return;
    }
    if (url.includes("/explain")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ available: false, reason: "not needed here" }) });
      return;
    }
    if (url.includes("/accounts/")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(account) });
      return;
    }
    if (url.includes("/decisions/")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(detail) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions }) });
      return;
    }
    if (url.includes("/testbed/showcase")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(showcase) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });
}

/** True when two boxes share any area. */
function overlaps(a: { x: number; y: number; width: number; height: number }, b: { x: number; y: number; width: number; height: number }): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

test("1 p50 and p95 labels sit apart and keep their numbers", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_1");

  const p50 = page.getByTestId("chart-label-p50");
  const p95 = page.getByTestId("chart-label-p95");
  await visibleValue(p50, "typical 1.26 ms");
  await visibleValue(p95, "95% faster than 1.50 ms");

  const p50Box = await p50.boundingBox();
  const p95Box = await p95.boundingBox();
  expect(p50Box, "p50 label has no box").not.toBeNull();
  expect(p95Box, "p95 label has no box").not.toBeNull();
  expect(overlaps(p50Box!, p95Box!), `p50 ${JSON.stringify(p50Box)} p95 ${JSON.stringify(p95Box)}`).toBe(false);
  expect(p95Box!.y, "p95 stacks above p50").toBeLessThan(p50Box!.y);
});

test("2 the time bar's filled width matches the measured total", async ({ page }) => {
  await mockApi(page);
  await page.goto("/engine/live?bank=bank_0&payment=pmt_1");
  await page.getByRole("tab", { name: "Timing" }).click();

  const track = page.getByTestId("time-track");
  await expect(track).toBeVisible();
  await expect(page.getByTestId("stage-total")).toHaveText("100.0 / 100 ms");

  const measured = await page.getByTestId("time-segment-queue").getAttribute("data-ms");
  const measuredOwn = await page.getByTestId("time-segment-score").getAttribute("data-ms");
  expect(Number(measured) + Number(measuredOwn)).toBe(100);

  const trackBox = await track.boundingBox();
  const queueBox = await page.getByTestId("time-segment-queue").boundingBox();
  const scoreBox = await page.getByTestId("time-segment-score").boundingBox();
  expect(trackBox).not.toBeNull();
  expect(queueBox).not.toBeNull();
  expect(scoreBox).not.toBeNull();

  expect(queueBox!.width).toBeGreaterThanOrEqual(2);
  expect(scoreBox!.width).toBeGreaterThanOrEqual(2);

  const filled = queueBox!.width + scoreBox!.width;
  const ratio = filled / trackBox!.width;
  const expected = 100 / 100;
  expect(Math.abs(ratio - expected), `filled ${filled}px of ${trackBox!.width}px`).toBeLessThanOrEqual(0.01);
});

test("3 a null logged value offers no switch and a 422 shows the API message", async ({ page }) => {
  const message = "feature f_payee_first_seen is not editable for this decision";
  await mockApi(page, {
    detail: DETAIL_NULL_SWITCH,
    whatIf: { status: 422, body: { detail: message } },
  });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_1");
  await page.getByRole("tab", { name: "What if" }).click();

  await expect(page.getByLabel("Payee first seen")).toHaveCount(1);
  await expect(page.getByText("Null logged feature")).toHaveCount(0);

  await page.getByLabel("Payee first seen").check();
  await expect(page.getByText(message)).toBeVisible();
});

test("4 an empty held list shows the message, no header row and no Show more", async ({ page }) => {
  await mockApi(page, { held: [] });
  await page.goto("/engine/live?bank=bank_0&payment=pmt_1");

  const section = page.getByTestId("held-empty").locator("xpath=ancestor::section[1]");
  await visibleValue(section.getByTestId("held-empty"), "No held payments in this window");
  await expect(section.locator("table")).toHaveCount(0);
  await expect(section.locator("thead")).toHaveCount(0);
  await expect(section.getByRole("button", { name: "Show 10 more" })).toHaveCount(0);
});

test("5 38 null-scored points plot nothing but still mark every lane position", async ({ page }) => {
  await mockApi(page, { account: ACCOUNT_NULL_SCORES });
  await page.goto("/engine/accounts/acc_1");

  const chart = page.getByTestId("account-chart");
  await expect(chart).toHaveAttribute("data-plotted-count", "0");
  const markers = page.getByTestId("lane-marker");
  await expect(markers).toHaveCount(38);
  await expect(page.locator('[data-testid="lane-marker"].bg-ember')).toHaveCount(0);
});

test("6 the comparison table shows every decider, metric, median and p10-p90", async ({ page }) => {
  await mockApi(page, { model: { ...MODEL, comparison: COMPARISON } });
  await page.goto("/engine/model");

  await expect(page.getByTestId("comparison-row-rules")).toBeVisible();
  await expect(page.getByTestId("comparison-row-xgboost")).toBeVisible();
  for (const metric of [
    "recall_at_capacity",
    "genuine_restriction_rate",
    "median_time_to_detection_hours",
    "yield_measured",
    "yield_reweighted",
  ]) {
    await expect(page.getByTestId(`comparison-column-${metric}`)).toBeVisible();
  }

  await expect(page.getByTestId("comparison-cut-source")).toHaveText("runs/full/run_a320_stage5c/extra_reporting.json");
  await expect(page.getByTestId("comparison-cut-value")).toHaveText("0.9632");
  await visibleValue(page.getByTestId("comparison-median-rules-recall_at_capacity"), "28.3%");
  await visibleValue(page.getByTestId("comparison-range-rules-recall_at_capacity"), "11.1%–44.0%");
  await visibleValue(page.getByTestId("comparison-median-xgboost-median_time_to_detection_hours"), "34.4 h");
  await visibleValue(page.getByTestId("comparison-range-xgboost-median_time_to_detection_hours"), "0.0 h–1100.6 h");
  await expect(page.getByTestId("comparison-cell-rules-recall_at_capacity")).toHaveAttribute("title", "world_count 120");

  const text = await page.getByTestId("model-page").innerText();
  expect(text).not.toContain("{");
  expect(text).not.toContain("}");
});

test("7 proof without titles has no title column", async ({ page }) => {
  await mockApi(page, {
    showcase: {
      levels: [
        { level: 1, status: "PASSED", finished_at: "2026-10-01T10:00:00+05:30", code_version: "abc1234", checks: [] },
        { level: 2, status: "PASSED", finished_at: "2026-10-02T10:00:00+05:30", code_version: "abc1234", checks: [] },
      ],
    },
  });
  await page.goto("/testbed/proof");

  const table = page.getByTestId("proof-table");
  await expect(table.getByRole("row")).toHaveCount(3);
  await expect(table.getByRole("columnheader", { name: "title" })).toHaveCount(0);
  await visibleValue(table.getByRole("columnheader", { name: "level" }), "level");
  await visibleValue(table.getByRole("columnheader", { name: "status" }), "status");
});

test("8 the calibration chart plots every stored point", async ({ page }) => {
  const calibration = readReport("reports/level_18/console/calibration.json") as { data: { points: unknown[] } };
  const expected = calibration.data.points.length;
  expect(expected).toBeGreaterThan(0);

  await mockApi(page, { model: { ...MODEL, calibration: calibration as unknown as Record<string, unknown> } });
  await page.goto("/engine/model");

  // The payment model and the account model have a chart each; together they show every stored point.
  const charts = page.getByTestId("calibration-chart");
  await expect(charts).toHaveCount(2);
  const plotted = await charts.evaluateAll((items) => items.map((item) => Number(item.getAttribute("data-points"))));
  expect(plotted.every((count) => count > 0)).toBe(true);
  expect(plotted[0] + plotted[1]).toBe(expected);
  await expect(page.getByTestId("calibration-point")).toHaveCount(expected);
});

/** The two widths both redesign bugs are checked at. */
const WIDTHS = [1280, 1440];

/** Two held payments far apart in time and stage time, so a button on the wrong scale lands off its mark. */
const TWO_HELD: DecisionListResponse["decisions"] = [
  { ...DECISIONS[0], payment_id: "pmt_1", event_time: "2026-10-28T11:59:00+05:30", measured_stage_ms: 5 },
  { ...DECISIONS[0], payment_id: "pmt_4", event_time: "2026-10-28T11:58:40+05:30", measured_stage_ms: 60 },
];

/** The colour the canvas shows under the centre of one held marker, as "r,g,b". */
async function colourUnder(marker: Locator): Promise<string> {
  return marker.evaluate((button) => {
    const canvas = button.parentElement?.querySelector("canvas");
    const context = canvas?.getContext("2d");
    if (!canvas || !context) {
      throw new Error("the held marker has no canvas beside it");
    }
    const box = button.getBoundingClientRect();
    const drawn = canvas.getBoundingClientRect();
    const x = ((box.x + box.width / 2 - drawn.x) / drawn.width) * canvas.width;
    const y = ((box.y + box.height / 2 - drawn.y) / drawn.height) * canvas.height;
    return Array.from(context.getImageData(Math.round(x), Math.round(y), 1, 1).data.slice(0, 3)).join(",");
  });
}

for (const width of WIDTHS) {
  test(`bug 1: held markers sit on their marks at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await mockApi(page, { decisions: TWO_HELD, held: TWO_HELD });
    await page.goto("/engine/live?bank=bank_0&payment=pmt_1");

    const markers = page.getByTestId("held-marker");
    await expect(markers).toHaveCount(2);
    for (const marker of await markers.all()) {
      // The ember mark, #ff6a2b, must be exactly under the middle of its button.
      await expect.poll(() => colourUnder(marker)).toBe("255,106,43");
    }
  });

  test(`bug 4: what-if replays every switched-on change together at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await mockApi(page, {
      detail: {
        ...DETAIL,
        switches: [
          { feature: "first_payment_to_payee", label: "First payment to payee", change: "flips the logged value" },
          { feature: "current_balance_paise", label: "Current balance", change: "sets current_balance_paise to 0" },
        ],
      },
    });
    const sent: unknown[] = [];
    page.on("request", (request) => {
      if (request.url().includes("/what-if")) {
        sent.push(request.postDataJSON());
      }
    });
    await page.goto("/engine/live?bank=bank_0&payment=pmt_1");
    await page.getByRole("tab", { name: "What if" }).click();

    await page.getByLabel("First payment to payee").check();
    await page.getByLabel("Current balance").check();
    await expect.poll(() => sent.at(-1)).toEqual({
      changes: { first_payment_to_payee: false, current_balance_paise: 0 },
      model_unavailable: false,
    });

    await page.getByLabel("First payment to payee").uncheck();
    await expect.poll(() => sent.at(-1)).toEqual({ changes: { current_balance_paise: 0 }, model_unavailable: false });
    await expect(page.getByTestId("whatif-banner")).toBeVisible();
    await expect(page.getByLabel("Current balance")).toBeChecked();

    await page.getByLabel("Current balance").uncheck();
    await expect(page.getByTestId("whatif-banner")).toHaveCount(0);
    expect(sent).toHaveLength(3);
  });
}

test("the side card scrolls its last explanation row into view at 1280x800", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await mockApi(page);
  const features = ["f_one", "f_two", "f_three", "f_four", "f_five", "f_six", "f_seven"];
  // Registered after mockApi, so it answers the explain call first.
  await page.route("**/api/**/explain", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        available: true,
        label: "contribution to the score",
        contributions: features.map((feature, index) => ({ feature, value: index, contribution: 0.9 - index / 10 })),
        abs_diff: 0,
      }),
    }),
  );
  await page.goto("/engine/live?bank=bank_0&payment=pmt_1");

  const card = page.getByTestId("side-card");
  const last = card.getByTestId("contribution-f_seven-value");
  await expect(last).toBeAttached();
  // A real wheel: scrollIntoViewIfNeeded would also move a box the reader cannot scroll.
  await card.hover();
  await page.mouse.wheel(0, 3000);
  await expect(last).toBeInViewport();
  const [rowBox, cardBox] = [await last.boundingBox(), await card.boundingBox()];
  expect(rowBox && cardBox && rowBox.y >= cardBox.y && rowBox.y + rowBox.height <= cardBox.y + cardBox.height).toBe(true);
});

/** One action row for the Actions and Approvals screens. */
function actionRow(actionId: number, extra: Record<string, unknown> = {}) {
  return {
    action_id: actionId,
    decision_id: actionId,
    run_id: "run",
    account_id: `acc_${actionId}`,
    account_type: "person",
    action: "lien_on_disputed_amount",
    complaint_id: `cmp_${actionId}`,
    amount_paise: 500000,
    expected_harm_paise: 1162500,
    status: "active",
    decided_at: "2026-10-28T11:59:00+05:30",
    expires_at: "2026-11-27T11:59:00+05:30",
    released_at: null,
    has_open_appeal: false,
    ...extra,
  };
}

/** Mocks the two-row action list, its details, and an empty approvals list. */
async function mockActions(page: Page) {
  const totals = {
    active: 4100,
    pending_approval: 3,
    released: 0,
    rejected: 0,
    expired: 0,
    open_appeals: 2,
    expiring_24h: 9,
  };
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    const json = (body: unknown) =>
      route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    if (url.includes("/v1/console/banks")) {
      return json({ banks: ["bank_0"] });
    }
    if (url.includes("/approvals")) {
      return json({ items: [] });
    }
    const detail = url.match(/\/actions\/(\d+)/);
    if (detail) {
      return json({
        ...actionRow(Number(detail[1])),
        decision: {
          case_id: "case",
          case_kind: "account",
          mule_probability: 0.7,
          balance_paise: 2000000,
          complaint_ids: ["cmp"],
          chosen_action: "lien_on_disputed_amount",
          needs_approval: false,
          expected_harm_paise: 1162500,
          reasons: ["r"],
          formula_note: null,
          candidates: [
            {
              action: "lien_on_disputed_amount",
              precondition_met: true,
              unmet_reason: null,
              protected_paise: 500000,
              fraud_harm_paise: 1050000,
              genuine_harm_paise: 112500,
              review_cost_paise: 0,
              expected_harm_paise: 1162500,
              needs_approval: false,
              formula: {
                mule_probability: 0.7,
                at_risk_paise: 2000000,
                protected_paise: 500000,
                restriction_days: 30,
                restriction_day_cost_paise: 50000,
                segment_weight: 1,
                share_restricted: 0.25,
                analyst_cost_paise: null,
              },
            },
          ],
        },
        sibling_actions: [],
        appeals: [],
        approval_task: null,
      });
    }
    return json({ items: url.includes("status=released") ? [] : [actionRow(1), actionRow(2)], truncated: true, totals });
  });
}

test("bug 2: action totals come from the API and rows open by keyboard", async ({ page }) => {
  await mockActions(page);
  await page.goto("/engine/actions?bank=bank_0");

  await expect(page.getByTestId("active-count")).toHaveText("4100");
  await expect(page.getByTestId("formula")).toContainText("70.0% mule × (₹20,000.00 at risk − ₹5,000.00 protected)");
  for (const [row, key, id] of [
    [1, "Enter", "2"],
    [0, "Space", "1"],
  ] as const) {
    await page.getByTestId("action-row").nth(row).focus();
    await page.keyboard.press(key);
    await expect(page).toHaveURL(new RegExp(`action=${id}`));
    await expect(page.getByTestId("action-row").nth(row)).toHaveAttribute("aria-selected", "true");
  }
});

test("bug 3: active liens show when no approval task is open", async ({ page }) => {
  await mockActions(page);
  await page.goto("/engine/approvals?bank=bank_0");

  await expect(page.getByText("No open approvals")).toBeVisible();
  await expect(page.getByTestId("lien-row")).toHaveCount(1);
  await expect(page.getByTestId("balance-bar")).toBeVisible();
});
