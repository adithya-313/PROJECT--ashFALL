import { expect, test, type Locator, type Route } from "@playwright/test";

async function visibleValue(locator: Locator, expected: string) {
  await expect(locator).toBeVisible();
  await expect(locator).toHaveText(expected);
}

test("account screen shows stored values", async ({ page }) => {
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/bank_0/accounts/acc_1")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          bank_id: "bank_0",
          account_id: "acc_1",
          sent: [
            { payment_id: "pmt_1", event_time: "2026-10-28T11:59:00+05:30", decision: "hold", decision_path: "model", score_calibrated: 0.91, reason_codes: ["r1"] },
          ],
          received: [],
          labels: [{ label_id: "l1", verdict: "hold", source: "analyst", arrival_time: "2026-10-28T11:58:00+05:30" }],
          recent_payments: [{ payment_id: "pmt_1", event_time: "2026-10-28T11:59:00+05:30", decision: "hold", score_calibrated: 0.91 }],
          sent_truncated: true,
          received_truncated: false,
          account_risk: { state: "none", points: [] },
        }),
      });
      return;
    }
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: ["bank_0"] }) });
      return;
    }
    if (url.includes("/v1/console/model")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
      return;
    }
    if (url.includes("/v1/console/bank_0/overview")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ total: 1, allow: 0, warn: 0, hold: 1, unscored: 0, recorded: 1, not_recorded: 0 }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });

  await page.goto("/engine/accounts/acc_1");
  await visibleValue(page.getByTestId("account-verdict"), "Hold");
  await visibleValue(page.getByTestId("account-score"), "91.0%");
  await visibleValue(page.getByTestId("truncated-note"), "showing the latest 2000");
  await expect(page.getByTestId("account-reason-codes")).toContainText("r1");
});

test("model screen shows fallback button", async ({ page }) => {
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/model")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          comparison: { a: 1 },
          calibration: {},
          hidden_depth: {},
          reason_codes: {},
          model_cards: { payment: { name: "m" }, account: {} },
          scoring_modes: { bank_0: "models_with_fallback" },
          thresholds: { hold: 0.7, warn: 0.4, applies_to: "raw_score", source: "config" },
          explanations: { enabled: true },
        }),
      });
      return;
    }
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: ["bank_0"] }) });
      return;
    }
    if (url.includes("/decisions")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ bank_id: "bank_0", limit: 100, before: null, decisions: [{ payment_id: "pmt_model", decision_path: "model" }] }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });

  await page.goto("/engine/model");
  await expect(page.getByTestId("fallback-button")).toBeVisible();
  await expect(page.getByTestId("fallback-button")).toHaveAttribute("href", /whatif=model_down/);
});

test("proof screen shows statuses and never PASSED for not_run", async ({ page }) => {
  await page.route("**/api/**", async (route: Route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: ["bank_0"] }) });
      return;
    }
    if (url.includes("showcase")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          levels: [
            { level: 1, title: "Level one", status: "PASSED", finished_at: "2026-01-01", code_version: "abc", checks: [{ name: "c1", kind: "normal", status: "PASSED", key_number: "1" }] },
            { level: 2, title: "Level two", status: "not_run_yet", finished_at: "—", code_version: "—", checks: [] },
            { level: 3, title: "Level three", status: "unreadable", finished_at: "—", code_version: "—", checks: [] },
          ],
        }),
      });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });

  await page.goto("/testbed/proof");
  const rows = page.getByTestId("proof-row");
  await expect(rows).toHaveCount(3);
  await expect(page.getByTestId("proof-status").nth(0)).toHaveText("PASSED");
  await expect(page.getByTestId("proof-status").nth(1)).toHaveText("not_run_yet");
  await expect(page.getByTestId("proof-status").nth(2)).toHaveText("unreadable");
});
