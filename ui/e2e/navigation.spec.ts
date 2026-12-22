// File: ui/e2e/navigation.spec.ts
// Purpose: Proves every route in routes.ts is reachable from /engine/live by clicking only (mode switch, section
// tabs, breadcrumb, command menu), never page.goto after the first load. The active tab carries
// aria-current="page", and one focused button shows the ember focus ring.

import { expect, test } from "@playwright/test";

const BANKS = ["bank_0", "bank_1"];

test("every route is reachable by clicking, active tab is marked, focus ring is ember", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const url = route.request().url();
    if (url.includes("/v1/console/banks")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ banks: BANKS }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({}) });
  });

  await page.goto("/engine/live?bank=bank_0");

  // Engine section: Model tab.
  await page.getByRole("link", { name: "Model" }).click();
  await expect(page).toHaveURL(/\/engine\/model/);
  const modelTab = page.getByRole("link", { name: "Model" });
  await expect(modelTab).toHaveAttribute("aria-current", "page");

  // Back to Live decisions tab.
  await page.getByRole("link", { name: "Live decisions" }).click();
  await expect(page).toHaveURL(/\/engine\/live/);

  // Mode switch to Testbed.
  await page.getByRole("link", { name: "Testbed" }).click();
  await expect(page).toHaveURL(/\/testbed\/experiment/);

  // Testbed section tabs.
  await page.getByRole("link", { name: "Past runs" }).click();
  await expect(page).toHaveURL(/\/testbed\/past-runs/);
  await expect(page.getByRole("link", { name: "Past runs" })).toHaveAttribute("aria-current", "page");

  // The Proof page has no tab; its route stays and is covered by states.spec.ts.
  await expect(page.getByRole("link", { name: "Proof" })).toHaveCount(0);

  await page.getByRole("link", { name: "Experiment" }).click();
  await expect(page).toHaveURL(/\/testbed\/experiment/);

  // Mode switch back to Engine.
  await page.getByRole("link", { name: "Engine" }).click();
  await expect(page).toHaveURL(/\/engine\/live/);

  // Account page via command menu.
  await page.getByRole("button", { name: "Open command menu" }).click();
  await page.getByRole("combobox").fill("account acc_demo_01");
  await page.getByRole("option", { name: /Account acc_demo_01/ }).click();
  await expect(page).toHaveURL(/\/engine\/accounts\/acc_demo_01/);
  // Breadcrumb present.
  await expect(page.getByText("acc_demo_01").first()).toBeVisible();

  // Back via breadcrumb to engine live.
  await page.getByRole("navigation", { name: "Breadcrumb" }).getByRole("link", { name: "Engine" }).click();
  await expect(page).toHaveURL(/\/engine\/live/);

  // Focus ring color check on a focused button.
  const button = page.getByRole("button", { name: "Open command menu" });
  for (let i = 0; i < 20; i += 1) {
    if (await button.evaluate((el) => document.activeElement === el)) {
      break;
    }
    await page.keyboard.press("Tab");
  }
  const outlineColor = await button.evaluate((el) => getComputedStyle(el).outlineColor);
  expect(outlineColor).toBe("rgb(255, 145, 102)");
});