// File: ui/eslint.config.js
// Purpose: Lints the TypeScript sources, keeps the engine and Testbed API clients apart, and ignores build output,
// generated schemas and Playwright artifacts.

import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

const TESTBED_IMPORT = {
  group: ["**/api/testbed/**", "**/api/testbed", "*api/testbed*"],
  message: "Engine code must read only the engine API client; the Testbed client belongs to Testbed screens.",
};

const ENGINE_IMPORT = {
  group: ["**/api/engine/**", "**/api/engine", "*api/engine*"],
  message: "Testbed code must read only the Testbed API client; the engine client belongs to engine screens.",
};

export default tseslint.config(
  {
    ignores: [
      "dist/**",
      "node_modules/**",
      "test-results/**",
      "playwright-report/**",
      "openapi/**",
      "src/api/**/schema.ts",
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["**/*.{ts,tsx}"],
    plugins: { "react-hooks": reactHooks },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "warn",
      "@typescript-eslint/consistent-type-imports": "error",
    },
  },
  {
    files: ["scripts/**/*.mjs", "eslint.config.js"],
    languageOptions: {
      globals: globals.node,
    },
  },
  {
    files: ["src/engine/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [TESTBED_IMPORT] }],
    },
  },
  {
    files: ["src/testbed/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [ENGINE_IMPORT] }],
    },
  },
);
