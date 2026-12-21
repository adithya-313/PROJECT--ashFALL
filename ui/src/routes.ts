// File: ui/src/routes.ts
// Purpose: The single list of console routes. The router, the command menu and the end-to-end tests all read this
// list, so a route can never exist in one place and be missing from another.

/** Which API family a page reads. "none" marks a page whose endpoint is not built yet. */
export type ApiSection = "engine" | "testbed" | "none";

/** One page of the console. */
export interface AppRoute {
  /** Stable identifier used by the command menu and by tests. */
  readonly id: string;
  /** The react-router path, with ":accountId" where a value comes from the URL. */
  readonly path: string;
  /** Short human label for navigation and the command menu. */
  readonly label: string;
  /** One sentence describing what the page will show. */
  readonly description: string;
  /** Extra words the command menu searches, beyond the label. */
  readonly keywords: readonly string[];
  /** The API the page reads, used by tests to decide which states it must reach. */
  readonly api: ApiSection;
}

/** Every page in the console, in navigation order. */
export const ROUTES: readonly AppRoute[] = [
  {
    id: "engine-live",
    path: "/engine/live",
    label: "Live decisions",
    description: "The bank's newest decisions as they arrive.",
    keywords: ["decisions", "feed", "stream", "engine"],
    api: "engine",
  },
  {
    id: "engine-account",
    path: "/engine/accounts/:accountId",
    label: "Account",
    description: "Payment risk over time for one account.",
    keywords: ["account", "risk", "history", "engine"],
    api: "engine",
  },
  {
    id: "engine-model",
    path: "/engine/model",
    label: "Model",
    description: "The saved model comparison, calibration and reason codes.",
    keywords: ["model", "calibration", "reasons", "engine"],
    api: "engine",
  },
  {
    id: "engine-actions",
    path: "/engine/actions",
    label: "Actions",
    description: "The bank's action rows, appeals and approval tasks.",
    keywords: ["actions", "appeals", "approvals", "engine"],
    api: "engine",
  },
  {
    id: "engine-approvals",
    path: "/engine/approvals",
    label: "Approvals",
    description: "Open approval tasks and liens by complaint.",
    keywords: ["approvals", "liens", "complaints", "engine"],
    api: "engine",
  },
  {
    id: "testbed-experiment",
    path: "/testbed/experiment",
    label: "Experiment",
    description: "The experiment lab arrives in Part 28u.",
    keywords: ["testbed", "experiment", "lab"],
    api: "none",
  },
  {
    id: "testbed-past-runs",
    path: "/testbed/past-runs",
    label: "Past runs",
    description: "Past runs arrive in Part 28u.",
    keywords: ["testbed", "past", "runs", "history"],
    api: "none",
  },
  {
    id: "testbed-proof",
    path: "/testbed/proof",
    label: "Proof",
    description: "The stored showcase results the Testbed has proved.",
    keywords: ["testbed", "proof", "showcase", "results"],
    api: "testbed",
  },
];

/** The default bank when the URL names none the console knows. */
export const DEFAULT_BANK = "bank_0";
