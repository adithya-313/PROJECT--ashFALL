// File: ui/src/routes.ts
// Purpose: The single list of console routes. The router, the command menu and the end-to-end tests all read this
// list, so a route can never exist in one place and be missing from another.

/** Which API family a page reads. "none" marks a page whose endpoint is not built yet. */
export type ApiSection = "engine" | "testbed" | "none";

/** One page of the console. */
export interface AppRoute {
  /** Stable identifier used by the command menu and by tests. */
  readonly id: string;
  /** The react-router path, with ":accountId", ":caseId", ":paymentId" or ":traceId" where a value comes from the URL. */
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
    id: "engine-payment",
    path: "/engine/payments/:paymentId",
    label: "Investigate",
    description: "One payment: who it connects, what moved the score and what would change it.",
    keywords: ["investigate", "payment", "explain", "engine"],
    api: "engine",
  },
  {
    id: "engine-inside-model",
    path: "/engine/payments/:paymentId/model",
    label: "Inside the model",
    description: "One payment: how every tree of the model voted, and why.",
    keywords: ["model", "trees", "votes", "payment", "engine"],
    api: "engine",
  },
  {
    id: "engine-cases",
    path: "/engine/cases",
    label: "Cases",
    description: "Accounts waiting for a person, the most harmful wait first.",
    keywords: ["cases", "queue", "analyst", "review", "engine"],
    api: "engine",
  },
  {
    id: "engine-case",
    path: "/engine/cases/:caseId",
    label: "Case",
    description: "One account under review, its evidence and the verdict.",
    keywords: ["case", "verdict", "decide", "engine"],
    api: "engine",
  },
  {
    id: "engine-traces",
    path: "/engine/traces",
    label: "Traces",
    description: "Where stolen money went after each complaint, and what tracing is worth.",
    keywords: ["traces", "money", "follow", "holds", "recovery", "engine"],
    api: "engine",
  },
  {
    id: "engine-trace",
    path: "/engine/traces/:traceId",
    label: "Trace",
    description: "One complaint's money, account by account, under both allocation rules.",
    keywords: ["trace", "graph", "fifo", "proportional", "lien", "engine"],
    api: "engine",
  },
  {
    id: "engine-account",
    path: "/engine/accounts/:accountId",
    label: "Account",
    description: "One account: the risk of its payments, and the risk of the account itself.",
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
    id: "engine-shadow-log",
    path: "/engine/shadow-log",
    label: "Shadow log",
    description: "Every decision next to what the bank has learned since.",
    keywords: ["shadow", "log", "outcomes", "labels", "engine"],
    api: "engine",
  },
  {
    id: "engine-ops",
    path: "/engine/ops",
    label: "Ops",
    description: "What the whole plant can carry, and what happens beyond that.",
    keywords: ["ops", "load", "latency", "overload", "capacity", "engine"],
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
