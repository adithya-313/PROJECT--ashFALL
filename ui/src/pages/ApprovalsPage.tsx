// File: ui/src/pages/ApprovalsPage.tsx
// Purpose: The approvals screen: open approval tasks (GET /approvals) with Approve and Reject still disabled, and
// beside them the active liens by complaint and a released shop lien (GET /actions by status). Liens show even when
// no task is open. If any read fails the whole page is unavailable.

import { Link } from "react-router";

import { fetchActions, fetchApprovals } from "@/api/engine/client";
import type { ActionListResponse, ApprovalListResponse } from "@/api/engine/client";
import { LienPanel } from "@/approvals/LienPanel";
import { ActionStatus } from "@/components/ActionStatus";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel, groupLiensByDecision } from "@/lib/actions";
import { formatIstDateTime, formatRupees } from "@/lib/format";

const DESCRIPTION = "Severe actions never run on their own. They wait here until a person decides.";

type Task = ApprovalListResponse["items"][number];

/** An active row that holds money for one complaint. */
function holdsForComplaint(row: ActionListResponse["items"][number]): boolean {
  return row.status === "active" && row.complaint_id !== null;
}

/** One harm with a bar whose length compares it to the larger of the two; the figure itself is the API's. */
function HarmBar({
  label,
  paise,
  largest,
  chosen,
  testId,
}: {
  readonly label: string;
  readonly paise: number | null;
  readonly largest: number;
  readonly chosen: boolean;
  readonly testId: string;
}) {
  const width = paise === null || largest <= 0 ? 0 : Math.max(1, (paise / largest) * 100);
  return (
    <div className="grid grid-cols-[minmax(0,11rem)_1fr_auto] items-center gap-3 py-1 text-sm">
      <span className="text-muted">{label}</span>
      <span className="h-3">
        <span className={`block h-3 rounded-sm ${chosen ? "bg-ember" : "bg-label"}`} style={{ width: `${width}%` }} />
      </span>
      <span
        className={`font-mono ${chosen ? "text-ember-text" : "text-ink"}`}
        data-testid={testId}
        data-value={paise ?? undefined}
      >
        {paise === null ? "—" : formatRupees(paise)}
      </span>
    </div>
  );
}

/** One open approval task. */
function TaskCard({ bank, task }: { readonly bank: string; readonly task: Task }) {
  const { action } = task;
  const largest = Math.max(action.expected_harm_paise, task.next_best_expected_harm_paise ?? 0);
  return (
    <article className="box p-5" data-testid="approval-item">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="font-display text-section text-ink">{actionLabel(action.action)}</h2>
        <ActionStatus status={action.status} />
        <span className="ml-auto font-mono text-sm text-muted">task {task.task_id}</span>
      </div>
      <p className="mt-1 text-sm text-muted">
        <Link className="font-mono underline" to={`/engine/accounts/${encodeURIComponent(action.account_id)}?bank=${bank}`}>
          {action.account_id}
        </Link>
        , waiting since {formatIstDateTime(task.created_at)}
      </p>
      <dl className="my-3 flex flex-wrap gap-8">
        <div>
          <dt className="text-small text-muted">Mule probability</dt>
          <dd className="font-mono text-lg text-ink">{(task.mule_probability * 100).toFixed(1)}%</dd>
        </div>
        <div>
          <dt className="text-small text-muted">Complaints</dt>
          <dd className="font-mono text-lg text-ink">{task.complaint_count}</dd>
        </div>
        <div>
          <dt className="text-small text-muted">Protects</dt>
          <dd className="font-mono text-lg text-ink">{formatRupees(action.amount_paise)}</dd>
        </div>
      </dl>
      <HarmBar label="This action" paise={action.expected_harm_paise} largest={largest} chosen testId="task-expected-harm" />
      <HarmBar
        label={task.next_best_action === null ? "No other allowed option" : `Next best: ${actionLabel(task.next_best_action)}`}
        paise={task.next_best_expected_harm_paise}
        largest={largest}
        chosen={false}
        testId="next-best-harm"
      />
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Link className="ctl" to={`/engine/actions?bank=${bank}&action=${action.action_id}`}>
          See the calculation
        </Link>
        <p className="mr-auto text-small text-muted">Expected harm, lower is better. Approving arrives in a later version.</p>
        <button type="button" disabled className="ctl opacity-50">
          Reject
        </button>
        <button type="button" disabled className="ctl opacity-50">
          Approve
        </button>
      </div>
    </article>
  );
}

/** The approvals page. */
export function ApprovalsPage() {
  const { bank } = useBank();
  return <Approvals key={bank} bank={bank} />;
}

interface Loaded {
  readonly tasks: ApprovalListResponse["items"];
  readonly active: ActionListResponse["items"];
  readonly released: ActionListResponse["items"];
}

function Approvals({ bank }: { readonly bank: string }) {
  const state = useEndpoint<Loaded>({
    key: `approvals:${bank}`,
    load: async (signal) => {
      const [approvals, active, released] = await Promise.all([
        fetchApprovals(bank, signal),
        fetchActions(bank, { status: "active", limit: 200 }, signal),
        fetchActions(bank, { status: "released", limit: 200 }, signal),
      ]);
      return { tasks: approvals.items, active: active.items, released: released.items };
    },
    isEmpty: (data) => data.tasks.length === 0 && !data.active.some(holdsForComplaint),
  });

  if (state.kind !== "ready") {
    return (
      <article>
        <PageHeading title="Approvals" description={DESCRIPTION} />
        {state.kind === "loading" ? <Loading label="approvals" /> : null}
        {state.kind === "empty" ? (
          <Empty title="Nothing to approve" message="This bank has no open approval tasks or active liens." />
        ) : null}
        {state.kind === "unavailable" ? <Unavailable /> : null}
      </article>
    );
  }

  const { tasks, active, released } = state.data;
  // Decisions that hold money for several complaints come first, as they are the ones that stack.
  const groups = groupLiensByDecision(active.filter(holdsForComplaint));
  const ordered = [...groups.filter((group) => group.items.length > 1), ...groups.filter((group) => group.items.length === 1)];
  const releasedShop = released.find((row) => row.status === "released" && row.account_type === "shop");

  return (
    <article>
      <PageHeading title="Approvals" description={DESCRIPTION} />
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_460px]">
        <section className="space-y-4" data-testid="approval-list">
          {tasks.map((task) => (
            <TaskCard key={task.task_id} bank={bank} task={task} />
          ))}
          {tasks.length === 0 ? <Empty title="No open approvals" message="This bank has no pending approval tasks." /> : null}
        </section>

        <section className="box p-4" data-testid="liens-panel">
          {ordered.length === 0 ? (
            <p className="text-sm text-muted">No active liens.</p>
          ) : (
            <LienPanel bank={bank} groups={ordered} />
          )}
          {releasedShop === undefined ? null : (
            <section className="mt-4 rounded-panel border border-line bg-raised p-3" data-testid="released-shop-card">
              <p className="text-small text-muted">Released shop lien</p>
              <p className="mt-1 break-all font-mono text-sm text-ink">{releasedShop.account_id}</p>
              <p className="font-mono text-small text-muted">{formatRupees(releasedShop.amount_paise)}</p>
            </section>
          )}
        </section>
      </div>
      <div className="hidden" data-testid="ready-count">
        {tasks.length}
      </div>
    </article>
  );
}
