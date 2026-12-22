// File: ui/src/live/MoneyMap.tsx
// Purpose: The money map: one circle per receiver VPA among the decisions in view, each payment to it a mark around
// the circle in its status shape, and a line between payments from the same sender account. All of it is the
// receiver_vpa, sender_account_id and decision fields of /decisions; the layout is a plain grid.

import { clockIst } from "@/lib/liveview";

import { formatAmount } from "./format";
import { statusWord } from "./StatusShape";
import type { LiveDecision } from "./types";

const COLUMNS = 4;
const CELL_WIDTH = 220;
const CELL_HEIGHT = 130;
const RING = 36;
/** The most receivers drawn, so the map stays readable. */
const MAX_RECEIVERS = 24;
/** The most payments drawn around one receiver. */
const MAX_MARKS = 16;

interface MoneyMapProps {
  readonly decisions: readonly LiveDecision[];
  readonly onSelectPayment: (paymentId: string) => void;
}

/** One payment's mark: the same shapes as the time chart. */
function Mark({ decision }: { readonly decision: string }) {
  if (decision === "hold") {
    return <rect x={-6} y={-6} width={12} height={12} className="fill-ember" />;
  }
  if (decision === "warn") {
    return <path d="M0 -6L6 5H-6Z" className="fill-amber" />;
  }
  if (decision === "allow") {
    return <circle r={5} className="fill-blue" />;
  }
  return <rect x={-5} y={-2} width={10} height={4} className="fill-label" />;
}

/** The receivers and who paid them. */
export function MoneyMap({ decisions, onSelectPayment }: MoneyMapProps) {
  const byReceiver = new Map<string, LiveDecision[]>();
  for (const item of decisions) {
    if (item.receiver_vpa != null) {
      byReceiver.set(item.receiver_vpa, [...(byReceiver.get(item.receiver_vpa) ?? []), item]);
    }
  }
  const holds = (items: LiveDecision[]) => items.filter((item) => item.decision === "hold").length;
  const receivers = [...byReceiver.entries()]
    .sort((a, b) => holds(b[1]) - holds(a[1]) || b[1].length - a[1].length)
    .slice(0, MAX_RECEIVERS);

  const marks = receivers.flatMap(([, items], cell) => {
    const drawn = items.slice(0, MAX_MARKS);
    const cx = (cell % COLUMNS) * CELL_WIDTH + CELL_WIDTH / 2;
    const cy = Math.floor(cell / COLUMNS) * CELL_HEIGHT + CELL_HEIGHT / 2 - 8;
    return drawn.map((item, index) => {
      const angle = (index / drawn.length) * Math.PI * 2;
      return { item, x: cx + Math.cos(angle) * RING, y: cy + Math.sin(angle) * RING };
    });
  });
  const lastOfSender = new Map<string, { x: number; y: number }>();
  const links: Array<{ key: string; from: { x: number; y: number }; to: { x: number; y: number } }> = [];
  for (const mark of marks) {
    const sender = (mark.item as LiveDecision & { sender_account_id?: string }).sender_account_id;
    if (sender === undefined) {
      continue;
    }
    const earlier = lastOfSender.get(sender);
    if (earlier !== undefined) {
      links.push({ key: mark.item.payment_id, from: earlier, to: mark });
    }
    lastOfSender.set(sender, mark);
  }
  const height = Math.max(1, Math.ceil(receivers.length / COLUMNS)) * CELL_HEIGHT;

  return (
    <div className="max-h-[400px] overflow-auto px-3" data-testid="money-map">
      <svg viewBox={`0 0 ${COLUMNS * CELL_WIDTH} ${height}`} className="w-full" aria-label="Who is paying whom">
        {links.map((link) => (
          <line
            key={link.key}
            x1={link.from.x}
            y1={link.from.y}
            x2={link.to.x}
            y2={link.to.y}
            className="stroke-ink/25"
          />
        ))}
        {receivers.map(([receiver], cell) => {
          const cx = (cell % COLUMNS) * CELL_WIDTH + CELL_WIDTH / 2;
          const cy = Math.floor(cell / COLUMNS) * CELL_HEIGHT + CELL_HEIGHT / 2 - 8;
          return (
            <g key={receiver}>
              <circle cx={cx} cy={cy} r={RING - 14} className="fill-raised stroke-line" />
              <text x={cx} y={cy + RING + 18} textAnchor="middle" className="fill-muted font-mono text-[11px]">
                {receiver}
              </text>
            </g>
          );
        })}
        {marks.map(({ item, x, y }) => (
          <g
            key={item.payment_id}
            transform={`translate(${x} ${y})`}
            role="button"
            tabIndex={0}
            aria-label={`${statusWord(item.decision)} ${formatAmount(item.amount_paise)} to ${item.receiver_vpa} at ${clockIst(item.event_time)}`}
            className="cursor-pointer"
            onClick={() => onSelectPayment(item.payment_id)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelectPayment(item.payment_id);
              }
            }}
          >
            <circle r={11} fill="transparent" />
            <Mark decision={item.decision} />
          </g>
        ))}
      </svg>
      {receivers.length < byReceiver.size ? (
        <p className="pb-2 text-small text-label">
          Showing {receivers.length} of {byReceiver.size} receivers, those with held payments first.
        </p>
      ) : null}
    </div>
  );
}
