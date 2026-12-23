// File: ui/src/components/MoneyFlow.tsx
// Purpose: The "who paid whom" picture of the Investigate and Case screens. It reads left to right like a sentence:
// a chain of one to three circles in the middle, payments on both sides, and arrows that show which way the money
// went. Every circle that is a link opens something real. The caller passes only values the API returned.

import { useEffect, useRef } from "react";

import { UserRound } from "lucide-react";
import { Link } from "react-router";

import { StatusIcon } from "@/live/StatusShape";

const WIDTH = 960;
const ROW = 58;
const TOP = 64;
const LEFT_X = 190;
const RIGHT_X = 770;
/** The radius of the subject of the picture, and of the accounts beside it. */
const BIG = 38;
const SMALL = 30;

const LINE: Record<string, string> = {
  allow: "var(--color-blue)",
  warn: "var(--color-amber)",
  hold: "var(--color-ember)",
  unscored: "var(--color-label)",
};

/** One payment beside the chain. */
export interface FlowPayment {
  readonly id: string;
  readonly decision: string;
  /** The amount, already formatted. */
  readonly title: string;
  readonly note: string;
  /** Where the circle leads. */
  readonly to: string;
}

/** The payments of one side. */
export interface FlowSide {
  readonly heading: string;
  /** "in" when the money moves towards the chain. */
  readonly direction: "in" | "out";
  readonly payments: readonly FlowPayment[];
  /** Payments not drawn one by one, and where they are listed. */
  readonly folded: { readonly count: number; readonly to: string } | null;
  /** Said when the side has nothing. */
  readonly none: string;
}

/** One circle of the chain. */
export interface FlowNode {
  readonly title: string;
  readonly note: string;
  /** A decision word for a payment, or null for an account. */
  readonly decision: string | null;
  readonly to: string | null;
}

interface MoneyFlowProps {
  readonly label: string;
  readonly left: FlowSide;
  readonly chain: readonly FlowNode[];
  readonly right: FlowSide;
}

/** Shortens text that would run into its neighbour; the full text stays in the element's title. */
function fit(text: string, most: number): string {
  return text.length <= most ? text : `${text.slice(0, most - 1)}…`;
}

interface SideProps {
  readonly side: FlowSide;
  readonly edge: "left" | "right";
  /** The centre and radius of the chain's circle this side connects to. */
  readonly attachX: number;
  readonly nodeRadius: number;
  readonly middle: number;
}

/** One side: its payments, their lines to the chain and the folded rest. */
function Side({ side, edge, attachX, nodeRadius, middle }: SideProps) {
  const x = edge === "left" ? LEFT_X : RIGHT_X;
  const outward = edge === "left" ? -1 : 1;
  const anchor = edge === "left" ? "end" : "start";
  const count = side.payments.length + (side.folded === null ? 0 : 1);
  const firstY = middle - ((count - 1) * ROW) / 2;
  const nodeEdge = attachX + outward * (nodeRadius + 4);
  const itemEdge = x - outward * 19;
  const bend = (nodeEdge + itemEdge) / 2;

  /** The line between one payment and the chain, with its arrow at the end the money reaches. */
  function line(y: number, decision: string, key: string) {
    const arrowhead = `url(#flow-${decision})`;
    return (
      <path
        key={key}
        d={`M${itemEdge} ${y}C${bend} ${y} ${bend} ${middle} ${nodeEdge} ${middle}`}
        fill="none"
        stroke={LINE[decision] ?? LINE.unscored}
        strokeOpacity={decision === "allow" || decision === "unscored" ? 0.45 : 0.85}
        strokeWidth={1.6}
        markerEnd={side.direction === "in" ? arrowhead : undefined}
        markerStart={side.direction === "out" ? arrowhead : undefined}
      />
    );
  }

  const foldedY = firstY + side.payments.length * ROW;
  return (
    <g>
      <text x={x + outward * 24} y={24} textAnchor={anchor} className="fill-muted text-[13px]">
        {side.heading}
      </text>
      {count === 0 ? (
        <text x={x + outward * 24} y={middle + 4} textAnchor={anchor} className="fill-label text-[13px]">
          {side.none}
        </text>
      ) : null}
      {side.payments.map((payment, index) => line(firstY + index * ROW, payment.decision, payment.id))}
      {side.folded === null ? null : line(foldedY, "unscored", "folded")}
      {side.payments.map((payment, index) => {
        const y = firstY + index * ROW;
        return (
          <Link key={payment.id} to={payment.to} aria-label={`${payment.title}, ${payment.note}`} className="flow-link" data-testid="flow-payment">
            <rect x={edge === "left" ? 0 : x - 22} y={y - 26} width={212} height={52} rx={12} fill="transparent" className="flow-hit" />
            <circle cx={x} cy={y} r={14} className="fill-panel" stroke={LINE[payment.decision] ?? LINE.unscored} strokeWidth={2} />
            <foreignObject x={x - 7} y={y - 7} width={14} height={14}>
              <span className={`chip chip-${payment.decision} block h-3.5 w-3.5`}>
                <StatusIcon decision={payment.decision} />
              </span>
            </foreignObject>
            <text x={x + outward * 24} y={y - 3} textAnchor={anchor} className="fill-ink font-mono text-[14px]">
              {payment.title}
            </text>
            <text x={x + outward * 24} y={y + 15} textAnchor={anchor} className="fill-muted text-[13px]">
              {fit(payment.note, 24)}
            </text>
          </Link>
        );
      })}
      {side.folded === null ? null : (
        <Link to={side.folded.to} aria-label={`${side.folded.count} more payments, open the account`} className="flow-link" data-testid="flow-folded">
          <rect x={edge === "left" ? 0 : x - 22} y={foldedY - 26} width={212} height={52} rx={12} fill="transparent" className="flow-hit" />
          <circle cx={x} cy={foldedY} r={17} className="fill-panel stroke-label" strokeWidth={2} />
          <text x={x} y={foldedY + 5} textAnchor="middle" className="fill-ink text-[13px] font-semibold">
            {side.folded.count}
          </text>
          <text x={x + outward * 26} y={foldedY - 3} textAnchor={anchor} className="fill-ink text-[14px]">
            more payments
          </text>
          <text x={x + outward * 26} y={foldedY + 15} textAnchor={anchor} className="fill-muted text-[13px]">
            See them on the account
          </text>
        </Link>
      )}
    </g>
  );
}

/** One circle of the chain with its two lines of text. */
function ChainNode({ node, x, y, radius }: { readonly node: FlowNode; readonly x: number; readonly y: number; readonly radius: number }) {
  const colour = node.decision === null ? "var(--color-ink)" : (LINE[node.decision] ?? LINE.unscored);
  const body = (
    <>
      <title>{node.title}</title>
      <circle cx={x} cy={y} r={radius} className="fill-panel" stroke={colour} strokeWidth={radius === BIG ? 3 : 2} />
      <foreignObject x={x - 11} y={y - 11} width={22} height={22}>
        {node.decision === null ? (
          <UserRound aria-hidden="true" className="h-5.5 w-5.5 text-ink" />
        ) : (
          <span className={`chip chip-${node.decision}`}>
            <StatusIcon decision={node.decision} className="h-5.5 w-5.5" />
          </span>
        )}
      </foreignObject>
      <text x={x} y={y + radius + 22} textAnchor="middle" className="fill-ink font-mono text-[14px]">
        {fit(node.title, 22)}
      </text>
      <text x={x} y={y + radius + 40} textAnchor="middle" className="fill-muted text-[13px]">
        {fit(node.note, 26)}
      </text>
    </>
  );
  return node.to === null ? (
    <g>{body}</g>
  ) : (
    <Link to={node.to} aria-label={`${node.title}, ${node.note}`} className="flow-link">
      <rect x={x - 82} y={y - radius - 8} width={164} height={radius * 2 + 60} rx={14} fill="transparent" className="flow-hit" />
      {body}
    </Link>
  );
}

/** The picture. On a narrow screen it scrolls sideways inside its box instead of shrinking the text. */
export function MoneyFlow({ label, left, chain, right }: MoneyFlowProps) {
  const rows = Math.max(
    left.payments.length + (left.folded === null ? 0 : 1),
    right.payments.length + (right.folded === null ? 0 : 1),
    3,
  );
  const height = TOP + rows * ROW + 24;
  const middle = TOP + (rows * ROW) / 2 - 12;
  const step = 160;
  const firstX = WIDTH / 2 - ((chain.length - 1) * step) / 2;
  const centres = chain.map((_node, index) => firstX + index * step);
  const radii = chain.map((node) => (node.decision !== null || chain.length === 1 ? BIG : SMALL));

  // A narrow screen shows part of the picture, so it opens on the middle, where the subject is.
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (box.current !== null) {
      box.current.scrollLeft = (box.current.scrollWidth - box.current.clientWidth) / 2;
    }
  }, []);

  return (
    <div ref={box} className="overflow-x-auto" data-testid="money-flow">
      <svg viewBox={`0 0 ${WIDTH} ${height}`} className="w-full min-w-[860px]" role="group" aria-label={label}>
        <defs>
          {Object.entries(LINE).map(([decision, colour]) => (
            <marker
              key={decision}
              id={`flow-${decision}`}
              viewBox="0 0 8 8"
              refX="7"
              refY="4"
              markerWidth="9"
              markerHeight="9"
              markerUnits="userSpaceOnUse"
              orient="auto-start-reverse"
            >
              <path d="M0 0L8 4L0 8z" fill={colour} />
            </marker>
          ))}
        </defs>
        <Side side={left} edge="left" attachX={centres[0] ?? WIDTH / 2} nodeRadius={radii[0] ?? SMALL} middle={middle} />
        <Side side={right} edge="right" attachX={centres[centres.length - 1] ?? WIDTH / 2} nodeRadius={radii[radii.length - 1] ?? SMALL} middle={middle} />
        {centres.slice(1).map((x, index) => {
          const from = (centres[index] ?? 0) + (radii[index] ?? SMALL) + 4;
          const to = x - (radii[index + 1] ?? SMALL) - 4;
          const decision = chain.find((node) => node.decision !== null)?.decision ?? "unscored";
          return (
            <path
              key={x}
              d={`M${from} ${middle}H${to}`}
              stroke={LINE[decision] ?? LINE.unscored}
              strokeWidth={2.6}
              markerEnd={`url(#flow-${decision})`}
            />
          );
        })}
        {chain.map((node, index) => (
          <ChainNode key={`${index}:${node.title}`} node={node} x={centres[index] ?? 0} y={middle} radius={radii[index] ?? SMALL} />
        ))}
      </svg>
    </div>
  );
}
