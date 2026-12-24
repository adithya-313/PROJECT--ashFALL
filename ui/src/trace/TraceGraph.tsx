// File: ui/src/trace/TraceGraph.tsx
// Purpose: The picture of one trace, drawn with React Flow: where the stolen money came from, the accounts of this bank
// it reached, and where it left. Colour, shape and word always go together: ember for money that is held, blue for a
// genuine shop, amber for a hold that failed or needs an approval, and a dashed grey box for cash that is gone.

import "@xyflow/react/dist/base.css";

import { useEffect, useMemo, useState } from "react";

import { BaseEdge, Controls, EdgeLabelRenderer, getBezierPath, Handle, Position, ReactFlow } from "@xyflow/react";
import type { Edge, EdgeProps, Node, NodeProps, ReactFlowInstance } from "@xyflow/react";
import { Ban, Banknote, Check, CircleDashed, Pause, Store, TriangleAlert, Undo2 } from "lucide-react";
import type { LucideIcon } from "lucide-react";

import { amountOf, BOX_HEIGHT, BOX_WIDTH, shortRupees } from "@/lib/trace";
import type { Rule, TraceArrow, TraceBox, TracePicture } from "@/lib/trace";

// React Flow switches the mouse off for boxes that cannot be dragged or selected. The boxes and the amounts are plain
// buttons here, so each switches it on again with pointer-events-auto.

/** Above this many arrows the dashes stand still: moving hundreds of them helps nobody and slows the page down. */
const MOST_MOVING = 60;
/** Up to this many boxes are seen without moving the picture. */
const MOST_AT_A_GLANCE = 16;

// A type and not an interface, because React Flow accepts only data that is open to further keys.
type Shared = {
  readonly rule: Rule;
  readonly picked: string | null;
  readonly onPick: (id: string) => void;
};
type BoxNode = Node<Shared & { readonly box: TraceBox }, "box">;
type FrameNode = Node<{ readonly title: string }, "frame">;
type MoneyEdge = Edge<Shared & { readonly arrow: TraceArrow; readonly held: boolean; readonly moving: boolean; readonly floor: number }, "money">;

/** The look and the words of one box. */
interface Face {
  readonly title: string;
  readonly mono: boolean;
  readonly line: string;
  readonly mark: string;
  readonly chip: string;
  readonly border: string;
  readonly Shape: LucideIcon | null;
}

function faceOf(box: TraceBox, rule: Rule): Face {
  if (box.kind === "source") {
    return { title: box.title, mono: true, line: box.note, mark: "", chip: "", border: "border-label", Shape: null };
  }
  if (box.kind === "account") {
    const present = amountOf(box.account.present, rule);
    const held = box.proposal?.held_paise ?? 0;
    const waiting = box.proposal?.action_status === "pending_approval";
    const base = {
      title: box.account.account_id,
      mono: true,
      line: present > 0 ? `${shortRupees(present)} still here` : "Nothing left here",
    };
    if (held > 0) {
      return { ...base, mark: `Held ${shortRupees(held)}`, chip: "chip-hold", border: "border-ember", Shape: Pause };
    }
    if (waiting) {
      return { ...base, mark: "Needs approval", chip: "chip-warn", border: "border-amber", Shape: TriangleAlert };
    }
    return present > 0
      ? { ...base, mark: "Not held", chip: "chip-warn", border: "border-amber", Shape: TriangleAlert }
      : { ...base, mark: "", chip: "", border: "border-line", Shape: null };
  }
  if (box.stop === "shop") {
    return { title: "Genuine shop", mono: false, line: "The trace stops here", mark: "Left alone", chip: "chip-allow", border: "border-blue", Shape: Check };
  }
  if (box.stop === "cash_out") {
    return { title: "Cash withdrawal", mono: false, line: "Left the banks", mark: "Not recoverable", chip: "chip-unscored", border: "border-dashed border-label", Shape: Ban };
  }
  if (box.stop === "refunded") {
    return { title: "Back with the victim", mono: false, line: "The trace stops here", mark: "Refunded", chip: "chip-allow", border: "border-blue", Shape: Undo2 };
  }
  if (box.stop === "not_followed") {
    return { title: "Not followed further", mono: false, line: "A limit was reached", mark: "Limit", chip: "chip-warn", border: "border-amber", Shape: CircleDashed };
  }
  const title = box.bankId ?? "Another bank";
  // Several payments can go to the same bank and be answered differently; the panel then lists each one.
  const answers = new Set(box.holds.map((hold) => hold.status));
  if (answers.size > 1) {
    return { title, mono: true, line: `${box.holds.length} hold requests`, mark: "Different answers", chip: "chip-warn", border: "border-amber", Shape: TriangleAlert };
  }
  const [hold] = box.holds;
  if (hold === undefined) {
    return { title, mono: true, line: "Left this bank", mark: "No hold asked", chip: "chip-unscored", border: "border-label", Shape: null };
  }
  if (hold.status === "applied") {
    const only = box.holds.length === 1;
    return { title, mono: true, line: "Continues at this bank", mark: only ? `Held ${shortRupees(hold.held_paise ?? 0)}` : `${box.holds.length} holds`, chip: "chip-hold", border: "border-ember", Shape: Pause };
  }
  const words = { requested: "Waiting", too_late: "Too late", missed: "Not held" } as const;
  return {
    title,
    mono: true,
    line: "Continues at this bank",
    mark: words[hold.status],
    chip: hold.status === "requested" ? "chip-unscored" : "chip-warn",
    border: hold.status === "requested" ? "border-label" : "border-amber",
    Shape: hold.status === "requested" ? CircleDashed : TriangleAlert,
  };
}

function Box({ data }: NodeProps<BoxNode>) {
  const face = faceOf(data.box, data.rule);
  const Icon = data.box.kind === "stop" ? { shop: Store, cash_out: Banknote }[data.box.stop as string] : undefined;
  const picked = data.picked === data.box.id;
  return (
    <>
      <Handle type="target" position={Position.Left} className="trace-port" isConnectable={false} />
      <button
        type="button"
        aria-pressed={picked}
        data-testid="trace-box"
        data-kind={data.box.kind === "stop" ? data.box.stop : data.box.kind}
        className={`nopan pointer-events-auto flex cursor-pointer flex-col justify-center rounded-[14px] border px-3.5 text-left hover:bg-raised ${face.border} ${
          picked ? "bg-raised outline-2 outline-offset-2 outline-ink" : "bg-panel"
        }`}
        style={{ width: BOX_WIDTH, height: BOX_HEIGHT }}
        onClick={() => data.onPick(data.box.id)}
      >
        <span className={`flex w-full items-center gap-2 text-sm text-ink ${face.mono ? "font-mono" : "font-medium"}`}>
          {Icon === undefined ? null : <Icon aria-hidden="true" className="h-4 w-4 shrink-0" />}
          <span className="truncate" title={face.title}>
            {face.title}
          </span>
        </span>
        <span className="text-small text-muted">{face.line}</span>
        {face.mark === "" ? null : (
          <span className={`chip ${face.chip}`}>
            {face.Shape === null ? null : <face.Shape aria-hidden="true" className="h-3.5 w-3.5" />}
            {face.mark}
          </span>
        )}
      </button>
      <Handle type="source" position={Position.Right} className="trace-port" isConnectable={false} />
    </>
  );
}

function Frame({ data }: NodeProps<FrameNode>) {
  return (
    <div className="h-full w-full rounded-panel border border-line bg-ink/[0.02] px-4 py-2.5 text-small text-label">{data.title}</div>
  );
}

function Money(props: EdgeProps<MoneyEdge>) {
  const { data, id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, markerEnd } = props;
  if (data === undefined) {
    return null;
  }
  // Money that goes back to an earlier account would run behind the boxes, so it takes the way below all of them.
  const { floor } = data;
  const [path, labelX, labelY] =
    targetX <= sourceX
      ? [
          `M${sourceX} ${sourceY}C${sourceX + 50} ${sourceY} ${sourceX + 50} ${floor} ${sourceX} ${floor}L${targetX} ${floor}C${targetX - 50} ${floor} ${targetX - 50} ${targetY} ${targetX} ${targetY}`,
          (sourceX + targetX) / 2,
          floor,
        ]
      : getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition });
  const { hops } = data.arrow;
  const one = hops.length === 1 ? amountOf(hops[0].traced, data.rule) : null;
  const picked = data.picked === id;
  return (
    <>
      <BaseEdge
        id={id}
        path={path}
        markerEnd={markerEnd}
        className={data.moving ? "trace-money" : undefined}
        style={{
          stroke: data.held ? "var(--color-ember)" : "var(--color-label)",
          strokeWidth: picked ? 3 : 1.8,
          strokeDasharray: "7 6",
          opacity: one === 0 ? 0.35 : 1,
        }}
      />
      <EdgeLabelRenderer>
        <button
          type="button"
          aria-pressed={picked}
          data-testid="trace-arrow"
          data-ref={hops.length === 1 ? hops[0].ref : ""}
          className={`nodrag nopan pointer-events-auto absolute cursor-pointer rounded-md px-1.5 py-1 font-mono text-small hover:bg-raised hover:text-ink ${
            picked ? "bg-raised text-ink outline-2 outline-ink" : "bg-panel text-muted"
          }`}
          style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
          onClick={() => data.onPick(id)}
        >
          {one === null ? `${hops.length} payments` : shortRupees(one)}
        </button>
      </EdgeLabelRenderer>
    </>
  );
}

const NODE_TYPES = { box: Box, frame: Frame };
const EDGE_TYPES = { money: Money };

type TraceGraphProps = Shared & {
  readonly picture: TracePicture;
  readonly bank: string;
  /** The box to move to, or null to leave the view as it is. */
  readonly centre: string | null;
};

/** The picture. It can be dragged and zoomed with its buttons; the page keeps the mouse wheel. */
export function TraceGraph({ picture, bank, rule, picked, onPick, centre }: TraceGraphProps) {
  const [flow, setFlow] = useState<ReactFlowInstance<BoxNode | FrameNode, MoneyEdge> | null>(null);
  useEffect(() => {
    const box = picture.boxes.find((item) => item.id === centre);
    // A small picture is already visible as a whole.
    if (flow !== null && box !== undefined && picture.boxes.length > MOST_AT_A_GLANCE) {
      void flow.setCenter(box.x + BOX_WIDTH / 2, box.y + BOX_HEIGHT / 2, { zoom: 1, duration: 300 });
    }
  }, [flow, centre, picture]);
  const nodes = useMemo<(BoxNode | FrameNode)[]>(() => {
    const boxes: BoxNode[] = picture.boxes.map((box) => ({
      id: box.id,
      type: "box",
      position: { x: box.x, y: box.y },
      data: { box, rule, picked, onPick },
      focusable: false,
      zIndex: 1,
    }));
    if (picture.frame === null) {
      return boxes;
    }
    const { x, y, width, height } = picture.frame;
    const frame: FrameNode = {
      id: "frame",
      type: "frame",
      position: { x, y },
      style: { width, height },
      data: { title: `This bank, ${bank}` },
      focusable: false,
      selectable: false,
      zIndex: -1,
    };
    return [frame, ...boxes];
  }, [picture, rule, picked, onPick, bank]);
  const edges = useMemo<MoneyEdge[]>(() => {
    const held = new Set(
      picture.boxes.filter((box) => faceOf(box, rule).chip === "chip-hold").map((box) => box.id),
    );
    const moving = picture.arrows.length <= MOST_MOVING;
    return picture.arrows.map((arrow) => ({
      id: arrow.id,
      type: "money",
      source: arrow.from,
      target: arrow.to,
      focusable: false,
      markerEnd: { type: "arrowclosed" as const, color: held.has(arrow.to) ? "#ff6a2b" : "#8d96a4", width: 16, height: 16 },
      data: { arrow, held: held.has(arrow.to), moving, floor: picture.floor, rule, picked, onPick },
    })) as MoneyEdge[];
  }, [picture, rule, picked, onPick]);

  return (
    <div className="w-full" style={{ height: Math.min(Math.max(picture.height + 60, 380), 640) }} data-testid="trace-graph" data-boxes={picture.boxes.length} data-arrows={picture.arrows.length}>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        edgeTypes={EDGE_TYPES}
        fitView
        fitViewOptions={{ padding: "14px", minZoom: 0.8, maxZoom: 1 }}
        onInit={setFlow}
        minZoom={0.1}
        maxZoom={1.6}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        zoomOnScroll={false}
        zoomOnDoubleClick={false}
        preventScrolling={false}
        onlyRenderVisibleElements={picture.boxes.length > 80}
        aria-label="Where the money went"
      >
        <Controls showInteractive={false} position="bottom-left" />
      </ReactFlow>
    </div>
  );
}
