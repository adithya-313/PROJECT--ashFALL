// File: ui/src/trace/TraceStatus.tsx
// Purpose: A trace's state as colour, shape and word together. The value is the API's "status" field.

import { Check, Clock, TriangleAlert } from "lucide-react";

import type { TraceDetailResponse } from "@/api/engine/traces";
import { TRACE_STATUS } from "@/lib/trace";

/** The mark for one state. */
export function TraceStatus({ status }: { readonly status: TraceDetailResponse["status"] }) {
  const { word, chip } = TRACE_STATUS[status];
  const Shape = status === "complete" ? Check : status === "running" ? Clock : TriangleAlert;
  return (
    <span className={`chip ${chip}`} data-testid="trace-status">
      <Shape aria-hidden="true" className="h-3.5 w-3.5" />
      {word}
    </span>
  );
}
