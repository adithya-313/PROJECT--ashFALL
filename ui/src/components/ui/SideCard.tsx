// File: ui/src/components/ui/SideCard.tsx
// Purpose: The glass card beside a page that explains one selected thing. The whole card scrolls; once the top has
// scrolled away it shrinks to one line that stays in view with the tabs under it. It closes by its button, by
// Escape, or by dragging its header (sideways on a desktop, down on a phone). The rules are in lib/sidecard.ts; all
// content comes from the caller.

import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent, ReactNode } from "react";

import { X } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";

import { dragCloses, dragOffset, keyCloses, SHEET_MAX_WIDTH } from "@/lib/sidecard";

/** One tab of the card. */
export interface SideCardTab {
  /** Stable identifier. */
  readonly id: string;
  /** The word on the tab. */
  readonly label: string;
}

/** Props of the side card. */
interface SideCardProps {
  /** The accessible name of the card. */
  readonly label: string;
  /** The full header, which can be dragged to close the card. */
  readonly header: ReactNode;
  /** The one-line header shown after the full one has scrolled away. */
  readonly compactHeader: ReactNode;
  /** Content between the header and the tabs. */
  readonly summary: ReactNode;
  /** The tabs, in order. */
  readonly tabs: readonly SideCardTab[];
  /** The open tab's id. */
  readonly activeTab: string;
  /** Called with the chosen tab's id. */
  readonly onTabChange: (id: string) => void;
  /** Called when the reader closes the card. */
  readonly onClose: () => void;
  /** The open tab's content. */
  readonly children: ReactNode;
}

/** A closable, draggable detail card. */
export function SideCard({
  label,
  header,
  compactHeader,
  summary,
  tabs,
  activeTab,
  onTabChange,
  onClose,
  children,
}: SideCardProps) {
  const [compact, setCompact] = useState(false);
  const [offset, setOffset] = useState(0);
  const [sheet, setSheet] = useState(() => window.innerWidth <= SHEET_MAX_WIDTH);
  const dragStart = useRef<{ x: number; y: number } | null>(null);
  const headerRef = useRef<HTMLDivElement>(null);
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    function handleResize(): void {
      setSheet(window.innerWidth <= SHEET_MAX_WIDTH);
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (keyCloses(event.key, event.defaultPrevented)) {
        onClose();
      }
    }
    window.addEventListener("resize", handleResize);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("resize", handleResize);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [onClose]);

  function startDrag(event: ReactPointerEvent<HTMLDivElement>): void {
    // A press on a link or button inside the header is a click, not a drag.
    if ((event.target as HTMLElement).closest("a, button") !== null) {
      return;
    }
    dragStart.current = { x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: ReactPointerEvent): void {
    const start = dragStart.current;
    if (start !== null) {
      setOffset(dragOffset(event.clientX - start.x, event.clientY - start.y, sheet));
    }
  }

  function endDrag(): void {
    if (dragStart.current === null) {
      return;
    }
    dragStart.current = null;
    if (dragCloses(offset)) {
      onClose();
    } else {
      setOffset(0);
    }
  }

  const closeButton = (
    <button type="button" aria-label="Close panel" onClick={onClose} className="ctl w-11 shrink-0 px-0">
      <X aria-hidden="true" className="h-4 w-4" />
    </button>
  );

  return (
    <motion.aside
      aria-label={label}
      data-testid="side-card"
      className={
        sheet
          ? "glass fixed inset-x-2.5 bottom-2.5 z-30 mx-auto h-[min(640px,76vh)] max-w-[620px] overflow-y-auto rounded-sheet"
          : "glass sticky top-[128px] h-[calc(100vh-146px)] min-h-[520px] overflow-y-auto rounded-sheet"
      }
      onScroll={(event) => setCompact(event.currentTarget.scrollTop > (headerRef.current?.offsetHeight ?? 0))}
      initial={reducedMotion === true ? false : { opacity: 0, x: sheet ? 0 : 40, y: sheet ? 40 : 0 }}
      animate={{ opacity: 1, x: sheet ? 0 : offset, y: sheet ? offset : 0 }}
      transition={reducedMotion === true || offset > 0 ? { duration: 0 } : { duration: 0.3 }}
    >
      {/* Zero height, so showing it never moves the content under the reader. */}
      <div className="sticky top-0 z-20 h-0">
        {compact ? (
          <div className="flex h-14 items-center justify-between gap-3 bg-raised px-3">
            <div className="min-w-0 truncate text-sm">{compactHeader}</div>
            {closeButton}
          </div>
        ) : null}
      </div>

      <div
        ref={headerRef}
        className="flex cursor-grab touch-none select-none items-start justify-between gap-3 px-4 pb-3 pt-4"
        onPointerDown={startDrag}
        onPointerMove={moveDrag}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        <div className="min-w-0 flex-1">{header}</div>
        {closeButton}
      </div>

      <div className="px-4 pb-3">{summary}</div>

      <div className={`sticky z-10 px-3 pb-2 ${compact ? "top-14 bg-raised" : "top-0"}`}>
        <div role="tablist" aria-label={`${label} details`} className="seg flex">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={tab.id === activeTab}
              onClick={() => onTabChange(tab.id)}
              className="seg-item flex-1 px-2"
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div role="tabpanel" className="min-h-full border-t border-ink/10 bg-ground/85 px-4 py-4">
        {children}
      </div>
    </motion.aside>
  );
}
