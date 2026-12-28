// File: ui/src/components/SectionNav.tsx
// Purpose: The section tabs inside the top bar on every page. It lists the pages of the half the reader is in
// (Engine or Testbed), marks the active one with aria-current="page", and shows a breadcrumb on the account page.

import { useEffect, useRef } from "react";

import { Link, useLocation } from "react-router";

import { useBank } from "@/context/BankContext";

interface Tab {
  readonly label: string;
  readonly to: string;
  /** The start of a path that has no tab of its own but belongs to this one. */
  readonly alsoFor?: string;
}

const ENGINE_TABS: readonly Tab[] = [
  { label: "Live decisions", to: "/engine/live", alsoFor: "/engine/payments/" },
  { label: "Cases", to: "/engine/cases" },
  { label: "Traces", to: "/engine/traces" },
  { label: "Actions", to: "/engine/actions" },
  { label: "Approvals", to: "/engine/approvals" },
  { label: "Shadow log", to: "/engine/shadow-log" },
  { label: "Model", to: "/engine/model" },
  { label: "Ops", to: "/engine/ops" },
];

const TESTBED_TABS: readonly Tab[] = [
  { label: "Experiment", to: "/testbed/experiment" },
  { label: "Past runs", to: "/testbed/past-runs" },
];

/** The shared section tabs. The Proof page has no tab by the owner's decision; its route still works. */
export function SectionNav() {
  const location = useLocation();
  const { bank } = useBank();
  const pathname = location.pathname;
  const strip = useRef<HTMLDivElement>(null);

  // On a phone the tabs are wider than the screen; the active one must not stay hidden past the edge.
  useEffect(() => {
    strip.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [pathname]);

  if (pathname.startsWith("/engine/accounts/")) {
    const accountId = decodeURIComponent(pathname.split("/").pop() ?? "");
    return (
      <nav aria-label="Breadcrumb">
        <div className="py-3 text-sm text-muted">
          <Link to="/engine/live" className="hover:text-ink">
            Engine
          </Link>
          <span className="mx-2">/</span>
          <span>{bank}</span>
          <span className="mx-2">/</span>
          <span>accounts</span>
          <span className="mx-2">/</span>
          <span className="text-ink">{accountId}</span>
        </div>
      </nav>
    );
  }

  let tabs: readonly Tab[] | null = null;
  if (pathname.startsWith("/engine")) {
    tabs = ENGINE_TABS;
  } else if (pathname.startsWith("/testbed")) {
    tabs = TESTBED_TABS;
  }

  if (tabs === null) {
    return null;
  }

  return (
    <nav aria-label="Section">
      <div ref={strip} className="mt-1 flex gap-1 overflow-x-auto">
        {tabs.map((tab) => {
          const active =
            pathname === tab.to ||
            pathname.startsWith(`${tab.to}/`) ||
            (tab.alsoFor !== undefined && pathname.startsWith(tab.alsoFor));
          return (
            <Link
              key={tab.to}
              to={tab.to}
              aria-current={active ? "page" : undefined}
              className={`flex min-h-11 shrink-0 items-center border-b-2 px-3 text-sm ${
                active ? "border-ink font-medium text-ink" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {tab.label}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}