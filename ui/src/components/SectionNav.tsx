// File: ui/src/components/SectionNav.tsx
// Purpose: The section bar shown under the header on every page. It lists the pages of the half the reader is in
// (Engine or Testbed), marks the active one with aria-current="page", and shows a breadcrumb on the account page.

import { Link, useLocation } from "react-router";

import { useBank } from "@/context/BankContext";

interface Tab {
  readonly label: string;
  readonly to: string;
}

const ENGINE_TABS: readonly Tab[] = [
  { label: "Live decisions", to: "/engine/live" },
  { label: "Actions", to: "/engine/actions" },
  { label: "Approvals", to: "/engine/approvals" },
  { label: "Model", to: "/engine/model" },
];

const TESTBED_TABS: readonly Tab[] = [
  { label: "Experiment", to: "/testbed/experiment" },
  { label: "Past runs", to: "/testbed/past-runs" },
  { label: "Proof", to: "/testbed/proof" },
];

/** The shared section bar. */
export function SectionNav() {
  const location = useLocation();
  const { bank } = useBank();
  const pathname = location.pathname;

  if (pathname.startsWith("/engine/accounts/")) {
    const accountId = decodeURIComponent(pathname.split("/").pop() ?? "");
    return (
      <nav aria-label="Breadcrumb" className="border-b border-line bg-ground">
        <div className="mx-auto max-w-[1200px] px-6 py-2 text-sm text-muted">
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
    <nav aria-label="Section" className="border-b border-line bg-ground">
      <div className="mx-auto flex max-w-[1200px] gap-1 px-6 py-2">
        {tabs.map((tab) => {
          const active = pathname === tab.to || pathname.startsWith(`${tab.to}/`);
          return (
            <Link
              key={tab.to}
              to={tab.to}
              aria-current={active ? "page" : undefined}
              className={`rounded-control px-3 py-1.5 text-sm font-medium transition-colors ${
                active ? "bg-raised text-ink" : "text-muted hover:text-ink"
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