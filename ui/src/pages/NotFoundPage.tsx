// File: ui/src/pages/NotFoundPage.tsx
// Purpose: Answers an unknown path with one clear sentence and a way back to the live feed.

import { Link } from "react-router";

import { PageHeading } from "@/components/PageHeading";

/** The page for a path that is not in routes.ts. */
export function NotFoundPage() {
  return (
    <article>
      <PageHeading title="Page not found" description="That path is not part of the console." />
      <Link
        to="/engine/live"
        className="inline-flex h-11 items-center rounded-control border border-line bg-surface px-4 text-sm text-ink"
      >
        Back to live decisions
      </Link>
    </article>
  );
}
