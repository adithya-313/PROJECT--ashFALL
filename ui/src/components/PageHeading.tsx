// File: ui/src/components/PageHeading.tsx
// Purpose: The one heading block every page uses: a title, one sentence of context and, when given, a small
// monospace identifier line (for example the account id).

import type { ReactNode } from "react";

/** Props of the heading block. */
interface PageHeadingProps {
  /** The page title. */
  readonly title: string;
  /** One sentence describing the page. */
  readonly description: string;
  /** Optional extra line, drawn in monospace. */
  readonly detail?: ReactNode;
}

/** A page title block. */
export function PageHeading({ title, description, detail }: PageHeadingProps) {
  return (
    <section className="mb-6">
      <h1 className="font-display text-2xl font-semibold tracking-tight text-ink">{title}</h1>
      <p className="mt-1 max-w-[70ch] text-sm text-muted">{description}</p>
      {detail === undefined ? null : <p className="mt-2 font-mono text-xs text-label">{detail}</p>}
    </section>
  );
}
