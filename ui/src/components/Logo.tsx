// File: ui/src/components/Logo.tsx
// Purpose: The console wordmark: three linked accounts with the ember one in the middle, and the name. It is a link
// to the Live decisions page. The drawing is decorative; screen readers get the link's name.

import { Link } from "react-router";

/** The ashFALL wordmark for the shell header. */
export function Logo() {
  return (
    <Link to="/engine/live" aria-label="ashFALL home" className="flex min-h-11 items-center gap-2 rounded-control">
      <svg aria-hidden="true" viewBox="0 0 24 24" className="h-9 w-9 text-ink">
        <path d="M12 3 3.5 21M12 3l8.5 18M12 14 3.5 21M12 14l8.5 7" stroke="currentColor" strokeWidth="1" fill="none" />
        <circle cx="12" cy="3" r="1.8" fill="currentColor" />
        <circle cx="3.5" cy="21" r="1.8" fill="currentColor" />
        <circle cx="20.5" cy="21" r="1.8" fill="currentColor" />
        <circle cx="12" cy="14" r="3" className="fill-ember" />
      </svg>
      <span className="font-display text-[19px] font-semibold tracking-tight text-ink">ashFALL</span>
    </Link>
  );
}
