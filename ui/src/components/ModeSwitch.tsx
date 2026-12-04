// File: ui/src/components/ModeSwitch.tsx
// Purpose: Switches between the two halves of the console. They are ordinary links, so they work with the keyboard
// and the browser's back button, and aria-current tells a screen reader which half is open.

import { Link, useLocation } from "react-router";

/** The Engine/Testbed switch shown in the shell header. */
export function ModeSwitch() {
  const location = useLocation();
  const engineActive = location.pathname.startsWith("/engine");

  const baseClass =
    "flex h-11 items-center rounded-control px-3 text-sm font-medium transition-colors";
  const activeClass = "bg-raised text-ink";
  const idleClass = "text-muted hover:text-ink";

  return (
    <nav aria-label="Console mode" className="flex items-center gap-1 rounded-panel border border-line bg-panel p-1">
      <Link
        to="/engine/live"
        aria-current={engineActive ? "page" : undefined}
        className={`${baseClass} ${engineActive ? activeClass : idleClass}`}
      >
        Engine
      </Link>
      <Link
        to="/testbed/experiment"
        aria-current={engineActive ? undefined : "page"}
        className={`${baseClass} ${engineActive ? idleClass : activeClass}`}
      >
        Testbed
      </Link>
    </nav>
  );
}
