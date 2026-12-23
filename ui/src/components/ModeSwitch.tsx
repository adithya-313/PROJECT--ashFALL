// File: ui/src/components/ModeSwitch.tsx
// Purpose: Switches between the two halves of the console. They are ordinary links, so they work with the keyboard
// and the browser's back button, and aria-current tells a screen reader which half is open.

import { Link, useLocation } from "react-router";

/** The Engine/Testbed switch shown in the shell header. */
export function ModeSwitch() {
  const location = useLocation();
  const engineActive = location.pathname.startsWith("/engine");

  return (
    <nav aria-label="Console mode" className="seg">
      <Link to="/engine/live" aria-current={engineActive ? "page" : undefined} className="seg-item">
        Engine
      </Link>
      <Link to="/testbed/experiment" aria-current={engineActive ? undefined : "page"} className="seg-item">
        Testbed
      </Link>
    </nav>
  );
}
