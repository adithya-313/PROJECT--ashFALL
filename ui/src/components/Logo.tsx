// File: ui/src/components/Logo.tsx
// Purpose: Shows the console wordmark. The flame is decorative, so screen readers skip it and read the name once.

import { Flame } from "lucide-react";

/** The ashFALL wordmark for the shell header. */
export function Logo() {
  return (
    <span className="flex items-center gap-2">
      <Flame aria-hidden="true" className="h-5 w-5 text-ember" strokeWidth={2.2} />
      <span className="font-display text-lg font-semibold tracking-tight text-ink">ashFALL</span>
    </span>
  );
}
