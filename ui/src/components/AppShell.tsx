// File: ui/src/components/AppShell.tsx
// Purpose: Draws the frame every page sits in: the glass top bar with the wordmark, the Engine/Testbed switch, the
// always-visible SIMULATED label (the numbers are not a live bank), the bank dropdown, search and the section tabs.

import type { ReactNode } from "react";

import { BankSelector } from "@/components/BankSelector";
import { CommandMenu } from "@/components/CommandMenu";
import { Logo } from "@/components/Logo";
import { ModeSwitch } from "@/components/ModeSwitch";
import { SectionNav } from "@/components/SectionNav";

/** Props of the shell. */
interface AppShellProps {
  /** The page content. */
  readonly children: ReactNode;
}

/** The shared page frame. */
export function AppShell({ children }: AppShellProps) {
  return (
    <div className="min-h-screen">
      <header className="glass top-0 z-30 rounded-b-panel sm:sticky">
        <div className="mx-auto max-w-[1420px] px-5 pt-2.5">
          <div className="flex flex-wrap items-center gap-3.5">
            <Logo />
            <ModeSwitch />
            <div className="ml-auto flex flex-wrap items-center gap-2.5">
              <span className="rounded-lg border border-amber/40 bg-amber/10 px-2 py-1 font-mono text-xs tracking-[0.1em] text-amber">
                SIMULATED
              </span>
              <BankSelector />
              <CommandMenu />
            </div>
          </div>
          <SectionNav />
        </div>
      </header>
      <main className="mx-auto max-w-[1420px] px-5 pb-12 pt-6">{children}</main>
    </div>
  );
}
