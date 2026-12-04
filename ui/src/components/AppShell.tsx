// File: ui/src/components/AppShell.tsx
// Purpose: Draws the frame every page sits in: the wordmark, the Engine/Testbed switch, the bank selector, the
// command menu and the always-visible SIMULATED label that reminds the reader the numbers are not a live bank.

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
    <div className="min-h-screen bg-ground">
      <header className="sticky top-0 z-30 border-b border-line bg-ground/95">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-4 px-6 py-3">
          <Logo />
          <ModeSwitch />
          <div className="ml-auto flex flex-wrap items-center gap-3">
            <BankSelector />
            <CommandMenu />
            <span className="rounded-control border border-amber/40 bg-amber/10 px-2 py-1 font-mono text-[11px] tracking-[0.18em] text-amber">
              SIMULATED
            </span>
          </div>
        </div>
      </header>
      <SectionNav />
      <main className="mx-auto max-w-[1200px] px-6 py-8">{children}</main>
    </div>
  );
}
