// File: ui/src/components/CommandMenu.tsx
// Purpose: The ⌘K/Ctrl+K menu. It lists every route from routes.ts and turns a typed "payment <id>" or
// "account <id>" into a direct jump. Filtering is pure logic in lib/commands.ts; this file only handles the
// keyboard shortcut, the dialog and navigation.

import { useEffect, useState } from "react";

import { Command } from "cmdk";
import { Search } from "lucide-react";
import { useNavigate } from "react-router";

import { Dialog } from "@/components/ui/Dialog";
import { directCommands, filterRouteCommands } from "@/lib/commands";

/** The command menu trigger and its dialog. */
export function CommandMenu() {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const navigate = useNavigate();

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOpen((current) => !current);
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  const routeMatches = filterRouteCommands(query);
  const directMatches = directCommands(query);

  function choose(path: string): void {
    setOpen(false);
    setQuery("");
    navigate(path);
  }

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        aria-label="Open command menu"
        className="flex h-11 items-center gap-2 rounded-control border border-line bg-surface px-3 text-sm text-muted hover:text-ink"
      >
        <Search aria-hidden="true" className="h-4 w-4" />
        <span className="hidden sm:inline">Search</span>
        <kbd className="rounded border border-line px-1.5 py-0.5 font-mono text-[11px] text-label">⌘K</kbd>
      </button>

      <Dialog
        open={open}
        onOpenChange={setOpen}
        title="Command menu"
        description="Jump to a page, or type payment followed by an id, or account followed by an id."
      >
        <Command label="Command menu" loop shouldFilter={false}>
          <Command.Input
            autoFocus
            value={query}
            onValueChange={setQuery}
            aria-label="Command menu search"
            placeholder="Jump to a page, or type payment <id> / account <id>"
            className="h-11 w-full rounded-control border border-line bg-surface px-3 text-sm text-ink placeholder:text-label"
          />
          <Command.List className="mt-2 max-h-80 overflow-y-auto">
            <Command.Empty className="px-3 py-6 text-sm text-muted">No matching command.</Command.Empty>
            {routeMatches.length > 0 ? (
              <Command.Group heading="Pages" className="text-xs text-label">
                {routeMatches.map((command) => (
                  <Command.Item
                    key={command.id}
                    value={command.id}
                    onSelect={() => choose(command.path)}
                    className="flex h-11 cursor-pointer items-center rounded-control px-3 text-sm text-ink data-[selected=true]:bg-raised"
                  >
                    {command.label}
                  </Command.Item>
                ))}
              </Command.Group>
            ) : null}
            {directMatches.length > 0 ? (
              <Command.Group heading="Go to" className="text-xs text-label">
                {directMatches.map((command) => (
                  <Command.Item
                    key={command.id}
                    value={command.id}
                    onSelect={() => choose(command.path)}
                    className="flex h-11 cursor-pointer items-center rounded-control px-3 font-mono text-sm text-ink data-[selected=true]:bg-raised"
                  >
                    {command.label}
                  </Command.Item>
                ))}
              </Command.Group>
            ) : null}
          </Command.List>
        </Command>
      </Dialog>
    </>
  );
}
