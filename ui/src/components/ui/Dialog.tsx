// File: ui/src/components/ui/Dialog.tsx
// Purpose: The console's one dialog, built on the Radix primitive so focus returns to the trigger, Escape closes it
// and the title and description are announced. A locally owned component, in the shadcn/ui style: Radix does the
// behaviour, this file owns the look.

import type { ReactNode } from "react";

import * as DialogPrimitive from "@radix-ui/react-dialog";
import { VisuallyHidden } from "@radix-ui/react-visually-hidden";

/** Props of the console dialog. */
interface DialogProps {
  /** Whether the dialog is open. */
  readonly open: boolean;
  /** Called when Radix asks to open or close the dialog. */
  readonly onOpenChange: (open: boolean) => void;
  /** The accessible title. It is announced but not drawn, because the content draws its own heading. */
  readonly title: string;
  /** The accessible description. */
  readonly description: string;
  /** The dialog content. */
  readonly children: ReactNode;
}

/** A modal panel centred near the top of the window. */
export function Dialog({ open, onOpenChange, title, description, children }: DialogProps) {
  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-ground/80" />
        <DialogPrimitive.Content className="fixed left-1/2 top-24 z-50 w-[min(640px,calc(100vw-32px))] -translate-x-1/2 rounded-panel border border-line bg-panel p-3 shadow-2xl">
          <VisuallyHidden>
            <DialogPrimitive.Title>{title}</DialogPrimitive.Title>
            <DialogPrimitive.Description>{description}</DialogPrimitive.Description>
          </VisuallyHidden>
          {children}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
