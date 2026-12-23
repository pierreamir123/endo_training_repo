import { useId, type ReactNode } from "react";

/** A button with a panel beside it. The browser does the rest: top layer, close on Escape or an outside click, expanded state. */
export default function Menu({ label, name, title, className = "", side = "below", disabled, children }: {
  label: ReactNode; name?: string; title?: string; className?: string; side?: "below" | "right"; disabled?: boolean;
  children: ReactNode | ((close: () => void) => ReactNode);
}) {
  const id = useId();
  return <>
    <button type="button" className={className} popoverTarget={id} disabled={disabled} aria-label={name} title={title}>{label}</button>
    <div id={id} popover="auto" className={`menu ${side}`} role="group" aria-label={name ?? title}>
      {typeof children === "function" ? children(() => document.getElementById(id)?.hidePopover()) : children}
    </div>
  </>;
}
