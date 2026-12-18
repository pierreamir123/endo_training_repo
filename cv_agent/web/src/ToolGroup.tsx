import type { ReactNode } from "react";

/** A labeled set of related viewport controls. */
export default function ToolGroup({ label, children }: { label: string; children: ReactNode }) {
  return <fieldset className="tool-group"><legend>{label}</legend><div>{children}</div></fieldset>;
}
