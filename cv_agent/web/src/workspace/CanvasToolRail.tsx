import { ANNOTATION_TOOLS, ANNOTATION_TOOL_GROUPS } from "../annotationTools";

type Props = {
  active: string;
  calibrated: boolean;
  disabled: boolean;
  onSelect: (toolName: string) => void;
};

/** Shared, grouped image tool rail used in both workspaces. */
export default function CanvasToolRail({ active, calibrated, disabled, onSelect }: Props) {
  return <nav className="canvas-tools" aria-label="Canvas annotation tools">
    <button type="button" aria-label="Select tooth or pan (V)" title="Select tooth or pan (V)" aria-pressed={!active} disabled={disabled} onClick={() => onSelect("")}>
      <span aria-hidden="true">↖</span><span>Select / pan</span><kbd>V</kbd>
    </button>
    {ANNOTATION_TOOL_GROUPS.map(group => {
      const selected = ANNOTATION_TOOLS.find(item => item.group === group && item.tool.toolName === active);
      return <details className="canvas-tool-group" key={group}>
      <summary><span>{group}</span>{selected && <small>{selected.label}</small>}</summary>
      {ANNOTATION_TOOLS.filter(item => item.group === group).map(item => <button type="button" key={item.id}
        aria-label={`${item.label}${item.shortcut ? ` (${item.shortcut})` : ""}`}
        title={`${item.group}: ${item.label}${item.shortcut ? ` (${item.shortcut})` : ""}${item.calibrated && !calibrated ? " — pixel spacing required" : ""}`}
        aria-pressed={active === item.tool.toolName} disabled={disabled || (item.calibrated && !calibrated)}
        onClick={() => onSelect(active === item.tool.toolName ? "" : item.tool.toolName)}>
        <span className="canvas-tool-icon" aria-hidden="true">{item.icon}</span><span>{item.label}</span><kbd>{item.shortcut}</kbd>
      </button>)}
    </details>;
    })}
    <details className="canvas-tool-group keyboard-help">
      <summary>Keyboard shortcuts</summary>
      <div><kbd>V</kbd><span>Select / pan</span></div>
      {ANNOTATION_TOOLS.filter(item => item.shortcut).map(item => <div key={item.id}><kbd>{item.shortcut}</kbd><span>{item.label}</span></div>)}
    </details>
  </nav>;
}
