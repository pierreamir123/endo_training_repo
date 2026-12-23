import { ANNOTATION_TOOLS } from "../annotationTools";
import Icon, { type IconName } from "./Icon";
import Menu from "./Menu";

type Props = {
  active: string;                // annotation tool in use, "" = select
  drawing: boolean; adjust: boolean; region: boolean;
  calibrated: boolean;
  canDraw: boolean;              // false while an analysis runs, and in archived runs
  canAdjust: boolean;            // there are traces to adjust
  onSelect: (toolName: string) => void;
  onDraw: () => void; onAdjust: () => void; onMask: () => void;
};

const label = (icon: IconName, text: string) => <><Icon name={icon} /><span>{text}</span></>;

/** Every tool that works on the X-ray, left of it. */
export default function ToolRail({ active, drawing, adjust, region, calibrated, canDraw, canAdjust, onSelect, onDraw, onAdjust, onMask }: Props) {
  const busy = drawing || region;
  const pick = (name: string) => onSelect(active === name ? "" : name);
  const group = (icon: IconName, name: "Measure" | "Outline") => {
    const items = ANNOTATION_TOOLS.filter((t) => t.group === name), on = items.find((t) => t.tool.toolName === active);
    return <Menu side="right" name={name} title={on ? `${name}: ${on.label}` : name} disabled={busy} className={on ? "on" : ""} label={label(icon, name)}>
      {(close) => items.map((t) => <button type="button" key={t.id} aria-pressed={on === t} disabled={t.calibrated && !calibrated}
        title={t.calibrated && !calibrated ? "This X-ray has no pixel size, so lengths cannot be measured" : undefined}
        onClick={() => { pick(t.tool.toolName); close(); }}><span>{t.label}</span><kbd>{t.shortcut}</kbd></button>)}
    </Menu>;
  };
  const single = (icon: IconName, id: string, text: string) => {
    const t = ANNOTATION_TOOLS.find((x) => x.id === id)!;
    return <button type="button" aria-label={t.label} title={`${t.label} (${t.shortcut})`} aria-pressed={active === t.tool.toolName} disabled={busy} onClick={() => pick(t.tool.toolName)}>{label(icon, text)}</button>;
  };
  return <nav className="rail" aria-label="X-ray tools">
    <button type="button" aria-label="Select tooth or move the image" title="Select tooth or move the image (V)" aria-pressed={!active && !busy && !adjust} disabled={busy} onClick={() => onSelect("")}>{label("select", "Select")}</button>
    <button type="button" aria-label={drawing ? "Finish and stop drawing" : "Draw canal"} title={drawing ? "Finish the canal and stop drawing (D)" : "Draw canal (D)"} aria-pressed={drawing} disabled={!canDraw || region} onClick={onDraw}>{label("draw", drawing ? "Finish" : "Draw")}</button>
    <button type="button" aria-label="Adjust traces" title="Drag the points of a trace" aria-pressed={adjust} disabled={!canDraw || !canAdjust || busy} onClick={onAdjust}>{label("adjust", "Adjust")}</button>
    {group("measure", "Measure")}
    {group("outline", "Outline")}
    <button type="button" aria-label="Correct the segmentation" title="Correct the segmentation" aria-pressed={region} disabled={!canDraw || drawing} onClick={onMask}>{label("mask", "Mask")}</button>
    {single("note", "arrow-note", "Note")}
    {single("erase", "erase", "Erase")}
    <Menu side="right" name="Mouse and keys" title="Mouse and keys" label={label("keys", "Keys")}>
      <dl className="keys">
        <dt>Click</dt><dd>select a tooth</dd><dt>Shift + click</dt><dd>join or remove a piece</dd><dt>Drag</dt><dd>move the image</dd>
        <dt>Wheel, right drag</dt><dd>zoom</dd><dt>Shift + drag</dt><dd>brightness and contrast</dd>
        <dt>X</dt><dd>go to the X-ray, then:</dd><dt>Arrows</dt><dd>move the pointer, Shift: small steps</dd><dt>Enter</dt><dd>click, or press and release a tool</dd>
        <dt>Shift + Enter</dt><dd>join or remove a piece</dd><dt>[ ]</dt><dd>contrast</dd><dt>, .</dt><dd>brightness</dd>
        <dt>V</dt><dd>select</dd><dt>D</dt><dd>draw canal, finish canal</dd><dt>Ctrl + S</dt><dd>save</dd>
        {ANNOTATION_TOOLS.map((t) => <div key={t.id}><dt>{t.shortcut}</dt><dd>{t.label.toLowerCase()}</dd></div>)}
      </dl>
    </Menu>
  </nav>;
}
