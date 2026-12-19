import { useState, type ReactNode } from "react";
import { annotation } from "@cornerstonejs/tools";
import { saveDoctor, type Doctor, type ImageAnnotation, type Pt } from "../api";
import { history } from "../store";
import { ANNOTATION_TOOLS } from "../annotationTools";
const PULPAL = ["Normal pulp", "Reversible pulpitis", "Symptomatic irreversible pulpitis", "Asymptomatic irreversible pulpitis",
  "Pulp necrosis", "Previously treated", "Previously initiated therapy"];
const APICAL = ["Normal apical tissues", "Symptomatic apical periodontitis", "Asymptomatic apical periodontitis",
  "Acute apical abscess", "Chronic apical abscess", "Condensing osteitis"];

type DoctorProps = { id: string; rec: Doctor; setRec: (d: Doctor) => void; onSaved?: (d: Doctor) => void; onFocusAnnotation?: (uid: string) => void; draft: Pt[]; setDraft: (p: Pt[]) => void; drawing: boolean; setDrawing: (b: boolean) => void; mask: MaskTool; adjust: boolean; setAdjust: (b: boolean) => void; annotationMode: boolean; tool: string; setTool: (name: string) => void; calibrated: boolean };

export type MaskTool = { region: boolean; setRegion: (b: boolean) => void; label: number; setLabel: (n: number) => void; edits: number; names: string[]; apply: () => void; undo: () => void; reset: () => void; smart: boolean; neg: boolean; setNeg: (b: boolean) => void; start: (smart: boolean) => void; npts: number };

type DoctorSection = "tools" | "mask" | "canals" | "roots" | "diagnosis";

/** the dentist's own canals (clicked on the X-ray) and diagnosis */
export function DoctorPanel({ id, rec, setRec, onSaved, onFocusAnnotation, draft, setDraft, drawing, setDrawing, mask, adjust, setAdjust, annotationMode, tool, setTool, calibrated }: DoctorProps) {
  const [sent, setSent] = useState("");
  const [saveError, setSaveError] = useState(false);
  const [saving, setSaving] = useState(false);
  const [section, setSection] = useState<DoctorSection>(annotationMode ? "tools" : "mask");
  const [deletedAnnotation, setDeletedAnnotation] = useState<{ item: ImageAnnotation; index: number } | null>(null);
  const edit = (d: Partial<Doctor>) => { setSent(""); setRec({ ...rec, ...d }); };
  const annotationGroups = new Map<string, { item: ImageAnnotation; index: number }[]>();
  (rec.annotations ?? []).forEach((item, index) => {
    const tooth = item.tooth == null ? "Selected tooth" : typeof item.tooth === "number" ? `Tooth ${item.tooth}` : String(item.tooth).startsWith("selected:") ? "Selected tooth" : `Tooth ${item.tooth}`;
    const group = `${tooth} / ${item.root ? String(item.root) : "Unassigned root"}${item.canal ? ` / ${String(item.canal)}` : ""}`;
    annotationGroups.set(group, [...(annotationGroups.get(group) ?? []), { item, index }]);
  });
  function undoAnnotationDelete() {
    if (!deletedAnnotation) return;
    const { item, index } = deletedAnnotation;
    if (item.annotationUID) {
      const restored = structuredClone(item) as unknown as Parameters<typeof annotation.state.addAnnotation>[0];
      const element = document.querySelector(".viewer");
      if (element instanceof HTMLDivElement) annotation.state.addAnnotation(restored, element);
      if (item.visible === false) annotation.visibility.setAnnotationVisibility(item.annotationUID, false);
    }
    const annotations = [...(rec.annotations ?? [])];
    annotations.splice(Math.min(index, annotations.length), 0, item);
    edit({ annotations }); setDeletedAnnotation(null);
  }
  const finish = () => {
    if (draft.length >= 2) edit({ traces: [...rec.traces, { points: draft, label: "" }] });
    setDraft([]);
  };
  async function save() {
    setSaving(true); setSaveError(false);
    try { setSent((await saveDoctor(id, rec)).message); onSaved?.(rec); }
    catch (e) { setSaveError(true); setSent(`Save failed. Your edits are still here. Retry when the server is available. ${(e as Error).message}`); }
    finally { setSaving(false); }
  }
  return (
    <div className="findings doctor">
      <div className="doctor-workspace">
        <nav className="doctor-side-tabs" role="tablist" aria-label="Annotation sections" aria-orientation="vertical" onKeyDown={event => {
          if (!["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft", "Home", "End"].includes(event.key)) return;
          const tabs = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("[role='tab']")];
          if (!tabs.length) return;
          const current = tabs.indexOf(document.activeElement as HTMLButtonElement);
          const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
            : (current + (["ArrowDown", "ArrowRight"].includes(event.key) ? 1 : -1) + tabs.length) % tabs.length;
          event.preventDefault(); tabs[next].focus(); tabs[next].click();
        }}>
          {([
            { id: "tools", label: "Tools", count: rec.annotations?.length ?? 0, icon: <><circle cx="12" cy="12" r="8" /><path d="M12 8v8M8 12h8" /></> },
            { id: "mask", label: "Segmentation", count: mask.edits, icon: <><path d="M5 4h14l2 4-2 12H5L3 8z" /><path d="M7 9c2-2 3 2 5 0s3 2 5 0" /></> },
            { id: "canals", label: "Canals", count: rec.traces.length, icon: <><path d="M7 4c-2 5 2 6 1 9s-1 5 2 7M17 4c2 5-2 6-1 9s1 5-2 7" /><path d="M12 5v14" /></> },
            { id: "roots", label: "Roots", count: rec.roots?.length ?? 0, icon: <><path d="M12 4v6M12 10 7 15M12 10l5 5M7 15v5M17 15v5" /><circle cx="12" cy="4" r="1" /></> },
            { id: "diagnosis", label: "Diagnosis", count: undefined, icon: <><path d="M7 4h10v2h3v14H4V6h3zM8 11h8M8 15h5" /></> },
          ] as { id: DoctorSection; label: string; count?: number; icon: ReactNode }[]).filter(item => annotationMode || (item.id !== "tools" && item.id !== "roots")).map(item => (
            <button key={item.id} type="button" role="tab" id={`doctor-tab-${item.id}`} aria-selected={section === item.id} aria-controls="doctor-section-panel" tabIndex={section === item.id ? 0 : -1}
              className={section === item.id ? "active" : ""} onClick={() => setSection(item.id)} title={item.label}>
              <svg viewBox="0 0 24 24" aria-hidden="true">{item.icon}</svg><span>{item.label}</span>{item.count != null && item.count > 0 && <small>{item.count}</small>}
            </button>
          ))}
        </nav>
        <div className="doctor-panel-content" id="doctor-section-panel" role="tabpanel" aria-labelledby={`doctor-tab-${section}`}>
      {annotationMode && section === "tools" && <div className="block annotation-tools">
        <h4>Annotation tools</h4>
        <p className="annotation-warning">Measurements are reference values and require clinical verification. Image marks and root records are saved separately.</p>
        <p className="dimnote">Choose a tool and draw on the X-ray. Use middle-drag to pan and right-drag or the wheel to zoom. Save below when finished.</p>
        {!calibrated && <p className="annotation-warning" role="status">Pixel spacing is unavailable. Length tools are disabled, and measurements shown by outline tools are not calibrated.</p>}
        <p className="active-canvas-tool" role="status">Active canvas tool: <strong>{ANNOTATION_TOOLS.find(item => item.tool.toolName === tool)?.label ?? "Select tooth / pan"}</strong>. Choose tools from the canvas rail; keyboard shortcuts are listed there.</p>
        <p className="dimnote">{(rec.annotations ?? []).length} Cornerstone annotation(s) in this case. Use Erase annotation to remove one.</p>
        {(rec.annotations ?? []).length > 0 && <div className="annotation-list" aria-label="Individual image annotations">
          {[...annotationGroups].map(([group, entries]) => <section className="annotation-group" key={group}>
            <h5>{group}</h5>
            {entries.map(({ item, index }) => {
            const uid = String(item.annotationUID ?? index);
            const toolName = String(item.type ?? (item.metadata as Record<string, unknown> | undefined)?.toolName ?? "Image mark");
            const visible = item.visible !== false;
            return <div className="annotation-item" key={uid}>
              <div className="annotation-item-details">
                <strong>{toolName}</strong>
                <input aria-label={`Label ${toolName}`} placeholder={`Annotation ${index + 1}`} value={String(item.label ?? "")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, label: e.target.value } : a) })} />
                <select aria-label={`Root association for ${toolName}`} value={String(item.root ?? "")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, root: e.target.value || null, canal: null } : a) })}>
                  <option value="">Unassigned root</option>
                  {(rec.roots ?? []).map((root, i) => <option key={`${root.name}-${i}`} value={root.name || `Root ${i + 1}`}>{root.name || `Root ${i + 1}`}</option>)}
                </select>
                <select aria-label={`Canal association for ${toolName}`} value={String(item.canal ?? "")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => {
                  if (i !== index) return a;
                  const trace = rec.traces.find((t, j) => (t.label || `Canal ${j + 1}`) === e.target.value);
                  return { ...a, canal: e.target.value || null, root: trace?.root ?? a.root ?? null };
                }) })}>
                  <option value="">Unassigned canal</option>
                  {rec.traces.map((trace, i) => <option key={`${trace.label}-${i}`} value={trace.label || `Canal ${i + 1}`}>{trace.label || `Canal ${i + 1}`}</option>)}
                </select>
                <select aria-label={`Review state for ${toolName}`} value={String(item.reviewState ?? "unreviewed")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, reviewState: e.target.value as ImageAnnotation["reviewState"] } : a) })}>
                  <option value="unreviewed">Unreviewed</option><option value="reviewed">Reviewed</option><option value="uncertain">Uncertain</option>
                </select>
              </div>
              <button type="button" className="ghost" aria-label={`Select ${toolName}`} disabled={!item.annotationUID} onClick={() => {
                if (item.annotationUID) { annotation.selection.setAnnotationSelected(uid); onFocusAnnotation?.(uid); }
              }}>Select</button>
              <button type="button" className="ghost" aria-label={`${visible ? "Hide" : "Show"} ${toolName}`} onClick={() => {
                if (item.annotationUID) annotation.visibility.setAnnotationVisibility(uid, !visible);
                edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, visible: !visible } : a) });
              }}>{visible ? "Hide" : "Show"}</button>
              <button type="button" className="ghost" aria-label={`Delete ${toolName}`} onClick={() => {
                setDeletedAnnotation({ item, index });
                if (item.annotationUID) annotation.state.removeAnnotation(uid);
                edit({ annotations: (rec.annotations ?? []).filter((_, i) => i !== index) });
              }}>Delete</button>
            </div>;
          })}
          </section>)}
        </div>}
        {deletedAnnotation && <button type="button" className="link" onClick={undoAnnotationDelete}>Undo delete: {deletedAnnotation.item.label || deletedAnnotation.item.type || "annotation"}</button>}
      </div>}
      {section === "mask" && <div className="block">
        <h4>Correct the segmentation</h4>
        <p className="dimnote">Pick what the region really is, press Draw region, click around it (3 or more points), then Apply. The tooth list is rebuilt, so select the tooth again afterwards.</p>
        <div className="row">
          <select aria-label="class to paint" value={mask.label} disabled={mask.region} onChange={(e) => mask.setLabel(Number(e.target.value))}>
            {mask.names.map((n, i) => <option key={n} value={i}>{n}</option>)}
          </select>
          {!mask.region ? <>
            <button className="ghost" disabled={drawing} onClick={() => { setTool(""); setDraft([]); mask.start(true); }} title="Click inside the region; SAM 2.1 outlines it. Add clicks to refine.">Smart region (AI)</button>
            <button className="ghost" disabled={drawing} onClick={() => { setTool(""); setDraft([]); mask.start(false); }}>Draw region</button></> : (
            <>
              <button className="primary" disabled={draft.length < 3} onClick={mask.apply}>Apply</button>
              {mask.smart ? <button className={mask.neg ? "primary" : "ghost"} onClick={() => mask.setNeg(!mask.neg)} title="Next click marks what is NOT part of the region">{mask.neg ? "Clicking: exclude" : "Clicking: include"} ({mask.npts})</button>
                : <button className="ghost" disabled={!draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Undo point</button>}
              <button className="ghost" onClick={() => { setDraft([]); mask.setRegion(false); }}>Cancel</button>
            </>
          )}
        </div>
        {mask.edits > 0 && (
          <div className="row">
            <span>{mask.edits} correction{mask.edits > 1 ? "s" : ""}</span>
            <button className="link" onClick={mask.undo}>undo last</button>
            <button className="link" onClick={mask.reset}>reset all</button>
          </div>
        )}
      </div>}
      {section === "canals" && <div className="block">
        <h4>Your canal tracing</h4>
        <p className="dimnote">Press Draw, then click along the canal from orifice to apex. Press Finish for each canal.</p>
        <div className="row">
          {!drawing ? <button className="ghost" disabled={mask.region} onClick={() => { setTool(""); setDrawing(true); }}>Draw canal</button> : (
            <>
              <button className="primary" disabled={draft.length < 2} onClick={finish}>Finish canal</button>
              <button className="ghost" disabled={!draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Undo point</button>
              <button className="ghost" onClick={() => { setDraft([]); setDrawing(false); }}>Stop drawing</button>
            </>
          )}
        </div>
        <div className="row">
          <button className={adjust ? "primary" : "ghost"} disabled={drawing || mask.region} onClick={() => setAdjust(!adjust)}
            title="Drag the white handles on a trace: the line between them follows the darkest path. The result is saved as your own trace.">
            {adjust ? "Done adjusting" : "Adjust traces"}</button>
          <button className="link" onClick={() => history().undo()}>undo</button>
          <button className="link" onClick={() => history().redo()}>redo</button>
        </div>
        {rec.traces.map((t, i) => (
          <div className="trace-record" key={i}><div className="row">
            <b>D{i + 1}</b>
            <input placeholder="name, e.g. MB" aria-label={`name of canal D${i + 1}`} value={t.label}
              onChange={(e) => edit({ traces: rec.traces.map((x, j) => (j === i ? { ...x, label: e.target.value } : x)) })} />
            <button className="link" onClick={() => edit({ traces: rec.traces.filter((_, j) => j !== i) })}>delete</button>
          </div><div className="row"><input placeholder="Root, e.g. mesial" aria-label={`root of canal D${i + 1}`} value={t.root ?? ""}
              onChange={e => edit({ traces: rec.traces.map((x, j) => j === i ? { ...x, root: e.target.value } : x) })} />
            <input placeholder="Canal type, e.g. MB" aria-label={`type of canal D${i + 1}`} value={t.canal_type ?? ""}
              onChange={e => edit({ traces: rec.traces.map((x, j) => j === i ? { ...x, canal_type: e.target.value } : x) })} /></div></div>
        ))}
      </div>}
      {annotationMode && section === "roots" && <div className="block"><h4>Root and canal types</h4><p className="dimnote">Document the clinician's interpretation for each root. Canal configuration is optional.</p>
        {(rec.roots ?? []).map((root, i) => <div className="root-record" key={i}>
          <div className="row"><input aria-label={`Root ${i+1} name`} placeholder="Root name" value={root.name} onChange={e => edit({ roots: (rec.roots ?? []).map((x,j) => j===i ? {...x,name:e.target.value} : x) })} />
          <button className="link" onClick={() => edit({roots:(rec.roots ?? []).filter((_,j) => j!==i)})}>Remove</button></div>
          <input aria-label={`Root ${i+1} type`} placeholder="Root type or morphology" value={root.root_type} onChange={e => edit({roots:(rec.roots ?? []).map((x,j) => j===i ? {...x,root_type:e.target.value} : x)})} />
          <select aria-label={`Root ${i+1} canal configuration`} value={root.canal_type} onChange={e => edit({roots:(rec.roots ?? []).map((x,j) => j===i ? {...x,canal_type:e.target.value} : x)})}>
            <option value="">Canal configuration — unspecified</option>{["I","II","III","IV","V","VI","VII","VIII"].map(v => <option key={v} value={v}>Vertucci {v}</option>)}<option value="other">Other / complex</option><option value="uncertain">Uncertain</option>
          </select>
          <input aria-label={`Root ${i+1} notes`} placeholder="Notes (optional)" value={root.notes} onChange={e => edit({roots:(rec.roots ?? []).map((x,j) => j===i ? {...x,notes:e.target.value} : x)})} />
        </div>)}
        <button className="ghost" onClick={() => edit({roots:[...(rec.roots ?? []), {name:"",root_type:"",canal_type:"",notes:""}]})}>Add root</button>
      </div>}
      {section === "diagnosis" && <div className="block">
        <h4>Your diagnosis</h4>
        <select aria-label="pulpal diagnosis" value={rec.pulpal} onChange={(e) => edit({ pulpal: e.target.value })}>
          <option value="">Pulpal diagnosis…</option>{PULPAL.map((x) => <option key={x}>{x}</option>)}
        </select>
        <select aria-label="apical diagnosis" value={rec.apical} onChange={(e) => edit({ apical: e.target.value })}>
          <option value="">Apical diagnosis…</option>{APICAL.map((x) => <option key={x}>{x}</option>)}
        </select>
        <textarea placeholder="Clinical findings, tests, notes" value={rec.notes} onChange={(e) => edit({ notes: e.target.value })} />
        <button className="primary" disabled={saving} onClick={save}>{saving ? "Saving…" : "Save corrections, tracing and diagnosis"}</button>
        {sent && <div className={saveError ? "save-error" : "sent"} role={saveError ? "alert" : "status"}>{sent}</div>}
      </div>}
        </div>
      </div>
    </div>
  );
}
