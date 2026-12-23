import { useState, type ReactNode } from "react";
import { annotation } from "@cornerstonejs/tools";
import { sendFeedback, type Doctor, type ImageAnnotation, type Pt, type Result } from "../api";
import { history } from "../store";
import { closeDraft } from "../record";
import { ANNOTATION_TOOLS } from "../annotationTools";
const PULPAL = ["Normal pulp", "Reversible pulpitis", "Symptomatic irreversible pulpitis", "Asymptomatic irreversible pulpitis",
  "Pulp necrosis", "Previously treated", "Previously initiated therapy"];
const APICAL = ["Normal apical tissues", "Symptomatic apical periodontitis", "Asymptomatic apical periodontitis",
  "Acute apical abscess", "Chronic apical abscess", "Condensing osteitis"];

const VERTUCCI = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];

export type MaskTool = { region: boolean; setRegion: (b: boolean) => void; label: number; setLabel: (n: number) => void; edits: number; names: string[]; apply: () => void; undo: () => void; reset: () => void; smart: boolean; neg: boolean; setNeg: (b: boolean) => void; start: (smart: boolean) => void; npts: number };
export type DoctorSection = "diagnosis" | "canals" | "mask" | "marks";
type Props = {
  rec: Doctor; setRec: (d: Doctor) => void; onFocusAnnotation?: (uid: string) => void; draft: Pt[]; setDraft: (p: Pt[]) => void;
  drawing: boolean; setDrawing: (b: boolean) => void; mask: MaskTool; adjust: boolean; setAdjust: (b: boolean) => void;
  section: DoctorSection; setSection: (s: DoctorSection) => void; tool: string; setTool: (name: string) => void; calibrated: boolean;
  feedback: ReactNode;
};

/** a control with its name above it */
const Field = ({ name, children }: { name: string; children: ReactNode }) => <label className="stack"><span>{name}</span>{children}</label>;

/** approve or correct what the agents found; the server keeps it for later runs */
export function Feedback({ caseId, runId, r }: { caseId: string; runId?: string; r: Result }) {
  const [correcting, setCorrecting] = useState(false);
  const [corr, setCorr] = useState({ canal_count: "", vertucci_type: "", working_length_mm: "" });
  const [comment, setComment] = useState(""), [busy, setBusy] = useState(false);
  const [out, setOut] = useState<{ ok: boolean; text: string } | null>(null);
  async function send(verdict: "approve" | "correct") {
    const c = Object.fromEntries(Object.entries(corr).filter(([, v]) => v !== "").map(([k, v]) => [k, k === "vertucci_type" ? v : +v]));
    setBusy(true);
    try { setOut({ ok: true, text: (await sendFeedback(caseId, verdict, verdict === "correct" ? c : {}, comment, runId)).message }); }
    catch (e) { setOut({ ok: false, text: `Not sent: ${(e as Error).message}` }); } finally { setBusy(false); }
  }
  return (
    <section aria-label="Feedback on this run">
      <h3>Feedback on this run</h3>
      {out?.ok ? <p className="sent" role="status">{out.text}</p> : <>
        <p className="dimnote">The run found {r.canal_count} canal{r.canal_count === 1 ? "" : "s"}. Approve keeps its method as an example for later runs. Correct saves a lesson. Your own traces are saved with Save.</p>
        {out && <p className="err" role="alert">{out.text}</p>}
        {!correcting ? <div className="bar">
          <button className="ghost" disabled={busy} onClick={() => send("approve")}>Approve</button>
          <button className="ghost" disabled={busy} onClick={() => setCorrecting(true)}>Correct</button>
        </div> : <>
          <div className="pair">
            <Field name="Number of canals"><input type="number" min="1" max="8" value={corr.canal_count} onChange={(e) => setCorr({ ...corr, canal_count: e.target.value })} /></Field>
            <Field name="Vertucci type"><select value={corr.vertucci_type} onChange={(e) => setCorr({ ...corr, vertucci_type: e.target.value })}><option value="">Not given</option>{VERTUCCI.map((v) => <option key={v}>{v}</option>)}</select></Field>
          </div>
          <Field name="Working length, mm"><input type="number" min="1" max="40" step="0.1" value={corr.working_length_mm} onChange={(e) => setCorr({ ...corr, working_length_mm: e.target.value })} /></Field>
          <Field name="What did the agents miss?"><textarea value={comment} onChange={(e) => setComment(e.target.value)} /></Field>
          <div className="bar"><button className="primary" disabled={busy || !(comment.trim() || Object.values(corr).some(Boolean))} onClick={() => send("correct")}>Send the correction</button><button className="ghost" onClick={() => setCorrecting(false)}>Cancel</button></div>
        </>}
      </>}
    </section>
  );
}

/** the dentist's own record: diagnosis, canals, corrections of the mask and marks on the image */
export function DentistPanel({ rec, setRec, onFocusAnnotation, draft, setDraft, drawing, setDrawing, mask, adjust, setAdjust, section, setSection, tool, setTool, calibrated, feedback }: Props) {
  const [deletedAnnotation, setDeletedAnnotation] = useState<{ item: ImageAnnotation; index: number } | null>(null);
  const edit = (d: Partial<Doctor>) => setRec({ ...rec, ...d });
  const roots = rec.roots ?? [], marks = rec.annotations ?? [];
  const setRoot = (i: number, d: Partial<(typeof roots)[number]>) => edit({ roots: roots.map((x, j) => (j === i ? { ...x, ...d } : x)) });
  const setTrace = (i: number, d: Partial<Doctor["traces"][number]>) => edit({ traces: rec.traces.map((x, j) => (j === i ? { ...x, ...d } : x)) });
  const setMark = (i: number, d: Partial<ImageAnnotation>) => edit({ annotations: marks.map((x, j) => (j === i ? { ...x, ...d } : x)) });
  const annotationGroups = new Map<string, { item: ImageAnnotation; index: number }[]>();
  marks.forEach((item, index) => {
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
  const finish = () => { setRec(closeDraft(rec, draft)); setDraft([]); };
  const sections: [DoctorSection, string, number][] = [["diagnosis", "Diagnosis", 0], ["canals", "Canals", rec.traces.length], ["mask", "Mask", mask.edits], ["marks", "Marks", marks.length]];
  return (
    <div className="feed dentist">
      <nav className="sections" role="tablist" aria-label="Your record" onKeyDown={event => {
          if (!["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft", "Home", "End"].includes(event.key)) return;
          const tabs = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("[role='tab']")];
          if (!tabs.length) return;
          const current = tabs.indexOf(document.activeElement as HTMLButtonElement);
          const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
            : (current + (["ArrowDown", "ArrowRight"].includes(event.key) ? 1 : -1) + tabs.length) % tabs.length;
          event.preventDefault(); tabs[next].focus(); tabs[next].click();
        }}>
        {sections.map(([id, name, n]) => <button key={id} type="button" role="tab" id={`dentist-${id}`} aria-selected={section === id} aria-controls="dentist-section" tabIndex={section === id ? 0 : -1} onClick={() => setSection(id)}>{name}{n > 0 && ` (${n})`}</button>)}
      </nav>
      <div id="dentist-section" role="tabpanel" aria-labelledby={`dentist-${section}`}>
      {section === "diagnosis" && <>
        <section aria-label="Diagnosis">
          <Field name="Pulpal diagnosis"><select value={rec.pulpal} onChange={(e) => edit({ pulpal: e.target.value })}><option value="">Not given</option>{PULPAL.map((x) => <option key={x}>{x}</option>)}</select></Field>
          <Field name="Apical diagnosis"><select value={rec.apical} onChange={(e) => edit({ apical: e.target.value })}><option value="">Not given</option>{APICAL.map((x) => <option key={x}>{x}</option>)}</select></Field>
          <Field name="Findings, tests and notes"><textarea value={rec.notes} onChange={(e) => edit({ notes: e.target.value })} /></Field>
        </section>
        <section aria-label="Roots">
          <h3>Roots</h3>
          {roots.map((root, i) => <fieldset key={i}>
            <legend>Root {i + 1}</legend>
            <div className="pair">
              <Field name="Name"><input value={root.name} onChange={(e) => setRoot(i, { name: e.target.value })} /></Field>
              <Field name="Shape"><input value={root.root_type} onChange={(e) => setRoot(i, { root_type: e.target.value })} /></Field>
            </div>
            <Field name="Canal configuration"><select value={root.canal_type} onChange={(e) => setRoot(i, { canal_type: e.target.value })}>
              <option value="">Not given</option>{VERTUCCI.map((v) => <option key={v} value={v}>Vertucci {v}</option>)}<option value="other">Other or complex</option><option value="uncertain">Uncertain</option></select></Field>
            <Field name="Notes"><input value={root.notes} onChange={(e) => setRoot(i, { notes: e.target.value })} /></Field>
            <button type="button" className="ghost" onClick={() => edit({ roots: roots.filter((_, j) => j !== i) })}>Remove root {i + 1}</button>
          </fieldset>)}
          <button type="button" className="ghost" onClick={() => edit({ roots: [...roots, { name: "", root_type: "", canal_type: "", notes: "" }] })}>Add root</button>
        </section>
        {feedback}
      </>}

      {section === "canals" && <section aria-label="Your canals">
        <p className="dimnote">{drawing ? "Click along the canal from orifice to apex. Finish canal ends this one and starts the next." : "Draw a canal from orifice to apex, or adjust the lines of the run. Adjusted lines are saved as your own."}</p>
        <div className="bar">
          {!drawing ? <button className="primary" disabled={mask.region} onClick={() => { setTool(""); setAdjust(false); setDrawing(true); }}>Draw canal</button> : <>
            <button className="primary" disabled={draft.length < 2} onClick={finish}>Finish canal</button>
            <button className="ghost" disabled={!draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Undo point</button>
            <button className="ghost" onClick={() => { finish(); setDrawing(false); }}>Stop drawing</button>
          </>}
          {!drawing && <button className="ghost" aria-pressed={adjust} disabled={mask.region} onClick={() => setAdjust(!adjust)}
            title="Drag the white handles: the line between them follows the darkest path.">{adjust ? "Done adjusting" : "Adjust lines"}</button>}
          {!drawing && <><button className="ghost" onClick={() => history().undo()}>Undo</button><button className="ghost" onClick={() => history().redo()}>Redo</button></>}
        </div>
        {rec.traces.map((t, i) => <fieldset key={i}>
          <legend className="rowname dentist">D{i + 1}</legend>
          <div className="trio">
            <Field name="Name"><input value={t.label} onChange={(e) => setTrace(i, { label: e.target.value })} /></Field>
            <Field name="Root"><input value={t.root ?? ""} onChange={(e) => setTrace(i, { root: e.target.value })} /></Field>
            <Field name="Canal type"><input value={t.canal_type ?? ""} onChange={(e) => setTrace(i, { canal_type: e.target.value })} /></Field>
          </div>
          <button type="button" className="ghost" onClick={() => edit({ traces: rec.traces.filter((_, j) => j !== i) })}>Delete D{i + 1}</button>
        </fieldset>)}
        {!rec.traces.length && !drawing && <p className="empty">You have not drawn a canal in this case.</p>}
      </section>}

      {section === "mask" && <section aria-label="Correct the segmentation">
        <p className="dimnote">{!mask.region ? "Choose what the area really is, then mark it. The teeth are found again afterwards, so select the tooth again."
          : mask.smart ? "Click inside the area. Add clicks to include or exclude parts, then Apply." : "Click around the area, 3 points or more, then Apply."}</p>
        <Field name="This area is"><select value={mask.label} disabled={mask.region} onChange={(e) => mask.setLabel(Number(e.target.value))}>{mask.names.map((n, i) => <option key={n} value={i}>{n}</option>)}</select></Field>
        <div className="bar">
          {!mask.region ? <>
            <button className="primary" disabled={drawing} onClick={() => { setTool(""); setAdjust(false); setDraft([]); mask.start(true); }} title="Click inside the area; SAM 2.1 on this computer outlines it.">Smart region (AI)</button>
            <button className="ghost" disabled={drawing} onClick={() => { setTool(""); setAdjust(false); setDraft([]); mask.start(false); }}>Draw region</button>
          </> : <>
            <button className="primary" disabled={draft.length < 3} onClick={mask.apply}>Apply</button>
            {mask.smart ? <div className="switches" role="group" aria-label={`Next click, ${mask.npts} so far`}>
              <button className={mask.neg ? "" : "on"} aria-pressed={!mask.neg} onClick={() => mask.setNeg(false)}>Include</button>
              <button className={mask.neg ? "on" : ""} aria-pressed={mask.neg} onClick={() => mask.setNeg(true)}>Exclude</button></div>
              : <button className="ghost" disabled={!draft.length} onClick={() => setDraft(draft.slice(0, -1))}>Undo point</button>}
            <button className="ghost" onClick={() => { setDraft([]); mask.setRegion(false); }}>Cancel</button>
          </>}
        </div>
        {mask.edits > 0 && <div className="bar"><span>{mask.edits} correction{mask.edits > 1 ? "s" : ""} applied</span>
          <button className="ghost" disabled={mask.region} onClick={mask.undo}>Undo last</button><button className="ghost" disabled={mask.region} onClick={mask.reset}>Reset all</button></div>}
      </section>}

      {section === "marks" && <section aria-label="Marks on the image">
        <p className="dimnote">Tool in use: {ANNOTATION_TOOLS.find((item) => item.tool.toolName === tool)?.label ?? "Select"}. Choose Measure, Outline or Note at the left of the X-ray. Measurements are for reference and need clinical verification.</p>
        {!calibrated && <p className="notice">This X-ray has no pixel size: length tools are off, and sizes shown by outline tools are not in mm.</p>}
        {[...annotationGroups].map(([group, entries]) => <div className="markgroup" key={group}>
          <h3>{group}</h3>
          {entries.map(({ item, index }) => {
            const uid = String(item.annotationUID ?? index);
            const toolName = String(item.type ?? (item.metadata as Record<string, unknown> | undefined)?.toolName ?? "Image mark");
            const visible = item.visible !== false;
            return <details className="fieldset" key={uid}>
              <summary><b>{String(item.label || `Mark ${index + 1}`)}</b><span>{ANNOTATION_TOOLS.find((x) => x.tool.toolName === toolName)?.label ?? toolName}{visible ? "" : ", hidden"}</span></summary>
              <Field name="Label"><input value={String(item.label ?? "")} onChange={(e) => setMark(index, { label: e.target.value })} /></Field>
              <div className="trio">
                <Field name="Root"><select value={String(item.root ?? "")} onChange={(e) => setMark(index, { root: e.target.value || null, canal: null })}>
                  <option value="">Not given</option>{roots.map((root, i) => <option key={`${root.name}-${i}`} value={root.name || `Root ${i + 1}`}>{root.name || `Root ${i + 1}`}</option>)}</select></Field>
                <Field name="Canal"><select value={String(item.canal ?? "")} onChange={(e) => {
                  const trace = rec.traces.find((t, j) => (t.label || `Canal ${j + 1}`) === e.target.value);
                  setMark(index, { canal: e.target.value || null, root: trace?.root ?? item.root ?? null });
                }}><option value="">Not given</option>{rec.traces.map((trace, i) => <option key={`${trace.label}-${i}`} value={trace.label || `Canal ${i + 1}`}>{trace.label || `Canal ${i + 1}`}</option>)}</select></Field>
                <Field name="Review"><select value={String(item.reviewState ?? "unreviewed")} onChange={(e) => setMark(index, { reviewState: e.target.value as ImageAnnotation["reviewState"] })}>
                  <option value="unreviewed">Unreviewed</option><option value="reviewed">Reviewed</option><option value="uncertain">Uncertain</option></select></Field>
              </div>
              <div className="bar">
                <button type="button" className="ghost" disabled={!item.annotationUID} onClick={() => { annotation.selection.setAnnotationSelected(uid); onFocusAnnotation?.(uid); }}>Find on X-ray</button>
                <button type="button" className="ghost" onClick={() => {
                  if (item.annotationUID) annotation.visibility.setAnnotationVisibility(uid, !visible);
                  setMark(index, { visible: !visible });
                }}>{visible ? "Hide" : "Show"}</button>
                <button type="button" className="ghost" onClick={() => {
                  setDeletedAnnotation({ item, index });
                  if (item.annotationUID) annotation.state.removeAnnotation(uid);
                  edit({ annotations: marks.filter((_, i) => i !== index) });
                }}>Delete</button>
              </div>
            </details>;
          })}
        </div>)}
        {!marks.length && <p className="empty">No marks in this case.</p>}
        {deletedAnnotation && <button type="button" className="ghost" onClick={undoAnnotationDelete}>Undo delete: {deletedAnnotation.item.label || deletedAnnotation.item.type || "mark"}</button>}
      </section>}
      </div>
    </div>
  );
}
