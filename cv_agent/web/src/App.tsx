import { useEffect, useMemo, useRef, useState } from "react";
import Viewer, { PLASMA_CSS } from "./Viewer";
import Bubbles from "./Bubbles";
import CodeRuns from "./CodeRuns";

const CODE = new Set(["execute", "write_file", "edit_file"]);  // code output is drawn only when the code says so (PLOT lines)
import { itemBox, plotOf } from "./plot";
import { answerOutline, type OutlineQuestion, type OutlineMark, listCases, reopen, replay as replayRun, type Entry, type Recorded, type MaskReview, getStatus, run, stopRun, paintMask, samMask, saveDoctor, select, undoMask, sendFeedback, upload, type Doctor, type EditEv, type Proposal, type Stack, type Pt, type Status, type Layer, type MapImage, type Meta, type Result, type Step, type Todo } from "./api";
import { history, useRec } from "./store";
import ToothChart from "./ToothChart";
import ToolGroup from "./ToolGroup";
import { ANNOTATION_TOOLS } from "./annotationTools";
import { annotation } from "@cornerstonejs/tools";
import { findings as buildFindings, frames as buildFrames, type Finding, type Timed } from "./frames";
import { StatusBar, StepList, Strip, Thumb } from "./Activity";

const METHOD_NAMES: Record<string, string> = {
  mask: "segmentation", profile: "intensity profile", ridge: "Hessian ridge", tophat: "black top-hat", minpath: "minimal path", apex: "Apex filter",
  frangi: "Frangi vesselness", gabor: "Gabor filter", lcr: "local contrast", gmm: "GMM clustering", kmeans: "k-means clustering",
  "root-completion": "anchored path search", "ai-edit": "drawn by the AI", probability: "canal probability", strip: "straightened root", overlay: "traces",
};

/** Docker and the model servers, refreshed every 30 s */
function ServerStatus() {
  const [s, setS] = useState<Status | null>(null);
  const [down, setDown] = useState(false);
  useEffect(() => {
    const poll = () => getStatus().then((x) => { setS(x); setDown(false); }).catch(() => setDown(true));
    poll();
    const t = setInterval(poll, 30000);
    return () => clearInterval(t);
  }, []);
  if (down) return <div className="status" role="status"><span className="bad">app server not answering</span></div>;
  if (!s) return <div className="status" role="status">checking servers…</div>;
  return (
    <div className="status" role="status">
      <span className={s.docker ? "ok" : "bad"}>Docker {s.docker ? "running" : "stopped"}</span>
      <span className={s.llm ? "ok" : "bad"} title="the endodontist agent's model, set by REVIEW_MODEL in .env">Endodontist {s.llm || "not set"}</span>
      <span className={s.gemini ? "ok" : "idle"} title="Gemini sees public dataset images, and a patient case only when you tick the consent box for it">Gemini {s.gemini ? "key set" : "no key"}</span>
    </div>
  );
}

const PULPAL = ["Normal pulp", "Reversible pulpitis", "Symptomatic irreversible pulpitis", "Asymptomatic irreversible pulpitis",
  "Pulp necrosis", "Previously treated", "Previously initiated therapy"];
const APICAL = ["Normal apical tissues", "Symptomatic apical periodontitis", "Asymptomatic apical periodontitis",
  "Acute apical abscess", "Chronic apical abscess", "Condensing osteitis"];

type DoctorProps = { id: string; rec: Doctor; setRec: (d: Doctor) => void; draft: Pt[]; setDraft: (p: Pt[]) => void; drawing: boolean; setDrawing: (b: boolean) => void; mask: MaskTool; adjust: boolean; setAdjust: (b: boolean) => void; annotationMode: boolean; tool: string; setTool: (name: string) => void; calibrated: boolean };

type MaskTool = { region: boolean; setRegion: (b: boolean) => void; label: number; setLabel: (n: number) => void; edits: number; names: string[]; apply: () => void; undo: () => void; reset: () => void; smart: boolean; neg: boolean; setNeg: (b: boolean) => void; start: (smart: boolean) => void; npts: number };

/** the dentist's own canals (clicked on the X-ray) and diagnosis */
function DoctorPanel({ id, rec, setRec, draft, setDraft, drawing, setDrawing, mask, adjust, setAdjust, annotationMode, tool, setTool, calibrated }: DoctorProps) {
  const [sent, setSent] = useState("");
  const edit = (d: Partial<Doctor>) => { setSent(""); setRec({ ...rec, ...d }); };
  const finish = () => {
    if (draft.length >= 2) edit({ traces: [...rec.traces, { points: draft, label: "" }] });
    setDraft([]);
  };
  async function save() {
    try { setSent((await saveDoctor(id, rec)).message); } catch (e) { setSent(String((e as Error).message)); }
  }
  return (
    <div className="findings doctor">
      {annotationMode && <div className="block annotation-tools">
        <h4>Annotation tools</h4>
        <p className="annotation-warning">Measurements are reference values and require clinical verification. Image marks and root records are saved separately.</p>
        <p className="dimnote">Choose a tool and draw on the X-ray. Use middle-drag to pan and right-drag or the wheel to zoom. Save below when finished.</p>
        {!calibrated && <p className="annotation-warning" role="status">Pixel spacing is unavailable. Length tools are disabled, and measurements shown by outline tools are not calibrated.</p>}
        <button className={!tool ? "primary" : "ghost"} aria-pressed={!tool} onClick={() => setTool("")}>Select tooth / pan</button>
        {(["Measure", "Outline", "Mark"] as const).map(group => <fieldset className="annotation-set" key={group}><legend>{group}</legend><div>
          {ANNOTATION_TOOLS.filter(item => item.group === group).map(item => <button key={item.tool.toolName} type="button" aria-pressed={tool === item.tool.toolName} className={tool === item.tool.toolName ? "primary" : "ghost"}
            disabled={drawing || mask.region || (item.calibrated && !calibrated)} onClick={() => setTool(tool === item.tool.toolName ? "" : item.tool.toolName)}>{item.label}</button>)}
        </div></fieldset>)}
        <p className="dimnote">{(rec.annotations ?? []).length} Cornerstone annotation(s) in this case. Use Erase annotation to remove one.</p>
        {(rec.annotations ?? []).length > 0 && <div className="annotation-list" aria-label="Individual image annotations">
          {(rec.annotations ?? []).map((item, index) => {
            const uid = String(item.annotationUID ?? index);
            const toolName = String((item.metadata as Record<string, unknown> | undefined)?.toolName ?? "Image mark");
            const visible = item.visible !== false;
            return <div className="annotation-item" key={uid}>
              <div className="annotation-item-details">
                <strong>{toolName}</strong>
                <input aria-label={`Label ${toolName}`} placeholder={`Annotation ${index + 1}`} value={String(item.label ?? "")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, label: e.target.value } : a) })} />
                <select aria-label={`Root association for ${toolName}`} value={String(item.root ?? "")} onChange={e => edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, root: e.target.value || null } : a) })}>
                  <option value="">Unassigned root</option>
                  {(rec.roots ?? []).map((root, i) => <option key={`${root.name}-${i}`} value={root.name || `Root ${i + 1}`}>{root.name || `Root ${i + 1}`}</option>)}
                </select>
              </div>
              <button type="button" className="ghost" aria-label={`Select ${toolName}`} disabled={!item.annotationUID} onClick={() => {
                if (item.annotationUID) annotation.selection.setAnnotationSelected(uid);
              }}>Select</button>
              <button type="button" className="ghost" aria-label={`${visible ? "Hide" : "Show"} ${toolName}`} onClick={() => {
                if (item.annotationUID) annotation.visibility.setAnnotationVisibility(uid, !visible);
                edit({ annotations: (rec.annotations ?? []).map((a, i) => i === index ? { ...a, visible: !visible } : a) });
              }}>{visible ? "Hide" : "Show"}</button>
              <button type="button" className="ghost" aria-label={`Delete ${toolName}`} onClick={() => {
                if (item.annotationUID) annotation.state.removeAnnotation(uid);
                edit({ annotations: (rec.annotations ?? []).filter((_, i) => i !== index) });
              }}>Delete</button>
            </div>;
          })}
        </div>}
      </div>}
      <div className="block">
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
      </div>
      <div className="block">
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
      </div>
      {annotationMode && <div className="block"><h4>Root and canal types</h4><p className="dimnote">Document the clinician's interpretation for each root. Canal configuration is optional.</p>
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
      <div className="block">
        <h4>Your diagnosis</h4>
        <select aria-label="pulpal diagnosis" value={rec.pulpal} onChange={(e) => edit({ pulpal: e.target.value })}>
          <option value="">Pulpal diagnosis…</option>{PULPAL.map((x) => <option key={x}>{x}</option>)}
        </select>
        <select aria-label="apical diagnosis" value={rec.apical} onChange={(e) => edit({ apical: e.target.value })}>
          <option value="">Apical diagnosis…</option>{APICAL.map((x) => <option key={x}>{x}</option>)}
        </select>
        <textarea placeholder="Clinical findings, tests, notes" value={rec.notes} onChange={(e) => edit({ notes: e.target.value })} />
        <button className="primary" onClick={save}>Save corrections, tracing and diagnosis</button>
        {sent && <div className="sent">{sent}</div>}
      </div>
    </div>
  );
}

type Phase = "empty" | "uploading" | "select" | "ready" | "running" | "done" | "error";

export default function App() {
  const [mode, setMode] = useState<"analysis" | "annotation" | null>(() => {
    const saved = sessionStorage.getItem("endo-mode");
    return new URLSearchParams(location.search).has("case") ? (saved === "annotation" ? "annotation" : "analysis") : null;
  });
  const [annotationTool, setAnnotationTool] = useState("");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [askOutline, setAskOutline] = useState(false);
  const [question, setQuestion] = useState<OutlineQuestion | null>(null);
  const [pins, setPins] = useState<OutlineMark[]>([]);
  const [pinKind, setPinKind] = useState<OutlineMark["kind"]>("missing");
  const [sending, setSending] = useState(false);
  const [seconds, setSeconds] = useState(30);
  const [answerError, setAnswerError] = useState("");
  useEffect(() => {
    if (!question) return;
    const tick = () => setSeconds(Math.max(0, Math.ceil((question.expires - Date.now()) / 1000)));
    tick();
    const timer = window.setInterval(tick, 250);
    return () => window.clearInterval(timer);
  }, [question]);
  async function respond(choice: "clear" | "skip" | "marked") {
    if (!question || sending) return;
    setSending(true); setAnswerError("");
    try { await answerOutline(question, choice, choice === "marked" ? pins : []); }
    catch (e) { setSending(false); setAnswerError((e as Error).message); }
  }
  const [phase, setPhase] = useState<Phase>("empty");
  const [stopping, setStopping] = useState(false);
  const [plotHl, setPlotHl] = useState<number | null>(null);  // the item of a code output that is lit on the X-ray
  const [msg, setMsg] = useState("");
  const [picked, setPicked] = useState<number[]>([]); // tooth instance ids (shift+click joins pieces)
  const [outlines, setOutlines] = useState<[number, number][][]>([]);
  const [pulp, setPulp] = useState<[number, number][][]>([]);
  const [images, setImages] = useState<Record<number, MapImage[]>>({}); // attempt number -> agent image outputs
  const [view, setView] = useState("xray"); // stage tab: "xray" or an image name
  const [layers, setLayers] = useState<Record<number, Layer[]>>({}); // attempt -> overlays in X-ray space
  const [overlay, setOverlay] = useState("auto"); // "auto" = first layer (combined probability), "none", or a name
  const [opacity, setOpacity] = useState(0.65);
  const [maskOpacity, setMaskOpacity] = useState(0.55);
  const [fdi, setFdi] = useState<number | null>(null);
  const [toothPickerOpen, setToothPickerOpen] = useState(false);
  const [proj, setProj] = useState("straight");
  const [todos, setTodos] = useState<Todo[]>([]);
  const [steps, setSteps] = useState<Step[]>([]);
  const [attempts, setAttempts] = useState<Result[]>([]);
  const [shown, setShown] = useState<number | null>(null); // attempt index on the viewer; null = latest
  const [final, setFinal] = useState<{ result: Result | null; run_id?: string; script: string; search_log: string; plan?: string } | null>(null);
  const [tab, setTab] = useState<"agent" | "findings" | "doctor">(() => sessionStorage.getItem("endo-mode") === "annotation" ? "doctor" : "agent");
  const { rec, setRec } = useRec();
  const [ghost, setGhost] = useState<Proposal | null>(null);          // what the AI is about to try
  const [aiEdits, setEditLog] = useState<(EditEv & { n: number; attempt: number })[]>([]);  // what each AI edit did
  const [stacks, setStacks] = useState<Stack[]>([]);                   // filter stacks the agent ran
  const [stackSel, setStackSel] = useState<number | null>(null);        // which one is overlaid; null = hidden
  const [evs, setEvs] = useState<Timed[]>([]);                         // call / result / attempt events, with arrival times
  const [sel, setSel] = useState<number | null>(null);                 // step picked in the filmstrip; null = newest
  const [times, setTimes] = useState<{ t0: number | null; t1: number | null }>({ t0: null, t1: null });
  const [follow, setFollow] = useState(true);                          // camera follows the agent
  const [cam, setCam] = useState<{ box: number[] | null; key: number } | null>(null);
  const [hot, setHot] = useState<string | null>(null);                 // step under the pointer or keyboard focus
  const [adjust, setAdjust] = useState(false);                         // dentist drags vertices of the traces
  const [draft, setDraft] = useState<Pt[]>([]);
  const [drawing, setDrawing] = useState(false);
  const [consent, setConsent] = useState(false); // this case only: send a crop of the tooth to Gemini
  const [region, setRegion] = useState(false); // drawing a mask correction instead of a canal
  const [paintLabel, setPaintLabel] = useState(1);
  const [smart, setSmart] = useState(false); // region comes from SAM clicks instead of a hand-drawn polygon
  const [neg, setNeg] = useState(false);
  const [samPts, setSamPts] = useState<{ p: Pt; l: number }[]>([]);
  const [edits, setEdits] = useState(0);
  const [maskRev, setMaskRev] = useState(0); // bumps when the mask image changes, so the browser reloads it
  const [showSeg, setShowSeg] = useState(true);
  const [multi, setMulti] = useState(false); // plain click adds/removes masks
  const [segFile, setSegFile] = useState("auto");
  const [maskCheck, setMaskCheck] = useState<MaskReview | null>(null);
  const [showCanals, setShowCanals] = useState(true);
  const fileRef = useRef<HTMLInputElement>(null);

  const cycles = useMemo(() => {
    const items: { label: string; code?: string; outcome?: string }[] = [];
    for (const step of steps) {
      if (/^Mask cycle [0-9]+$/.test(step.title) || step.title === "Developing mask correction")
        items.push({ label: step.body });
      const current = items.at(-1);
      if (!current) continue;
      if (/^Mask cycle [0-9]+ code$/.test(step.title) || step.title === "Root correction code") current.code = step.body;
      if (/^Mask cycle [0-9]+ result$/.test(step.title) || step.title === "Mask code results") current.outcome = step.body;
    }
    return items;
  }, [steps]);
  const frames = useMemo(() => buildFrames(evs, phase === "running", (meta?.width ?? 1000) / 25), [evs, phase, meta?.width]);
  const cur = sel != null ? frames[sel] ?? null : frames.at(-1) ?? null; // the step on screen
  const replay = sel != null && phase !== "running" && cur ? cur.attempt : null; // replay shows the traces as they were then
  const at = replay ?? shown;
  const result = at != null ? attempts[at] ?? null : final?.result ?? attempts.at(-1) ?? null;
  const shownAttempt = (at ?? attempts.length - 1) + 1; // 1-based, matches the "images" events
  const focused = cur?.focus && cur.box && (phase === "running" || sel != null) ? { box: cur.box, label: cur.title } : null;
  const found = useMemo(() => (result ? buildFindings(result, (meta?.width ?? 1000) / 25) : []), [result, meta?.width]);
  const [fid, setFid] = useState<string | null>(null);                 // finding picked in the Findings tab
  const onFindings = tab === "findings" && !!result;
  const fsel = onFindings ? found.find((x) => x.id === fid) ?? null : null;
  useEffect(() => { setFid(null); }, [result]);
  function pickFinding(id: string | null) {
    setFid(id); setView("xray"); setShowCanals(true);
    setCam({ box: found.find((x) => x.id === id)?.box ?? null, key: Date.now() });
  }
  const corrected = result?.mask_view;
  const latestMask = (final?.result ?? attempts.at(-1))?.mask_view;
  const audit = maskCheck ?? final?.result?.mask_review;
  const source = region ? "mask.png" : segFile === "auto" ? (corrected || result?.ai_mask ? "mask_ai.png" : "mask.png")
    : (segFile === "diff" || segFile === "mask_ai.png") && !corrected && !result?.ai_mask ? "mask.png" : segFile;
  const useAI = showSeg && (source === "mask_ai.png" || source === "diff");
  const original = !region && source === "mask.png" && audit?.source === "markup" ? result?.before_mask : undefined;
  const contours = useAI && corrected ? corrected : original;
  const segUrl = original ? original.url : useAI && corrected ? (source === "diff" ? corrected.diff : corrected.url)
    : `/api/cases/${meta?.id}/${source}?v=${maskRev}`;
  function compareMask(choice: string) {
    setShown(choice === "mask.png" ? 0 : null); setSel(null); setStackSel(null); setPlotHl(null);
    setView("xray"); setShowSeg(true); setSegFile(choice); setOverlay("none");
  }
  const tabs = images[shownAttempt] ?? [];
  const tabImg = tabs.find((t) => t.name === view);
  const outlineLayers: Layer[] = (audit?.roots ?? []).flatMap(r => r.outline_url ? [{
    name: `Root ${r.root} outline`, url: r.outline_url, bbox: r.box as Layer["bbox"],
    caption: "Green shows image edges near the original root outline. Gaps indicate weak filter response."
  }] : []);
  const attLayers = [...(layers[shownAttempt] ?? []), ...outlineLayers];
  const layer = source === "diff" || overlay === "none" ? null : (overlay === "auto" ? attLayers[0] : attLayers.find((l) => l.name === overlay)) ?? null;

  const [entries, setEntries] = useState<Entry[]>([]);
  const [busy, setBusy] = useState(false);
  const archived = !!meta?.id.includes("-");
  const locked = busy || archived || phase === "running" || phase === "uploading";
  const stackCount = useRef(0);

  function refreshHistory() {
    listCases().then(setEntries).catch(() => setMsg("Case history unavailable."));
  }
  useEffect(refreshHistory, [meta?.id, phase]);

  useEffect(() => {
    const id = new URLSearchParams(location.search).get("case");
    if (!id) return;
    setPhase("uploading");
    reopen(id).then(async (c) => {
      setMeta(c.meta); setRec(c.doctor); history().clear(); setEdits(c.edits);
      setFdi(c.fdi); setProj(c.projection);
      if (c.selection) {
        setPicked(c.selection.teeth); setOutlines(c.selection.outlines); setPulp(c.selection.pulp_outlines);
      }
      if (c.run) {
        setTimes({ t0: c.started, t1: null }); setPhase("running");
        await replayRun(c.run, receive);
      } else if (c.legacy) {
        receive(c.legacy);
        setMsg("Prior result. Step history was not recorded.");
      } else {
        setPhase(c.selection ? "ready" : "select"); setMsg("Case reopened.");
      }
      if (sessionStorage.getItem("endo-mode") === "annotation" && !c.run) setTab("doctor");
    }).catch(failed);
  }, []);

  function failed(e: Error) {
    setQuestion(null); setPhase("error"); setMsg(e.message); setStopping(false);
  }

  function clearAnalysis() {
    setQuestion(null); setPins([]);
    setCam(null); setEvs([]); setSel(null); setGhost(null); setEditLog([]); setStacks([]); stackCount.current = 0;
    setStackSel(null); setTodos([]); setSteps([]); setAttempts([]); setImages({}); setLayers({});
    setFinal(null); setShown(null); setTab(mode === "annotation" ? "doctor" : "agent"); setView("xray"); setSegFile("auto"); setMaskCheck(null); setOverlay("auto");
    setPlotHl(null); setHot(null); setTimes({ t0: null, t1: null }); setConsent(false);
  }

  async function onFile(f: File | undefined) {
    if (!f || busy || phase === "uploading" || phase === "running") return;
    setPhase("uploading"); setMsg("Reading and segmenting...");
    try {
      const m = await upload(f);
      location.assign(`?case=${m.id}`);
    } catch (e) { failed(e as Error); }
  }

  async function onPick(id: number, shift: boolean) {
    if (!meta || locked) return;
    setBusy(true);
    const ids = shift ? (picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id]) : [id];
    if (ids.length === picked.length && ids.every(x => picked.includes(x))) { setBusy(false); return; }
    try {
      const s = await select(meta.id, ids);
      clearAnalysis(); setFdi(null);
      setPicked(s.teeth); setOutlines(s.outlines); setPulp(s.pulp_outlines); setPhase("ready");
      if (!s.teeth.length) { setPhase("select"); return; }
      setMsg(`Tooth selected${s.teeth.length > 1 ? ` (${s.teeth.length} pieces joined)` : ""}. Choose its number, then Analyse. Wrong split? Shift+click to join a piece.`);
    } catch (e) { setMsg(String((e as Error).message)); } finally { setBusy(false); }
  }

  async function applyMask(p: () => Promise<{ edits: number; teeth: Meta["teeth"] }>) {
    if (!meta || locked) return;
    setBusy(true);
    try {
      const r = await p();
      clearAnalysis(); setFdi(null); setTab("doctor");
      setMeta({ ...meta, teeth: r.teeth }); setEdits(r.edits); setMaskRev((v) => v + 1);
      setPicked([]); setOutlines([]); setPulp([]); setDraft([]); setRegion(false); setPhase("select");
      setMsg(`Segmentation corrected (${r.edits} edit${r.edits === 1 ? "" : "s"}). Select the tooth again, then Analyse.`);
    } catch (e) { setMsg(String((e as Error).message)); }
    finally { setBusy(false); }
  }
  const mask: MaskTool = {
    region, setRegion, label: paintLabel, setLabel: setPaintLabel, edits,
    names: ["Background", ...Object.keys(meta?.legend ?? {})],
    smart, neg, setNeg, npts: samPts.length, start: (sm) => { setSmart(sm); setNeg(false); setSamPts([]); setRegion(true); },
    apply: () => meta && applyMask(() => paintMask(meta.id, paintLabel, draft)),
    undo: () => meta && applyMask(() => undoMask(meta.id, "undo")),
    reset: () => meta && applyMask(() => undoMask(meta.id, "reset")),
  };

  async function start(mode: "agent" | "quick") {
    if (!meta) return;
    setStopping(false);
    clearAnalysis(); setPhase("running"); setTimes({ t0: Date.now(), t1: null });
    setMsg(mode === "agent" ? "Agent is searching for every canal…" : "Tracing with all methods…");
    try {
      await run(meta.id, { mode, ask_outline: mode === "agent" && askOutline, fdi, projection: proj, gemini_consent: consent && !meta.public }, receive);
    } catch (e) { failed(e as Error); }
  }

  function receive(e: Recorded) {
    if (e.type === "outline_question") {
      if (e.expires > Date.now()) {
        setQuestion(e); setPins([]); setSending(false); setAnswerError(""); setPinKind("missing");
        setView("xray"); setShowSeg(true); setOverlay("none"); setSegFile("auto"); setSel(null);
        setTab("agent"); setStackSel(null); setMsg("Paused for mask feedback");
      }
      return;
    }
    if (e.type === "outline_answer") {
      setQuestion(null); setPins([]); setSending(false); setOverlay("auto");
      const body = e.choice === "marked" ? e.marks.map((p,i) => `${i+1}. ${p.kind} at (${p.x}, ${p.y})`).join("\n")
        : ({clear: "No problem reported.", skip: "Automatic review selected.", timeout: "Resumed automatically.", stopped: "Stopped."})[e.choice];
      setSteps(prev => [...prev, {type:"step", kind:"output", title:"Canvas feedback", lang:"", body}]);
      setMsg(e.choice === "marked" ? "Inspecting the marked areas..." : "Checking root outlines...");
      return;
    }
    if (e.type === "final" || e.type === "error") {
      setQuestion(null); setGhost(null); setStopping(false);
      setMaskCheck(prev => prev?.status === "checking" ? { ...prev, status: "unresolved", message: "Segmentation review interrupted." } : prev);
      setTimes(x => ({ ...x, t1: e.at_ms ?? Date.now() }));
    }
    if (e.type === "call" || e.type === "result" || e.type === "attempt" || e.type === "mask_review") setEvs((l) => [...l, { e, t: e.at_ms ?? Date.now() }]);
    if (e.type === "call" && e.tool === "review_outline") {
      setMsg("Checking segmentation at each root tip...");
      setMaskCheck({ status: "checking", roots: [] });
    }
    if (e.type === "call" || e.type === "result") return;
    if (e.type === "mask_review") {
      setMaskCheck(e.review);
      if (e.review.status === "corrected" || e.review.partial) {
        compareMask("auto");
        if (e.review.source === "markup") {
          const boxes = e.review.roots.map(r => r.box);
          setCam({ box: [0,1,2,3].map(i => (i < 2 ? Math.min : Math.max)(...boxes.map(b => b[i]))), key: Date.now() });
          setFollow(false);
        }
      }
      setMsg(e.review.message ?? ({ checking: "Verifying mask changes...", corrected: "Updated segmentation and traces.",
        unchanged: "Outline checked. No change proposed.", unresolved: "Automatic review found uncertain margins." })[e.review.status]);
    }
    else if (e.type === "todos") setTodos(e.todos);
    else if (e.type === "step") setSteps((s) => [...s, e]);
    else if (e.type === "proposal") setGhost(e);
    else if (e.type === "stack") { setStackSel(stackCount.current++); setStacks((l) => [...l, e]); setSteps((s) => [...s, { type: "step", kind: "output", title: e.mode === "code" ? "Filters from the agent's own code" : `Filter stack: ${e.names.join(" + ")} (${e.mode})`, body: e.text, lang: e.sheet ? "stack:" + e.sheet : "" }]); }
    else if (e.type === "edit") {
      setGhost(null);
      setEditLog((l) => [...l, { ...e, n: l.length + 1, attempt: e.attempt != null ? e.attempt - 1 : l.filter((x) => x.status === "ok").length + (e.status === "ok" ? 1 : 0) }]);
    }
    else if (e.type === "attempt") {
      setAttempts((a) => [...a, e.result]);
      if (e.result.ai_mask || e.n === 1) {
        setGhost(null); setPlotHl(null); setHot(null); setFid(null); setStackSel(null);
        if (e.result.ai_mask) setOverlay("none");
        setSegFile("auto"); setShowCanals(true);
      }
      setShown(null); setSel(null); setView("xray"); setStackSel(null); setPlotHl(null);
    }
    else if (e.type === "images") setImages((m) => ({ ...m, [e.attempt]: e.images }));
    else if (e.type === "layers") setLayers((m) => ({ ...m, [e.attempt]: e.layers }));
    else if (e.type === "final") { setFinal(e); setPhase(e.result ? "done" : "error"); setStopping(false); setMsg(!e.result ? "No trace produced." : e.stopped ? "Analysis stopped. Showing what the agent had done so far." : e.result.verification_notes ? "Automatic review finished. Provisional findings are available." : e.result.review_status === "reviewed" ? "Review complete." : "Trace available without a completed review."); if (e.result?.verification_notes) { setSel(null); setShown(null); setTab("findings"); } else if (e.result && e.result.mask_review?.status !== "unresolved" && e.result.mask_review?.source !== "markup") setTab("findings"); }
    else if (e.type === "error") { setPhase("error"); setMsg(e.message); }
  }

  async function stop() {
    if (!meta) return;
    setStopping(true); setMsg("Stopping after the agent's current step…");
    try { if (!(await stopRun(meta.id)).stopping) setStopping(false); } catch (e) { setStopping(false); setMsg(String((e as Error).message)); }
  }

  function showPlot(i: number, item: number | null) {
    const f = frames[i];
    const p = f?.res && meta ? plotOf(f.res.text, meta.width, meta.height, CODE.has(f.call.tool)) : null;
    setTab("agent"); setSel(i); setShown(null); setView("xray"); setPlotHl(item);
    setCam({ box: p && item != null ? itemBox(p, item) : null, key: Date.now() });
  }

  function pickStep(i: number) { setPlotHl(null); setTab("agent"); setSel(i); setShown(null); setView("xray"); setCam({ box: frames[i]?.box ?? null, key: Date.now() }); }
  const followKey = cur ? `${cur.id}|${cur.box?.join()}|${sel}` : "";
  useEffect(() => {
    if (follow && cur && (phase === "running" || sel != null)) setCam({ box: cur.box, key: Date.now() });
  }, [followKey, follow]); // eslint-disable-line

  const canRun = !locked && (phase === "ready" || phase === "done" || phase === "error") && picked.length > 0;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (!mode || !meta || drawing || region || question || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.repeat || target?.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(target?.tagName ?? "")) return;
      const keys: Record<string, string> = { l: "Length", a: "Angle", r: "Rectangle", o: "Ellipse", c: "Circle", f: "Freehand", s: "Spline", w: "Livewire", p: "Pixel probe", n: "Arrow and note", e: "Erase annotation" };
      if (e.key.toLowerCase() === "v") { setAnnotationTool(""); return; }
      const item = ANNOTATION_TOOLS.find(x => x.label === keys[e.key.toLowerCase()]);
      if (!item || (item.calibrated && !meta.mm_per_px)) return;
      e.preventDefault(); setAnnotationTool(item.tool.toolName); setView("xray"); setAdjust(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode, meta, drawing, region, question]);

  if (!mode) return <main className="mode-page"><div className="mode-shell">
    <div className="mode-brand"><span className="dot" /> ENDO CANAL</div>
    <p className="mode-eyebrow">X-RAY WORKSPACE</p><h1>How would you like to work?</h1>
    <p className="mode-intro">Choose a workspace for the selected tooth. You can switch modes later.</p>
    <div className="mode-grid">
      <button className="mode-card" onClick={() => { sessionStorage.setItem("endo-mode", "analysis"); setMode("analysis"); setTab("agent"); }}>
        <span className="mode-icon" aria-hidden="true">⌁</span><span className="mode-card-title">Analysis mode <b>→</b></span><span>Review a selected tooth with the canal analysis agent, evidence and findings.</span><small>AGENT-ASSISTED REVIEW</small>
      </button>
      <button className="mode-card" onClick={() => { sessionStorage.setItem("endo-mode", "annotation"); setMode("annotation"); setTab("doctor"); }}>
        <span className="mode-icon" aria-hidden="true">✎</span><span className="mode-card-title">Annotation mode <b>→</b></span><span>Trace canals, mark root types and use image annotation tools.</span><small>CLINICIAN WORKSPACE</small>
      </button>
    </div><p className="mode-foot">Local case history stays available in both workspaces.</p>
  </div></main>;
  return (
    <div className="app">
      <header>
        <div className="brand"><span className="dot" />Endo<b>Canal</b> agent</div>
        <div className="case">{meta ? `${meta.width}×${meta.height}px · ${meta.mm_per_px ? `${meta.mm_per_px} mm/px` : "no pixel spacing"}` : "No study loaded"}</div>
        <button className="ghost" disabled={busy || phase === "running" || drawing || region} onClick={() => { setAnnotationTool(""); setMode(null); }}>Switch mode</button>
        <ServerStatus />
        <select className="history" aria-label="Case history" value="" onFocus={refreshHistory}
          disabled={busy || phase === "uploading"} onChange={e => location.assign(`?case=${e.target.value}`)}>
          <option value="" disabled>{archived ? "Archived" : "History"} {meta?.id.split("-")[0]}</option>
          {entries.map(x => <option key={x.id} value={x.id}>
            {new Date(x.started).toLocaleString()} / {x.id.split("-")[0]} / {x.mode}{x.id.includes("-") ? " (archive)" : ""}
          </option>)}
        </select>
        <button className="ghost" disabled={busy || phase === "running" || phase === "uploading"} onClick={() => fileRef.current?.click()}>Open X-ray</button>
        <input ref={fileRef} type="file" accept=".dcm,.jpg,.jpeg,.png" hidden onChange={(e) => onFile(e.target.files?.[0])} />
      </header>

      <main>
        <div className="stagewrap">
        <StatusBar frames={frames} todos={todos} running={phase === "running"} t0={times.t0} t1={times.t1} follow={follow} setFollow={setFollow} bounded={steps.some(s => s.title === "Orchestrator budget")}
          hint={phase === "done" ? (result?.verification_notes ? "Verification checklist ready" : result?.review_status === "reviewed" ? "Review complete" : "Trace only / review incomplete") : phase === "error" ? "Stopped" : phase === "ready" ? "Ready to analyse" : phase === "uploading" ? "Reading the X-ray" : meta ? "Select a tooth" : "Open an X-ray to start"} />
        <section className="stage"
          onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); onFile(e.dataTransfer.files[0]); }}>
          {meta && (
            <div className="viewtabs">
              <button className={view === "xray" || !tabImg ? "on" : ""} onClick={() => setView("xray")}>X-ray</button>
              {!question && tabs.map((t) => (
                <button key={t.name} className={view === t.name ? "on" : ""} onClick={() => setView(t.name)} title={t.caption}>{METHOD_NAMES[t.name] ?? t.name}</button>
              ))}
              {tabs.length > 0 && <span className="att">attempt {shownAttempt}</span>}
            </div>
          )}
          {meta ? (
            <div className="stagebody">
              <div className="tooth-picker-anchor">
                <button type="button" className="canvas-top-button" aria-haspopup="dialog" aria-expanded={toothPickerOpen} disabled={!picked.length || locked} onClick={() => setToothPickerOpen(v => !v)}>
                  {fdi ? `Tooth ${fdi} ▾` : "Tooth number ▾"}
                </button>
                {toothPickerOpen && <div className="tooth-picker-popover" role="dialog" aria-label="Choose tooth number" onKeyDown={e => { if (e.key === "Escape") setToothPickerOpen(false); }}>
                  <button className="tooth-picker-close" type="button" aria-label="Close tooth picker" onClick={() => setToothPickerOpen(false)}>×</button>
                  <ToothChart value={fdi} onChange={n => setFdi(n)} disabled={!picked.length || locked} />
                  <div className="seg3 tooth-projection" aria-label="Projection">
                    {["straight", "mesial", "distal"].map(p => <button key={p} type="button" disabled={locked} aria-pressed={proj === p} className={proj === p ? "on" : ""} onClick={() => setProj(p)}>{p}</button>)}
                  </div>
                  <button type="button" className="primary tooth-picker-done" onClick={() => setToothPickerOpen(false)}>Done</button>
                </div>}
              </div>
              {!question && <nav className="canvas-tools" aria-label="Canvas annotation tools">
                <button type="button" aria-label="Select tooth or pan (V)" title="Select tooth or pan (V)" aria-pressed={!annotationTool} disabled={drawing || region} onClick={() => setAnnotationTool("")}>↖ <kbd>V</kbd></button>
                {ANNOTATION_TOOLS.map(item => {
                  const keys: Record<string, string> = { Length: "L", Angle: "A", Rectangle: "R", Ellipse: "O", Circle: "C", Freehand: "F", Spline: "S", Livewire: "W", "Pixel probe": "P", "Arrow and note": "N", "Erase annotation": "E" };
                  const key = keys[item.label];
                  return <button type="button" key={item.label} aria-label={`${item.label}${key ? ` (${key})` : ""}`} title={`${item.group}: ${item.label}${key ? ` (${key})` : ""}${item.calibrated && !meta.mm_per_px ? " — pixel spacing required" : ""}`} aria-pressed={annotationTool === item.tool.toolName} disabled={drawing || region || (item.calibrated && !meta.mm_per_px)} onClick={() => { setAnnotationTool(item.tool.toolName); setView("xray"); setAdjust(false); }}>{item.label}<kbd>{key}</kbd></button>;
                })}
              </nav>}
              <Viewer meta={meta} selected={picked} outlines={contours?.outlines ?? outlines} pulp={contours?.pulp ?? pulp} result={showCanals ? result : null} showSeg={showSeg} maskOpacity={maskOpacity} segFile={segUrl} showCanals={showCanals}
                annotationTool={!question && !drawing && !region && !adjust ? annotationTool : ""}
                savedAnnotations={rec.annotations ?? []}
                onAnnotations={(annotations) => {
                  const current = useRec.getState().rec;
                  const previous = new Map((current.annotations ?? []).filter(item => item.annotationUID).map(item => [String(item.annotationUID), item]));
                  useRec.getState().setRec({ ...current, annotations: annotations.map(item => ({ ...previous.get(String(item.annotationUID ?? "")), ...item })) });
                }}
                stack={stackSel != null ? stacks[stackSel] : null} layer={layer} opacity={question && overlay === "apex" ? 1 : opacity} onPick={(id, mod) => onPick(id, mod || multi)}
                cam={cam} onUserCamera={() => setFollow(false)}
                focus={onFindings ? (fsel?.box ? { box: fsel.box, label: fsel.title } : null) : focused}
                marks={onFindings ? (showCanals ? found : []) : frames.slice(0, sel != null ? sel + 1 : undefined)}
                hot={hot ?? (onFindings ? fid : phase === "running" || sel != null ? cur?.id ?? null : null)}
                onMark={(id) => (onFindings ? pickFinding(id) : pickStep(frames.findIndex((f) => f.id === id)))}
                plot={meta && cur?.res && !onFindings ? plotOf(cur.res.text, meta.width, meta.height, CODE.has(cur.call.tool)) : null} plotHl={plotHl}
                live={sel != null || onFindings ? undefined : { ghost, flash: aiEdits.length ? aiEdits.at(-1)! : null }}
                handles={adjust && tab === "doctor" && result ? result.canals.map((c) => ({ id: c.id, points: rec.traces.find((t) => t.label === c.id)?.points ?? c.centreline })) : undefined}
                onTraceEdit={(id, path) => {
                  const keep = Math.max(1, Math.ceil(path.length / 30)), pts = path.filter((_, i) => i % keep === 0 || i === path.length - 1);
                  const r = useRec.getState().rec;
                  const previous = r.traces.find((t) => t.label === id);
                  setRec({ ...r, traces: [...r.traces.filter((t) => t.label !== id), { ...previous, points: pts, label: id }] });
                }}
                doctor={rec.traces.map((t) => t.points)} pins={question ? pins : undefined}
                draft={question ? [] : draft} drawing={!!question || drawing || region} closed={region}
                onPoint={(p) => {
                  if (!question && region && smart && meta) {
                    const pts = [...samPts, { p, l: neg ? 0 : 1 }]; setSamPts(pts);
                    samMask(meta.id, pts.map((x) => x.p), pts.map((x) => x.l)).then((polys) => {
                      const area = (q: Pt[]) => Math.abs(q.reduce((a, c, i) => a + c[0] * q[(i + 1) % q.length][1] - q[(i + 1) % q.length][0] * c[1], 0));
                      setDraft([...polys].sort((a, b) => area(b) - area(a))[0] ?? []); // ponytail: largest piece only
                    }).catch((e) => setMsg(String(e.message)));
                    return;
                  }
                  if (!question) { setDraft(d => [...d,p]); return; }
                  if (!sending && seconds > 0 && p[0]>=0 && p[1]>=0 && p[0]<meta.width && p[1]<meta.height)
                    setPins(prev => prev.length < 12 ? [...prev, {x:p[0], y:p[1], kind:pinKind}] : prev);
                }} />
              {!onFindings && <Bubbles frames={frames} running={phase === "running"} />}
              {tabImg && (
                <figure className="maptab">
                  <img src={tabImg.url} alt={tabImg.caption} />
                  <figcaption>{tabImg.caption}</figcaption>
                </figure>
              )}
            </div>
          ) : (
            <div className="drop" onClick={() => fileRef.current?.click()}>
              <div className="big">Drop a periapical X-ray</div>
              <div>DICOM, JPEG or PNG · Analyse sends preview images to your AI model; quick trace stays on this machine</div>
            </div>
          )}
          {meta && !tabImg && !question && (
            <>
              <div className="hint">{phase === "select" ? "Click a tooth" : msg}</div>
              <div className="toggles">
                <ToolGroup label="Selection">
                <button className={multi ? "on" : ""} onClick={() => setMulti(!multi)} title="On: each click adds or removes a mask (same as shift/ctrl+click)">Multi-select{picked.length > 1 ? ` (${picked.length})` : ""}</button>
                </ToolGroup>
                <ToolGroup label="Show">
                <button className={showSeg ? "on" : ""} onClick={() => setShowSeg(!showSeg)}>Segmentation</button>
                {showSeg && <details className="mask-popover"><summary aria-label="Mask display and editing options" title="Mask display and editing options">Mask options ⋯</summary>
                  <div className="mask-popover-panel" role="group" aria-label="Mask display and editing">
                    <label>Mask source
                {showSeg && (
                  <select className="segsrc" value={source} disabled={region} onChange={(e) => { setSegFile(e.target.value); if (e.target.value === "diff") setStackSel(null); }}
                    title="refined = model + GMM fusion (used for analysis); changes: green = became pulp, red = lost pulp, yellow = other">
                    <option value="mask.png">{original ? "Original mask" : edits ? "Doctor mask" : "Refined mask"}</option>
                    <option value="mask_model.png">model only</option>
                    <option value="mask_changes.png">changes</option>
                    {(result?.ai_mask || corrected) && <option value="mask_ai.png">{audit?.source === "markup" ? "Marked draft" : "AI correction"}</option>}
                    {corrected && <option value="diff">Mask changes</option>}
                  </select>
                )}
                    </label>
                    <label>Opacity <input type="range" min="0.1" max="1" step="0.05" value={maskOpacity} onChange={e => setMaskOpacity(+e.target.value)} aria-label="Mask opacity" /></label>
                    <button type="button" className="ghost" disabled={locked || busy} onClick={() => setTab("doctor")}>Edit mask</button>
                    <small>Paint edits and undo controls are in the clinician panel.</small>
                  </div>
                </details>}
                <button className={showCanals ? "on" : ""} onClick={() => setShowCanals(!showCanals)}>Canals</button>
                </ToolGroup>
                {attLayers.length > 0 && (
                  <ToolGroup label="Image overlay">
                  <span className="ovctl" title={layer?.caption ?? "no overlay"}>
                    <select value={overlay === "auto" ? attLayers[0].name : overlay} onChange={(e) => setOverlay(e.target.value)}>
                      <option value="none">overlay: none</option>
                      {attLayers.map((l) => <option key={l.name} value={l.name}>overlay: {METHOD_NAMES[l.name] ?? l.name}</option>)}
                    </select>
                    <input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)}
                      disabled={!layer} aria-label="overlay opacity" />
                  </span>
                  </ToolGroup>
                )}
                <span className="keys">click: select tooth · shift+click: join piece · drag: pan · wheel/right: zoom · shift+drag: window</span>
              </div>
              <div className="legend">
                <i className="visible" />visible canal <i className="cand" />candidate <i className="fbk" />fast break{result?.canals.some((c) => c.paired) && <><i className="two" />possible 2 canals</>}
                <span className="pbar"><b style={{ background: PLASMA_CSS }} /><small>0</small> canal probability <small>1</small></span>
              </div>
            </>
          )}
        </section>
        {question && <section className="askmask" aria-label="Mask feedback">
          <div className="asktop"><strong role="status">Do you see a problem with the mask?</strong>
            <span>Auto-resume in {seconds}s</span></div>
          <div className="asktime"><i style={{width: `${seconds/30*100}%`}} /></div>
          <div className="asktools">
            <button aria-pressed={pinKind === "missing"} onClick={() => setPinKind("missing")}>+ Missing</button>
            <button aria-pressed={pinKind === "excess"} onClick={() => setPinKind("excess")}>- Excess</button>
            <button disabled={!pins.length || sending} onClick={() => setPins(p=>p.slice(0,-1))}>Undo</button>
            {attLayers.some(l => l.name === "apex") && <button aria-pressed={overlay === "apex"}
              onClick={() => setOverlay(v=>v === "apex" ? "none" : "apex")}>
              {overlay === "apex" ? "Original X-ray" : "Apex filter"}</button>}
            <button aria-pressed={showSeg} onClick={() => setShowSeg(v=>!v)}>{showSeg ? "Hide mask" : "Show mask"}</button>
            <button aria-pressed={showCanals} onClick={() => setShowCanals(v=>!v)}>{showCanals ? "Hide canals" : "Show canals"}</button>
          </div>
          <div className="askfoot">
            <span>{answerError || (pins.length === 12 ? "12 pins added. Undo to replace a pin." : "Choose a tool and click the X-ray. The agent draws the correction.")}</span>
            <button disabled={sending || !seconds} onClick={() => respond("skip")}>{pins.length ? "Discard & skip" : "Skip"}</button>
            <button className="primary" disabled={sending || !seconds} onClick={() => respond(pins.length ? "marked" : "clear")}>
              {sending ? "Resuming..." : pins.length ? `Send ${pins.length} & resume` : "Looks good"}</button>
          </div>
        </section>}
        {meta && !question && <Strip frames={frames} cur={cur} meta={meta} attempts={attempts} running={phase === "running"} sel={sel} setSel={setSel} pick={pickStep} setHot={setHot} steps={steps} />}
        </div>

        <aside>
          <details className="workflow-stack" open>
            <summary>Case workflow <span>{meta ? `${picked.length ? "Tooth selected" : "Select a tooth"}` : "Open an X-ray"}</span></summary>
            <ol>
              <li className={!meta ? "current" : "done"}><button onClick={() => fileRef.current?.click()}>Open case</button><small>{meta ? "Image loaded" : "DICOM, JPEG or PNG"}</small></li>
              <li className={meta && !picked.length ? "current" : picked.length ? "done" : ""}><button disabled={!meta} onClick={() => setView("xray")}>Select tooth</button><small>{picked.length ? `${picked.length} selected` : "Choose one tooth"}</small></li>
              <li className={phase === "running" ? "current" : result ? "done" : ""}><button disabled={!picked.length} onClick={() => setTab(mode === "analysis" ? "agent" : "doctor")}>{mode === "analysis" ? "Analyse" : "Annotate"}</button><small>{phase === "running" ? "Agent working" : result ? `${result.canal_count} canals found · review` : mode === "analysis" ? "Run selected tooth" : "Trace canals and roots"}</small></li>
              <li className={result && result.review_status !== "reviewed" ? "current" : result?.review_status === "reviewed" ? "done" : ""}><button disabled={!result} onClick={() => setTab(result ? "findings" : "doctor")}>Review</button><small>{result?.review_status === "reviewed" ? "Reviewed" : result ? "Clinician review needed" : "Check traces and masks"}</small></li>
              <li><button disabled={!meta} onClick={() => setTab("doctor")}>Save annotations</button><small>{rec.annotations?.length ?? 0} image marks · {rec.traces.length} canal traces</small></li>
            </ol>
          </details>
          <div className="setup">
            {mode === "analysis" && <><label className="askoption" title="Pause once on the X-ray for up to 30 seconds">
              <input type="checkbox" checked={askOutline} disabled={locked} onChange={e=>setAskOutline(e.target.checked)} />
              Ask on canvas
            </label>
            <button className="primary" disabled={!canRun} onClick={() => start("agent")}>
              {phase === "running" ? <span className="spin" /> : null}Analyse
            </button>
            {phase === "running" && <button className="stop" disabled={stopping} onClick={stop} title="End the analysis after the agent's current step; the traces so far are kept">{stopping ? "Stopping…" : "Stop"}</button>}
            <button className="link" disabled={!canRun} onClick={() => start("quick")} title="Recompute canals from the selected base mask in a new run, using all local filters">{result ? "Redraw traces" : "Quick trace"}</button>
            </>}
          </div>
          {mode === "analysis" && meta && !archived && !meta.public && (
            <label className="consent">
              <input type="checkbox" checked={consent} disabled={phase === "running"} onChange={(e) => setConsent(e.target.checked)} />
              <span>Send a crop of this tooth to Google Gemini for a second opinion on this case. Google's free tier may keep and review it and is not cleared for clinical use. Off = Gemini sees nothing.</span>
            </label>
          )}

          <div className="tabs">
            <button className={tab === "agent" ? "on" : ""} onClick={() => setTab("agent")}>Agent {phase === "running" && <span className="live">live</span>}</button>
            <button className={tab === "findings" ? "on" : ""} onClick={() => setTab("findings")} disabled={!result}>Findings</button>
            <button className={tab === "doctor" ? "on" : ""} onClick={() => setTab("doctor")} disabled={!meta || locked}>Doctor</button>
          </div>

          {cycles.length > 0 && tab !== "doctor" && <section className="maskcheck">
            <strong>Mask correction ? {cycles.length} {cycles.length === 1 ? "cycle" : "cycles"}</strong>
            {cycles.map((cycle, i) => <details key={i}>
              <summary>{i+1}. {cycle.outcome ?? (phase === "running" ? cycle.label : "No result recorded")}</summary>
              <div>{cycle.label}</div>
              {cycle.code && <pre style={{whiteSpace:"pre-wrap", overflowWrap:"anywhere", maxHeight:220, overflow:"auto"}}>{cycle.code}</pre>}
            </details>)}
            {final?.result?.verification_notes && <button className="link" onClick={() => {
              setShown(null); setSel(null); setTab("findings");
            }}>View provisional findings</button>}
          </section>}
          {!audit && final?.result && !final.result.ai_mask && tab !== "doctor" && (
            <div className="maskcheck">Original segmentation displayed. No AI mask change recorded for this run.</div>
          )}
          {audit && tab !== "doctor" && (
            <section className="maskcheck" data-state={audit.status} aria-label="Segmentation review">
              <strong aria-live="polite">Segmentation / {({ checking: "checking root outlines", corrected: "corrected and retraced",
                unchanged: "checked, unchanged", unresolved: audit.partial ? "partially corrected" : "uncertain margins" })[audit.status]}</strong>
              {audit.message && <div>{audit.message}</div>}
              {audit.draft_url && <div>
                <a href={audit.draft_url} target="_blank" rel="noreferrer">View proposed mask changes</a>
                <div>Draft only. Green shows additions and red shows removals. Traces use the original mask.</div>
              </div>}
              {latestMask && <div className="maskcompare">
                {([["mask.png", "Before"], ["mask_ai.png", "After"], ["diff", "Changes"]] as const).map(([key, label]) =>
                  <button key={key} aria-pressed={showSeg && source === key} onClick={() => compareMask(key)}>{label}</button>)}
                <span>+{latestMask.added} px</span><span>-{latestMask.removed} px</span>
              </div>}
              {audit.roots.map(r => <details key={r.root}>
                <summary>Root {r.root} / {r.action}{r.change && (audit.status === "corrected" || audit.partial) ? " / " + r.change : ""}</summary>
                {r.gap != null && <div>Film-only tip estimate / {r.gap} px outside the original mask</div>}
                {r.evidence && r.evidence !== r.reason && <div>{r.evidence}</div>}
                <div>{r.reason}</div>
                {r.automatic_url && <a href={r.automatic_url} target="_blank" rel="noreferrer">
                  <img style={{width: "100%"}} src={r.automatic_url} alt={`Root ${r.root} automatic alternative`} />
                  Additional automatic proposal in green
                </a>}
                {r.refined_url && <a href={r.refined_url} target="_blank" rel="noreferrer">
                  <img style={{width: "100%"}} src={r.refined_url} alt={`Root ${r.root} code proposal`} />
                  Agent code proposed {r.refined_pixels} green pixels for review.
                </a>}
                {r.flood && <div>Flood fill / {r.flood}</div>}
                {r.flood_url && <a href={r.flood_url} target="_blank" rel="noreferrer">
                  <img style={{width: "100%"}} src={r.flood_url} alt={`Root ${r.root} flood fill proposal`} />
                  Green shows the proposal. Cyan shows the original outline.
                </a>}
                {r.outline_url && <button className="link" onClick={() => {
                  setView("xray"); setSegFile("auto"); setShowSeg(false); setStackSel(null);
                  setOverlay(`Root ${r.root} outline`); setCam({ box: r.box, key: Date.now() });
                }}>Show outline filter on X-ray</button>}
                {r.map_url && <div>
                  <a href={r.map_url} target="_blank" rel="noreferrer">
                    <img style={{width: "100%"}} src={r.map_url} alt={`Root ${r.root} deformation and filter maps`} />
                    Open deformation and filter maps
                  </a>
                  {r.outline_url && <div>Bright arcs show edges near the original outline. Gaps are inconclusive.</div>}
                  <div>Cyan shows the original outline. Yellow arrows suggest shifts toward nearby edges.</div>
                </div>}
                <button className="link" onClick={() => { setView("xray"); setCam({ box: r.box, key: Date.now() }); }}>Zoom to tip</button>
              </details>)}

            </section>
          )}
          {tab === "agent" ? (
            <div className="feed">
              {phase === "error" && <div className="err">{msg}</div>}
              <section className="agent-overview" aria-label="Agent progress">
                <div className="agent-overview-head"><strong>Review progress</strong><span className={`agent-state ${phase === "running" ? "active" : ""}`}>{phase === "running" ? "Running" : phase === "error" ? "Needs attention" : final?.result?.review_status === "reviewed" ? "Reviewed" : final ? "Incomplete" : "Ready"}</span></div>
                <p role="status" aria-live="polite">{phase === "running" ? (todos.find(t => t.status === "in_progress")?.content || "Preparing the review") : msg || "Select a tooth and start an analysis."}</p>
                {steps.some(s => s.title === "Orchestrator budget") && <p className="agent-budget">Maximum 10 minutes · 36 review turns · 24 agent code runs</p>}
                {steps.filter(s => s.title.startsWith("Supervisor ")).slice(-1).map((s, i) => <div className="agent-supervisor" key={i}><strong>{s.title}</strong><span>{s.body}</span></div>)}
              </section>
              {todos.length > 0 && (
                <div className="plan">
                  {todos.map((t, i) => <div key={i} className={`todo ${t.status}`}><span />{t.content}</div>)}
                </div>
              )}
              {attempts.length > 0 && (
                <div className="attempts">
                  {attempts.map((a, i) => (
                    <button key={i} className={(shown ?? attempts.length - 1) === i ? "on" : ""} onClick={() => { setSel(null); setShown(i); setSegFile("auto"); setStackSel(null); }}
                      title={`${a.canal_count} canals, ${a.hidden_search?.accepted ?? 0} hidden`}>
                      #{i + 1} · {a.canal_count}c{a.hidden_search?.accepted ? ` +${a.hidden_search.accepted}h` : ""}
                    </button>
                  ))}
                  {shown != null && <button className="link" onClick={() => setShown(null)}>latest</button>}
                </div>
              )}
              {stacks.length > 0 && (
                <div className="stackbar" title="the agent's stacked filters, drawn over the X-ray (cyan lines = its candidates S1, S2 ...)">
                  <span>Enhanced views on the X-ray:</span>
                  {stacks.map((st, i) => (
                    <button key={i} className={stackSel === i ? "primary" : "ghost"} onClick={() => setStackSel(stackSel === i ? null : i)}
                      title={st.layer?.caption ?? st.text}>View {i + 1}</button>
                  ))}
                  {stackSel != null && <button className="link" onClick={() => setStackSel(null)}>hide</button>}
                </div>
              )}
              {steps.filter((s) => s.title === "warning" || s.title === "Incomplete review").map((s, i) => <div key={`w${i}`} className="warn">{s.body}</div>)}
              {meta && <CodeRuns frames={frames} meta={meta} cur={cur} hl={plotHl} show={showPlot} />}
              {meta && <StepList frames={frames} cur={cur} meta={meta} pick={pickStep} setHot={setHot} />}
              {steps.length > 0 && <details className="logs"><summary>Code and logs</summary>
              {aiEdits.length > 0 && (
                <div className="editlist" title="every edit the AI tried; click to see the result after it">
                  {aiEdits.map((e) => (
                    <button key={e.n} className={`${e.status === "ok" ? "" : "bad"} ${shown === e.attempt ? "on" : ""}`}
                      onClick={() => { setSel(null); setShown(e.attempt < attempts.length ? e.attempt : null); setSegFile("auto"); }}>
                      {e.n}. {e.tool} {e.canal_id ?? ""} — {e.status === "ok" ? "done" : e.text.replace(/^Rejected: /, "refused: ").slice(0, 90)}
                    </button>
                  ))}
                </div>
              )}
              {steps.map((s, i) => <StepCard key={i} s={s} />)}
              </details>}
              {!steps.length && phase !== "error" && phase !== "running" && <div className="empty">{meta ? "Press Analyse. Each thing the agent does appears under the X-ray as it happens." : ""}</div>}
            </div>
          ) : tab === "doctor" && meta ? (
            <DoctorPanel key={meta.id} id={meta.id} rec={rec} setRec={setRec} draft={draft} setDraft={setDraft} drawing={drawing} setDrawing={setDrawing} mask={mask} adjust={adjust} setAdjust={setAdjust} annotationMode={true} tool={annotationTool} setTool={(name) => { setAnnotationTool(name); if (name) { setView("xray"); setAdjust(false); } }} calibrated={!!meta.mm_per_px} />
          ) : result ? (
            <Findings r={result} meta={meta!} items={found} sel={fid} pick={pickFinding} setHot={setHot} final={final} />
          ) : null}
        </aside>
      </main>
    </div>
  );
}

function StepCard({ s }: { s: Step }) {
  const icon = { say: "◆", write: "✎", edit: "±", run: "▶", output: "↳", read: "◌", tool: "◌" }[s.kind];
  if (s.kind === "say") return <div className="say">{s.body}</div>;
  const sheet = s.lang.startsWith("stack:") ? s.lang.slice(6) : "";
  const open = s.kind === "run" || s.kind === "edit" || !!sheet;
  if (s.kind === "read") return <div className="step read line"><span className="ic">{icon}</span>{s.title}</div>;
  return (
    <details className={`step ${s.kind}`} open={open}>
      <summary><span className="ic">{icon}</span>{s.title || s.kind}{s.kind === "write" && <em>{s.body.split("\n").length} lines</em>}</summary>
      {sheet && <img className="stacksheet" src={sheet} alt="tooth, stacked filters, candidate lines" />}
      <pre className={sheet ? "" : s.lang}>{s.lang === "diff" ? s.body.split("\n").map((l, i) => <span key={i} className={l[0] === "+" ? "add" : l[0] === "-" ? "del" : ""}>{l + "\n"}</span>) : s.body}</pre>
    </details>
  );
}

/** 0..100 as a ring in the finding's colour */
function Ring({ pct, label }: { pct: number; label: string }) {
  return (
    <span className="ring" role="img" aria-label={`${label} ${pct}%`} title={label}>
      <svg viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="15.9" /><circle className="val" cx="18" cy="18" r="15.9" pathLength={100} strokeDasharray={`${pct} 100`} /></svg>
      <b>{pct}<small>%</small></b>
    </span>
  );
}

/** Schneider angle on a straight / moderate / severe track (breaks at 5 and 20 degrees, scale ends at 45) */
function Curve({ deg }: { deg: number }) {
  const word = deg < 5 ? "straight" : deg <= 20 ? "moderate" : "severe";
  return (
    <span className="curve">
      <span className="track"><i style={{ left: `${Math.min(100, (deg / 45) * 100)}%` }} /></span>
      <small>{Math.round(deg)}° {word}</small>
    </span>
  );
}

const KINDS: [string, string][] = [["two", "possible 2 canals"], ["accepted", "visible"], ["hidden", "hidden"], ["maybe", "to confirm"], ["break", "fades out"]];
const SEEN_ICONS: Record<string, string> = { "root canal filling": "▮", filling: "◧", crown: "♛", "possible apical radiolucency": "◎" };

/** one finding: thumbnail + a plain line; click zooms the X-ray to it, the numbers stay under Details */
function FindingCard({ f, meta, r, sel, pick, setHot, children }: {
  f: Finding; meta: Meta; r: Result; sel: string | null; pick: (id: string | null) => void; setHot: (id: string | null) => void; children?: React.ReactNode;
}) {
  const on = f.id === sel;
  return (
    <div className={`fcard ${f.status} ${on ? "on" : ""}`} data-fid={f.id} onMouseEnter={() => setHot(f.id)} onMouseLeave={() => setHot(null)}>
      <button className="fmain" aria-pressed={on} onClick={() => pick(on ? null : f.id)} onFocus={() => setHot(f.id)} onBlur={() => setHot(null)}
        title={on ? "back to the whole tooth" : "show on the X-ray"}>
        <span className="fthumb"><Thumb box={f.box} meta={meta} result={r} tried={f.status === "maybe" ? f.line : null} /><i>{f.n}</i></span>
        <span className="cardtext"><b>{f.title}</b><span>{f.note}</span>{f.deg != null && <Curve deg={f.deg} />}</span>
        {f.pct != null && <Ring pct={f.pct} label={f.status === "maybe" ? "probability" : "confidence"} />}
      </button>
      {children && <details><summary>Details</summary>{children}</details>}
    </div>
  );
}

const union = (items: Finding[]) => {
  const b = items.flatMap((x) => (x.box ? [x.box] : []));
  return b.length ? [Math.min(...b.map((x) => x[0])), Math.min(...b.map((x) => x[1])), Math.max(...b.map((x) => x[2])), Math.max(...b.map((x) => x[3]))] : null;
};

function Findings({ r, meta, items, sel, pick, setHot, final }: {
  r: Result; meta: Meta; items: Finding[]; sel: string | null; pick: (id: string | null) => void; setHot: (id: string | null) => void;
  final: { run_id?: string; script: string; search_log: string; plan?: string } | null;
}) {
  const caseId = meta.id;
  const box = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false);
  const i = items.findIndex((x) => x.id === sel);
  useEffect(() => {
    if (sel) box.current?.querySelector(`[data-fid="${sel}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);
  useEffect(() => {
    if (!playing) return;
    if (i >= items.length - 1) { setPlaying(false); return; }
    const t = setTimeout(() => pick(items[i + 1].id), 2500);
    return () => clearTimeout(t);
  }, [playing, i, items]); // eslint-disable-line
  const go = (d: number) => { setPlaying(false); pick(items[Math.min(items.length - 1, Math.max(0, i + d))].id); };
  const play = () => {
    if (playing) { setPlaying(false); return; }
    if (i < 0 || i >= items.length - 1) pick(items[0].id);
    setPlaying(true);
  };
  const card = (id: string, children?: React.ReactNode) => {
    const f = items.find((x) => x.id === id);
    return f && <FindingCard key={id} f={f} meta={meta} r={r} sel={sel} pick={(x) => { setPlaying(false); pick(x); }} setHot={setHot}>{children}</FindingCard>;
  };
  const [fb, setFb] = useState<"" | "correct">("");
  const [corr, setCorr] = useState({ canal_count: "", vertucci_type: "", working_length_mm: "" });
  const [comment, setComment] = useState("");
  const [sent, setSent] = useState("");
  const curv = (a: number) => (a < 5 ? "straight" : a <= 20 ? "moderate" : "severe");
  const seen = Object.entries(r.findings ?? {}).filter(([, v]) => v === true).map(([k]) => k === "apical_periodontitis" ? "possible apical radiolucency" : k.replace(/_/g, " "));

  async function send(verdict: "approve" | "correct") {
    const c = Object.fromEntries(Object.entries(corr).filter(([, v]) => v !== "").map(([k, v]) => [k, k === "vertucci_type" ? v : +v]));
    try { setSent((await sendFeedback(caseId, verdict, verdict === "correct" ? c : {}, comment, final?.run_id)).message); } catch (e) { setSent(String((e as Error).message)); }
  }

  return (
    <div className="findings" ref={box}>
      {r.verification_notes && <details className="step plan" open><summary>Provisional canal review</summary>
        <pre>{r.verification_notes}</pre></details>}
      {!r.verification_notes && r.review_status !== "reviewed" && <p className="err">{r.review_status === "pending_retrace"
        ? "Mask changed without a successful retrace. These paths belong to the previous mask."
        : "No completed AI review recorded for this trace."}</p>}
      {items.length > 0 && (
        <div className="fwalk" role="group" aria-label="walk through the findings">
          <button className="tbtn" onClick={() => go(-1)} aria-label="previous finding">⏮</button>
          <button className="tbtn" onClick={play} aria-label={playing ? "pause" : "play"}>{playing ? "⏸" : "▶"}</button>
          <button className="tbtn" onClick={() => go(1)} aria-label="next finding">⏭</button>
          <span aria-live="polite">{i < 0 ? `${items.length} finding${items.length > 1 ? "s" : ""} on the X-ray` : `Finding ${i + 1} of ${items.length}`}</span>
          {i >= 0 && <button className="follow" onClick={() => { setPlaying(false); pick(null); }}>Whole tooth</button>}
        </div>
      )}
      <div className="hero">
        <button className="heroimg" onClick={() => { setPlaying(false); pick(null); }} title="show the whole tooth">
          <Thumb box={union(items)} meta={meta} result={r} />
        </button>
        <div className="herotext">
          <small>FDI {r.fdi ?? "—"} · {r.projection} view</small>
          <b>{r.tooth ?? "Selected tooth"}</b>
          <div className="stats">
            <span><b>{r.root_count}</b>root{r.root_count === 1 ? "" : "s"}</span>
            <span><b>{r.canal_count}</b>canal{r.canal_count === 1 ? "" : "s"}</span>
            {r.tooth_length_mm != null && <span><b>{r.tooth_length_mm}</b>mm long</span>}
          </div>
          <div className="kinds">
            {KINDS.map(([k, word]) => {
              const of = items.filter((x) => x.status === k);
              return of.length > 0 && (
                <button key={k} className={k} onClick={() => { setPlaying(false); pick(of[(of.findIndex((x) => x.id === sel) + 1) % of.length].id); }}>
                  {of.length} {word}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {r.canal_count_probability && (
        <div className="block">
          <h4>Number of canals - probability</h4>
          {Object.entries(r.canal_count_probability.distribution).map(([n, p]) => (
            <div className="cbar" key={n}>
              <span>{n} canals</span>
              <div><i style={{ width: `${p}%` }} /><em style={{ left: `${r.canal_count_probability!.prior[n] ?? 0}%` }} title="literature prevalence" /></div>
              <b>{p}%</b><u>prevalence {r.canal_count_probability!.prior[n] ?? "<1"}%</u>
            </div>
          ))}
          <p className="dimnote">{r.canal_count_probability.basis}. Estimate from this view + literature prevalence, not a measured accuracy.</p>
        </div>
      )}
      {r.roots.map((root) => (
        <div className="root" key={root.root}>
          <div className="rh">Root {root.root} · {root.name}<span>Vertucci {root.vertucci_type ?? "—"} ({root.configuration})</span></div>
          <div className="rclass">
            <span>{root.form}</span><span>{root.curvature} curvature ({root.max_schneider_deg}°)</span>
            <span>{root.shape}</span>
            {r.canals.filter((c) => c.root === root.root && c.paired).map((c) => <span key={c.id} className="warn" title="The dark band is double width with two dark lines inside. An oval or C-shaped canal can look the same.">{c.id}: possible two canals close together - check with an angled view or CBCT</span>)}
            {root.dilaceration && <span className="warn">dilaceration {root.dilaceration.deg}°{root.dilaceration.at_mm != null ? ` at ${root.dilaceration.at_mm} mm` : ""}</span>}
          </div>
          {r.canals.filter((c) => c.root === root.root).map((c) => card(`c:${c.id}`, <>
              <dl>
                <dt>canal</dt><dd>{c.length_mm ?? `${c.length_px}px`}<u>mm</u></dd>
                <dt>working length</dt><dd>{c.working_length_est_mm ?? "—"}<u>mm</u></dd>
                <dt>curvature</dt><dd>{c.schneider_deg}°<u>{curv(c.schneider_deg)}</u></dd>
                <dt>confidence</dt><dd title={c.confidence_basis}>{c.confidence_pct ?? Math.round(c.confidence * 100)}<u>%</u></dd>
                <dt>probability</dt><dd>{c.probability != null ? c.probability.toFixed(2) : "—"}</dd>
              </dl>
              <div className="ratios">
                <span>length / root {c.length_ratio ?? "—"}</span>
                <span>width / root {c.width_ratio ?? "—"} (apical {c.width_ratio_apical ?? "—"})</span>
                {c.narrow && <span className="warn">narrow - possible calcification</span>}
              </div>
              <div className="meths">{c.methods.map((m) => <span key={m}>{METHOD_NAMES[m] ?? m}</span>)}</div>
          </>))}
          {!root.canals.length && <div className="warn">No canal found in this root.</div>}
        </div>
      ))}

      {items.some((x) => !x.id.startsWith("c:")) && <h4 className="fhead">To double-check</h4>}
      {r.canals.filter((c) => c.paired).map((c) => card(`p:${c.id}`))}
      {r.hidden_search.rejected.map((x, k) => card(`r:${k}`,
        <p>Seen by: {x.methods.map((m) => METHOD_NAMES[m] ?? m).join(" + ") || "—"}
          {x.length_mm != null ? ` · ${x.length_mm} mm long` : ""}{x.from_orifice_mm != null ? ` · starts ${x.from_orifice_mm} mm from the orifice` : ""}</p>))}
      {r.fast_breaks.map((f, k) => card(`f:${k}`, <p>Fast break: {f.kind}</p>))}

      <details className="block">
        <summary>How the hidden-canal search ran</summary>
        <p>{r.hidden_search.methods_run.map((m) => METHOD_NAMES[m] ?? m).join(", ")}{r.hidden_search.enhance !== "none" ? ` · ${r.hidden_search.enhance}` : ""} — {r.hidden_search.candidates} candidates, {r.hidden_search.accepted} confirmed by ≥{r.hidden_search.min_agree} technique families, {r.hidden_search.rejected.length} unconfirmed candidates (thin traces, coloured by probability).</p>
      </details>

      <div className="block">
        <h4>Also seen on this tooth</h4>
        {seen.length ? <div className="seen">{seen.map((x) => <span key={x}><i aria-hidden="true">{SEEN_ICONS[x] ?? "●"}</i>{x}</span>)}</div>
          : <p>no filling, crown, root filling or apical lesion segmented</p>}
      </div>
      {(r.notes.length > 0 || (r.method?.length ?? 0) > 0) && (
        <div className="block notes">
          {r.notes.map((n, i) => <p key={i}>{n}</p>)}
          {r.method?.map((m, i) => <p key={`m${i}`} className="method">{m}</p>)}
        </div>
      )}
      {final?.plan && !r.verification_notes && <details className="step plan" open><summary>Operation plan (AI endodontist, not validated)</summary><pre>{final.plan}</pre></details>}
      {final?.search_log && <details className="step"><summary>Search log</summary><pre>{final.search_log}</pre></details>}
      {final?.script && <details className="step"><summary>Code used</summary><pre className="python">{final.script}</pre></details>}
      <p className="disclaimer">Hidden canals are candidates from one 2-D view. Working length is a planning estimate — confirm with an apex locator / radiograph.</p>

      {final && <a className="export" href={`/api/cases/${final.run_id ?? caseId}/report.pdf`} download>Export report (PDF)</a>}
      {final && r.review_status !== "pending_retrace" && !caseId.includes("-") && <div className="feedback">
        {sent ? <div className="sent">{sent}</div> : fb === "" ? (
          <>
            <button className="primary" onClick={() => send("approve")}>Approve</button>
            <button className="ghost" onClick={() => setFb("correct")}>Correct…</button>
          </>
        ) : (
          <div className="correct">
            <input placeholder="canals" value={corr.canal_count} onChange={(e) => setCorr({ ...corr, canal_count: e.target.value })} />
            <select value={corr.vertucci_type} onChange={(e) => setCorr({ ...corr, vertucci_type: e.target.value })}>
              <option value="">Vertucci</option>{["I", "II", "III", "IV", "V", "VI", "VII", "VIII"].map((v) => <option key={v}>{v}</option>)}
            </select>
            <input placeholder="WL mm" value={corr.working_length_mm} onChange={(e) => setCorr({ ...corr, working_length_mm: e.target.value })} />
            <textarea placeholder="What did the agent miss?" value={comment} onChange={(e) => setComment(e.target.value)} />
            <button className="primary" onClick={() => send("correct")}>Teach the agent</button>
          </div>
        )}
      </div>}
    </div>
  );
}
