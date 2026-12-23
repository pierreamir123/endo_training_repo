import { useEffect, useMemo, useRef, useState } from "react";
import Viewer, { PLASMA_CSS } from "./Viewer";
import Bubbles from "./Bubbles";
import CodeRuns from "./CodeRuns";

const CODE = new Set(["execute", "write_file", "edit_file"]);  // code output is drawn only when the code says so (PLOT lines)
import { itemBox, plotOf } from "./plot";
import { answerOutline, type OutlineMark, listCases, reopen, replay as replayRun, type Entry, type Recorded, getStatus, run, stopRun, paintMask, samMask, select, undoMask, upload, reconcileAnnotations, saveDoctor, type Pt, type Status, type Layer, type Meta, type Step } from "./api";
import { history, useRec } from "./store";
import { closeDraft, forget, isDirty, keep, recall, saveRecord } from "./record";
import { clearRun, patchRun, receiveRun, useRun, type Phase } from "./state/run";
import { lines as buildLines, type Source } from "./lines";
import ToothChart from "./ToothChart";
import { ANNOTATION_TOOLS } from "./annotationTools";
import { agentName, byAgent, bounds, findings as buildFindings, frames as buildFrames } from "./frames";
import { StatusBar, StepList, Strip } from "./Activity";
import Icon from "./shell/Icon";
import Menu from "./shell/Menu";
import ToolRail from "./shell/ToolRail";
import { DoctorPanel, type DoctorSection, type MaskTool } from "./workspace/DoctorPanel";
import CanalsPanel from "./panels/CanalsPanel";
import { METHOD_NAMES } from "./methodNames";

const SOURCES: [Source, string][] = [["tracer", "Tracer"], ["agent", "Agent"], ["dentist", "Dentist"], ["refused", "Refused"]];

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
  const bad = down ? "App server not answering" : s && !s.docker ? "Docker stopped" : s && !s.llm ? "No agent model" : "";
  return (
    <Menu className="ghost" name="Server status" label={<><i className={`dot ${bad ? "bad" : s ? "ok" : ""}`} aria-hidden="true" /><span role="status">{bad || (s ? "Servers ready" : "Checking servers")}</span></>}>
      {down || !s ? <p>{down ? "Start the app server again, then reload this page." : "Checking servers"}</p> : <dl className="keys">
        <dt>Docker</dt><dd>{s.docker ? "running" : "stopped: start Docker Desktop to analyse"}</dd>
        <dt>Agent model</dt><dd>{s.llm || "not set (REVIEW_MODEL in .env)"}</dd>
        <dt>Gemini</dt><dd>{s.gemini ? "key set. It sees a patient case only when you tick the consent box for it" : "no key"}</dd>
      </dl>}
    </Menu>
  );
}

export default function App() {
  const { phase, msg, stopping, t0, t1, todos, steps, evs, attempts, images, layers, ghost, edits: aiEdits, stacks, maskCheck, question, final } = useRun();
  const setPhase = (phase: Phase) => patchRun({ phase }), setMsg = (msg: string) => patchRun({ msg });
  const [annotationTool, setAnnotationTool] = useState("");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [askOutline, setAskOutline] = useState(false);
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
  const [plotHl, setPlotHl] = useState<number | null>(null);  // the item of a code output that is lit on the X-ray
  const [picked, setPicked] = useState<number[]>([]); // tooth instance ids (shift+click joins pieces)
  const [outlines, setOutlines] = useState<[number, number][][]>([]);
  const [pulp, setPulp] = useState<[number, number][][]>([]);
  const [view, setView] = useState("xray"); // stage tab: "xray" or an image name
  const [overlay, setOverlay] = useState("auto"); // "auto" = first layer (combined probability), "none", or a name
  const [opacity, setOpacity] = useState(0.65);
  const [maskOpacity, setMaskOpacity] = useState(0.55);
  const [fdi, setFdi] = useState<number | null>(null);
  const [proj, setProj] = useState("straight");
  const [shown, setShown] = useState<number | null>(null); // attempt index on the viewer; null = latest
  const [tab, setTab] = useState<"agent" | "findings" | "doctor">("agent");
  const [section, setSection] = useState<DoctorSection>("canals"); // part of the Dentist panel
  const [timeline, setTimeline] = useState(false);                  // the filmstrip is open
  const [zoom, setZoom] = useState(100);
  const { rec, setRec } = useRec();
  const [savedDoctorValue, setSavedDoctorValue] = useState(JSON.stringify(useRec.getState().rec));
  const allowConfirmedNavigation = useRef(false);
  const [stackSel, setStackSel] = useState<number | null>(null);        // which one is overlaid; null = hidden
  const [sel, setSel] = useState<number | null>(null);                 // step picked in the filmstrip; null = newest
  const [follow, setFollow] = useState(true);                          // camera follows the agent
  const [cam, setCam] = useState<{ box: number[] | null; key: number; zoom?: number } | null>(null);
  const [hot, setHot] = useState<string | null>(null);                 // step under the pointer or keyboard focus
  const [adjust, setAdjust] = useState(false);                         // dentist drags vertices of the traces
  const [draft, setDraft] = useState<Pt[]>([]);
  const [drawing, setDrawing] = useState(false);
  const [consent, setConsent] = useState(false); // this case only: send a crop of the tooth to Gemini
  const [region, setRegion] = useState(false); // drawing a mask correction instead of a canal
  const canalDraft = region ? [] : draft;
  const doctorDirty = isDirty(rec, canalDraft, savedDoctorValue);
  const [save, setSave] = useState<{ state: "idle" | "saving" | "saved" | "error"; text: string }>({ state: "idle", text: "" });
  const [paintLabel, setPaintLabel] = useState(1);
  const [smart, setSmart] = useState(false); // region comes from SAM clicks instead of a hand-drawn polygon
  const [neg, setNeg] = useState(false);
  const [samPts, setSamPts] = useState<{ p: Pt; l: number }[]>([]);
  const [edits, setEdits] = useState(0);
  const [maskRev, setMaskRev] = useState(0); // bumps when the mask image changes, so the browser reloads it
  const [showSeg, setShowSeg] = useState(true);
  const [multi, setMulti] = useState(false); // plain click adds/removes masks
  const [segFile, setSegFile] = useState("auto");
  const [show, setShow] = useState<Record<Source, boolean>>({ tracer: true, agent: true, dentist: true, refused: false }); // whose lines are drawn
  const showCanals = show.tracer || show.agent;
  const setShowCanals = (on: boolean) => setShow((s) => ({ ...s, tracer: on, agent: on }));
  const [focusAnnotationUID, setFocusAnnotationUID] = useState<string | null>(null);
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
  const lines = useMemo(() => {
    const history = attempts.slice(0, at != null ? at + 1 : undefined);
    return buildLines(history, at == null ? result : null, rec, aiEdits);
  }, [attempts, at, result, rec.traces, aiEdits]);
  const found = useMemo(() => (result ? buildFindings(result, (meta?.width ?? 1000) / 25) : []), [result, meta?.width]);
  const [fid, setFid] = useState<string | null>(null);                 // finding picked in the Findings tab
  const onFindings = tab === "findings" && !!result;
  useEffect(() => { setFid(null); }, [result]);
  /** a finding, or a line's key when it is no finding (the dentist's, replaced and refused lines) */
  const lineAt = (id: string | null) => (id ? lines.find((l) => l.key === id || (l.canal && id.endsWith(`:${l.canal.id}`))) : undefined);
  function pickFinding(id: string | null) {
    const line = lineAt(id), source = line?.source ?? "tracer";
    setFid(id); setView("xray"); setFollow(false);
    if (id) setShow((s) => ({ ...s, [source]: true }));
    setCam({ box: found.find((x) => x.id === id)?.box ?? (line ? bounds(line.points, (meta?.width ?? 1000) / 25) : null), key: Date.now() });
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

  function refreshHistory() {
    listCases().then(setEntries).catch(() => setMsg("Case history unavailable."));
  }
  useEffect(refreshHistory, [meta?.id, phase]);

  useEffect(() => {
    if (!doctorDirty) return;
    const warn = (event: BeforeUnloadEvent) => { if (allowConfirmedNavigation.current) return; event.preventDefault(); event.returnValue = ""; };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [doctorDirty]);

  useEffect(() => { // unsaved work survives a reload or a closed tab
    if (!meta || archived) return;
    if (doctorDirty) keep(localStorage, meta.id, closeDraft(rec, canalDraft)); else forget(localStorage, meta.id);
  }, [meta?.id, archived, doctorDirty, rec, draft, region]);

  const canSave = !!meta && !locked && save.state !== "saving" && (doctorDirty || edits > 0);
  async function saveNow() {
    if (!meta || !canSave) return;
    setSave({ state: "saving", text: "" });
    if (!region) { setRec(closeDraft(rec, draft)); setDraft([]); } // the line is a trace now; clicks during the request start the next one
    const out = await saveRecord(rec, canalDraft, (r) => saveDoctor(meta.id, r));
    if (out.ok) setSavedDoctorValue(JSON.stringify(out.rec));
    setSave(out.ok ? { state: "saved", text: `${out.message} ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` } : { state: "error", text: out.message });
  }
  function discardRecord() {
    if (!window.confirm("Discard your unsaved changes and go back to the last saved record?")) return;
    allowConfirmedNavigation.current = true;
    if (meta) forget(localStorage, meta.id);
    location.reload(); // the image marks live in the viewer, so a reload is the clean way back
  }
  const saveKey = useRef(saveNow);
  saveKey.current = saveNow;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "s") { e.preventDefault(); if (!e.repeat) saveKey.current(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  function openHistoryCase(id: string) {
    if (!id) return;
    if (doctorDirty && !window.confirm("This case has unsaved annotation changes. Leave without saving?")) return;
    allowConfirmedNavigation.current = true;
    location.assign(`?case=${id}`);
  }

  useEffect(() => {
    const id = new URLSearchParams(location.search).get("case");
    if (!id) return;
    setPhase("uploading");
    reopen(id).then(async (c) => {
      const unsaved = c.meta.id.includes("-") ? null : recall(localStorage, c.meta.id, c.doctor);
      if (unsaved) setSave({ state: "idle", text: "Unsaved work from this computer was restored." });
      setMeta(c.meta); setRec(unsaved ?? c.doctor); setSavedDoctorValue(JSON.stringify(c.doctor)); history().clear(); setEdits(c.edits);
      setFdi(c.fdi); setProj(c.projection);
      if (c.selection) {
        setPicked(c.selection.teeth); setOutlines(c.selection.outlines); setPulp(c.selection.pulp_outlines);
      }
      if (c.run) {
        patchRun({ t0: c.started, t1: null, phase: "running" });
        await replayRun(c.run, receive);
      } else if (c.legacy) {
        receive(c.legacy);
        setMsg("Prior result. Step history was not recorded.");
      } else {
        setPhase(c.selection ? "ready" : "select"); setMsg("Case reopened.");
      }
    }).catch(failed);
  }, []);

  function failed(e: Error) {
    patchRun({ question: null, phase: "error", msg: e.message, stopping: false });
  }

  function clearAnalysis() {
    clearRun(); setPins([]);
    setCam(null); setSel(null); setStackSel(null); setShown(null); setPlotHl(null); setHot(null);
    setTab((t) => (t === "doctor" ? t : "agent")); setView("xray"); setSegFile("auto"); setOverlay("auto"); setConsent(false);
  }

  async function onFile(f: File | undefined) {
    if (!f || busy || phase === "uploading" || phase === "running") return;
    if (doctorDirty && !window.confirm("This case has unsaved annotation changes. Open another X-ray without saving?")) {
      if (fileRef.current) fileRef.current.value = "";
      return;
    }
    setPhase("uploading"); setMsg("Reading and segmenting...");
    try {
      const m = await upload(f);
      allowConfirmedNavigation.current = true;
      location.assign(`?case=${m.id}`);
    } catch (e) { allowConfirmedNavigation.current = false; failed(e as Error); }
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
    clearAnalysis(); setTab("agent"); setDrawing(false); setAdjust(false);
    patchRun({ phase: "running", t0: Date.now(), msg: mode === "agent" ? "Agent is searching for every canal…" : "Tracing with all methods…" });
    try {
      await run(meta.id, { mode, ask_outline: mode === "agent" && askOutline, fdi, projection: proj, gemini_consent: consent && !meta.public }, receive);
    } catch (e) { failed(e as Error); }
  }

  /** the reducer keeps the run; here only what the event changes on the dentist's screen */
  function receive(e: Recorded) {
    receiveRun(e);
    const { stacks, maskCheck } = useRun.getState();
    if (e.type === "outline_question" && e.expires > Date.now()) {
      setPins([]); setSending(false); setAnswerError(""); setPinKind("missing");
      setView("xray"); setShowSeg(true); setOverlay("none"); setSegFile("auto"); setSel(null);
      setTab("agent"); setStackSel(null);
    }
    else if (e.type === "outline_answer") { setPins([]); setSending(false); setOverlay("auto"); }
    else if (e.type === "mask_review" && maskCheck && (maskCheck.status === "corrected" || maskCheck.partial)) {
      compareMask("auto");
      if (maskCheck.source === "markup") {
        const boxes = maskCheck.roots.map(r => r.box);
        setCam({ box: [0,1,2,3].map(i => (i < 2 ? Math.min : Math.max)(...boxes.map(b => b[i]))), key: Date.now() });
        setFollow(false);
      }
    }
    else if (e.type === "stack") setStackSel(stacks.length - 1);
    else if (e.type === "attempt") {
      if (e.result.ai_mask || e.n === 1) {
        setHot(null); setFid(null); setSegFile("auto"); setShowCanals(true);
        if (e.result.ai_mask) setOverlay("none");
      }
      setShown(null); setSel(null); setView("xray"); setStackSel(null); setPlotHl(null);
    }
    else if (e.type === "final" && e.result) {
      setStackSel(null);
      if (e.result.verification_notes) { setSel(null); setShown(null); setTab("findings"); }
      else if (e.result.mask_review?.status !== "unresolved" && e.result.mask_review?.source !== "markup") setTab("findings");
    }
  }

  async function stop() {
    if (!meta) return;
    patchRun({ stopping: true, msg: "Stopping after the agent's current step…" });
    try { if (!(await stopRun(meta.id)).stopping) patchRun({ stopping: false }); } catch (e) { patchRun({ stopping: false, msg: String((e as Error).message) }); }
  }

  function showPlot(i: number, item: number | null) {
    const f = frames[i];
    const p = f?.res && meta ? plotOf(f.res.text, meta.width, meta.height, CODE.has(f.call.tool)) : null;
    setTab("agent"); setSel(i); setShown(null); setView("xray"); setPlotHl(item);
    setCam({ box: p && item != null ? itemBox(p, item) : null, key: Date.now() });
  }

  function toggleDraw() {
    if (drawing) { setRec(closeDraft(rec, draft)); setDraft([]); setDrawing(false); return; }
    setAnnotationTool(""); setAdjust(false); setDrawing(true); setView("xray"); setTab("doctor"); setSection("canals");
  }
  const drawKey = useRef(toggleDraw);
  drawKey.current = toggleDraw;
  const canDraw = !!meta && !locked && !question;

  function pickStep(i: number) { setPlotHl(null); setTab("agent"); setSel(i); setShown(null); setView("xray"); setCam({ box: frames[i]?.box ?? null, key: Date.now() }); }
  const followKey = cur ? `${cur.id}|${cur.box?.join()}|${sel}` : "";
  useEffect(() => {
    if (follow && cur && (phase === "running" || sel != null)) setCam({ box: cur.box, key: Date.now() });
  }, [followKey, follow]); // eslint-disable-line

  const canRun = !locked && (phase === "ready" || phase === "done" || phase === "error") && picked.length > 0;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (!meta || region || question || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.repeat || target?.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target?.tagName ?? "") || target?.closest("[role='dialog']")) return;
      if (e.key.toLowerCase() === "d" && canDraw) { drawKey.current(); return; }
      if (drawing) return;
      if (e.key.toLowerCase() === "v") { setAnnotationTool(""); setAdjust(false); return; }
      const item = ANNOTATION_TOOLS.find(x => x.shortcut?.toLowerCase() === e.key.toLowerCase());
      if (!item || (item.calibrated && !meta.mm_per_px)) return;
      e.preventDefault(); setAnnotationTool(current => current === item.tool.toolName ? "" : item.tool.toolName); setView("xray"); setAdjust(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [meta, drawing, region, question, canDraw]);

  const status = drawing ? "Click along the canal from orifice to apex, then press Finish (D)."
    : phase === "select" ? `Click a tooth on the X-ray. ${msg}` : msg || (phase === "ready" ? "Ready to analyse" : meta ? "Select a tooth" : "Open an X-ray to start");
  const sourceSwitches = (
    <div className="switches" role="group" aria-label="Whose lines are shown">
        {SOURCES.map(([source, name]) => {
          const n = lines.filter((l) => l.source === source).length;
          return n > 0 && <button key={source} className={show[source] ? "on" : ""} aria-pressed={show[source]} title={`${show[source] ? "Hide" : "Show"} these lines`}
            onClick={() => setShow((s) => ({ ...s, [source]: !s[source] }))}><i className={`src ${source}`} aria-hidden="true" />{name} {n}</button>;
        })}
    </div>
  );
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><i className="dot" aria-hidden="true" /><span>Endo Canal</span></div>
        <select className="history" aria-label="Case history" value="" onFocus={refreshHistory}
          disabled={busy || phase === "uploading"} onChange={e => openHistoryCase(e.target.value)}>
          <option value="" disabled>{archived ? "Archived" : "History"} {meta?.id.split("-")[0]}</option>
          {entries.map(x => <option key={x.id} value={x.id}>
            {new Date(x.started).toLocaleString()} / {x.id.split("-")[0]} / {x.mode}{x.id.includes("-") ? " (archive)" : ""}
          </option>)}
        </select>
        <button className="ghost" disabled={busy || phase === "running" || phase === "uploading"} onClick={() => fileRef.current?.click()}><Icon name="open" />Open X-ray</button>
        <input ref={fileRef} type="file" accept=".dcm,.jpg,.jpeg,.png" hidden onChange={(e) => onFile(e.target.files?.[0])} />
        {meta && <>
          <Menu className="ghost" name={fdi ? `Tooth ${fdi}, change number` : "Choose tooth number"} label={fdi ? `Tooth ${fdi}` : "Tooth number"} disabled={locked}>
            {(close) => <>
              <ToothChart value={fdi} onChange={(n) => { setFdi(n); if (n) close(); }} disabled={!picked.length || locked} />
              <label className="check"><input type="checkbox" checked={multi} onChange={(e) => setMulti(e.target.checked)} />Each click adds or removes a piece of the tooth{picked.length > 1 ? ` (${picked.length} joined)` : ""}</label>
            </>}
          </Menu>
          <select aria-label="Projection" title="Projection of the X-ray" value={proj} disabled={!picked.length || locked} onChange={(e) => setProj(e.target.value)}>
            <option value="straight">Straight</option><option value="mesial">Mesial shift</option><option value="distal">Distal shift</option>
          </select>
        </>}
        <span className="space" />
        {meta && !archived && <div className="savebar">
          <span role={save.state === "error" ? "alert" : "status"} className={save.state === "error" ? "save-error" : doctorDirty ? "unsaved" : "sent"}>
            {save.state === "saving" ? "Saving…" : save.state === "error" ? `Not saved: ${save.text}` : doctorDirty ? (save.state === "idle" && save.text) || "Unsaved changes" : save.state === "saved" ? save.text : ""}
          </span>
          {doctorDirty && save.state !== "saving" && <button className="ghost" disabled={locked} onClick={discardRecord}>Discard</button>}
          <button className="primary" disabled={!canSave} onClick={saveNow} aria-keyshortcuts="Control+S" title={phase === "running" ? "You can save when the analysis has finished" : "Save your traces, marks and diagnosis (Ctrl+S)"}>
            {save.state === "error" ? "Retry save" : "Save"}</button>
        </div>}
        <ServerStatus />
      </header>

      <main className="shell">
        {meta && !question && <ToolRail active={annotationTool} drawing={drawing} adjust={adjust} region={region} calibrated={!!meta.mm_per_px} canDraw={canDraw} canAdjust={!!result?.canals.length}
          onSelect={(name) => { setAnnotationTool(name); setAdjust(false); if (name) setView("xray"); }}
          onDraw={toggleDraw}
          onAdjust={() => { setAnnotationTool(""); setAdjust(!adjust); setView("xray"); setTab("doctor"); setSection("canals"); }}
          onMask={() => { setAnnotationTool(""); setAdjust(false); setView("xray"); setTab("doctor"); setSection("mask"); }} />}
        <section className="stage" aria-label="X-ray" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); onFile(e.dataTransfer.files[0]); }}>
          {meta ? <>
            <div className="toolbar">
              <select aria-label="View" title="X-ray or one of the filter images of this attempt" value={tabImg ? view : "xray"} disabled={!!question} onChange={(e) => setView(e.target.value)}>
                <option value="xray">X-ray</option>
                {tabs.length > 0 && <optgroup label={`Filter images, attempt ${shownAttempt}`}>{tabs.map((t) => <option key={t.name} value={t.name}>{METHOD_NAMES[t.name] ?? t.name}</option>)}</optgroup>}
              </select>
              <Menu className="ghost" title="What is drawn over the X-ray" label={<><Icon name="layers" />Layers</>}>
                {lines.length > 0 && <><h3>Lines</h3>{sourceSwitches}</>}
                <h3>Segmentation</h3>
                <label className="check"><input type="checkbox" checked={showSeg} onChange={(e) => setShowSeg(e.target.checked)} />Show the segmentation</label>
                <label className="field">Mask
                  <select value={source} disabled={region || !showSeg} onChange={(e) => { setSegFile(e.target.value); if (e.target.value === "diff") setStackSel(null); }}
                    title="refined = model + GMM fusion (used for analysis); changes: green = became pulp, red = lost pulp, yellow = other">
                    <option value="mask.png">{original ? "Original mask" : edits ? "Doctor mask" : "Refined mask"}</option>
                    <option value="mask_model.png">model only</option>
                    <option value="mask_changes.png">changes</option>
                    {(result?.ai_mask || corrected) && <option value="mask_ai.png">{audit?.source === "markup" ? "Marked draft" : "AI correction"}</option>}
                    {corrected && <option value="diff">Mask changes</option>}
                  </select>
                </label>
                <label className="field">Mask opacity <input type="range" min="0.1" max="1" step="0.05" value={maskOpacity} disabled={!showSeg} onChange={(e) => setMaskOpacity(+e.target.value)} /></label>
                {attLayers.length > 0 && <>
                  <h3>Filter overlay</h3>
                  <label className="field">Overlay
                    <select value={overlay === "auto" ? attLayers[0].name : overlay} title={layer?.caption} onChange={(e) => setOverlay(e.target.value)}>
                      <option value="none">None</option>
                      {attLayers.map((l) => <option key={l.name} value={l.name}>{METHOD_NAMES[l.name] ?? l.name}</option>)}
                    </select>
                  </label>
                  <label className="field">Overlay opacity <input type="range" min={0.1} max={1} step={0.05} value={opacity} disabled={!layer} onChange={(e) => setOpacity(+e.target.value)} /></label>
                </>}
                {result && <>
                  <h3>Legend</h3>
                  <ul className="legend">
                    <li><i className="flag" />Flagged: the agents did not accept it</li><li><i className="cand" />Candidate, not counted</li><li><i className="fbk" />Fast break: the canal fades out</li>
                    {result.canals.some((c) => c.paired) && <li><i className="two" />Possible 2 canals</li>}
                    <li><b style={{ background: PLASMA_CSS }} />Canal probability, 0 to 1</li>
                  </ul>
                </>}
              </Menu>
              <span className="space" />
              <span className="size">{meta.width} × {meta.height} px, {meta.mm_per_px ? `${meta.mm_per_px} mm/px` : "no pixel size"}</span>
              <div className="zoom" role="group" aria-label="Zoom">
                <button className="ghost" aria-label="Zoom out" disabled={!!tabImg} onClick={() => { setFollow(false); setCam({ box: null, key: Date.now(), zoom: 0.8 }); }}><Icon name="minus" /></button>
                <output aria-label="Zoom level">{zoom}%</output>
                <button className="ghost" aria-label="Zoom in" disabled={!!tabImg} onClick={() => { setFollow(false); setCam({ box: null, key: Date.now(), zoom: 1.25 }); }}><Icon name="plus" /></button>
                <button className="ghost" title="Show the whole X-ray" disabled={!!tabImg} onClick={() => { setFollow(false); setCam({ box: null, key: Date.now() }); }}><Icon name="fit" />Fit</button>
              </div>
            </div>
            <div className="canvas">
              <Viewer meta={meta} selected={picked} outlines={contours?.outlines ?? outlines} pulp={contours?.pulp ?? pulp} lines={lines.filter((l) => show[l.source])} result={show.tracer ? result : null} showSeg={showSeg} maskOpacity={maskOpacity} segFile={segUrl} showCanals={showCanals}
                annotationTool={!question && !drawing && !region && !adjust ? annotationTool : ""}
                savedAnnotations={rec.annotations ?? []} focusAnnotationUID={focusAnnotationUID}
                onAnnotations={(annotations) => {
                  const current = useRec.getState().rec;
                  const tooth = fdi ?? (picked.length ? `selected:${picked.join(",")}` : null);
                  useRec.getState().setRec({ ...current, annotations: reconcileAnnotations(annotations, current.annotations).map(item => ({ ...item, tooth: item.tooth ?? tooth })) });
                }}
                stack={stackSel != null ? stacks[stackSel] : null} layer={layer} opacity={question && overlay === "apex" ? 1 : opacity} onPick={(id, mod) => onPick(id, mod || multi)}
                cam={cam} onZoom={setZoom} onUserCamera={() => setFollow(false)}
                focus={onFindings ? null : focused}
                hotLine={tab === "findings" ? lineAt(hot ?? fid)?.key ?? null : null} onLine={drawing || region || adjust || question ? undefined : (l) => { setTab("findings"); pickFinding(l.canal ? `c:${l.canal.id}` : l.key); }}
                marks={onFindings ? found.filter((x) => !x.id.startsWith("c:") && (x.id === fid || x.id === hot)) : sel != null ? frames.slice(0, sel + 1) : []}
                hot={hot ?? (onFindings ? fid : phase === "running" || sel != null ? cur?.id ?? null : null)}
                onMark={(id) => (onFindings ? pickFinding(id) : pickStep(frames.findIndex((f) => f.id === id)))}
                plot={meta && cur?.res && !onFindings && (phase === "running" || sel != null) ? plotOf(cur.res.text, meta.width, meta.height, CODE.has(cur.call.tool)) : null} plotHl={plotHl}
                live={sel != null || onFindings ? undefined : { ghost, flash: aiEdits.length ? aiEdits.at(-1)! : null }}
                handles={adjust && tab === "doctor" && result ? result.canals.map((c) => ({ id: c.id, points: rec.traces.find((t) => t.label === c.id)?.points ?? c.centreline })) : undefined}
                onTraceEdit={(id, path) => {
                  const keep = Math.max(1, Math.ceil(path.length / 30)), pts = path.filter((_, i) => i % keep === 0 || i === path.length - 1);
                  const r = useRec.getState().rec;
                  const previous = r.traces.find((t) => t.label === id);
                  setRec({ ...r, traces: [...r.traces.filter((t) => t.label !== id), { ...previous, points: pts, label: id }] });
                }}
                pins={question ? pins : undefined}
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
              {tabImg && (
                <figure className="maptab">
                  <img src={tabImg.url} alt={tabImg.caption} />
                  <figcaption>{tabImg.caption}</figcaption>
                </figure>
              )}
            </div>
          </> : (
            <button type="button" className="drop" disabled={phase === "uploading"} onClick={() => fileRef.current?.click()}>
              <b>{phase === "uploading" ? "Reading the X-ray" : "Drop a periapical X-ray here, or click to choose one"}</b>
              <span>DICOM, JPEG or PNG. Analyse sends preview images to your AI model. Quick trace stays on this computer.</span>
              {phase === "error" && <span className="err" role="alert">{msg}</span>}
            </button>
          )}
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
              <button aria-pressed={showCanals} onClick={() => setShowCanals(!showCanals)}>{showCanals ? "Hide canals" : "Show canals"}</button>
            </div>
            <div className="askfoot">
              <span>{answerError || (pins.length === 12 ? "12 pins added. Undo to replace a pin." : "Choose a tool and click the X-ray. The agent draws the correction.")}</span>
              <button disabled={sending || !seconds} onClick={() => respond("skip")}>{pins.length ? "Discard & skip" : "Skip"}</button>
              <button className="primary" disabled={sending || !seconds} onClick={() => respond(pins.length ? "marked" : "clear")}>
                {sending ? "Resuming..." : pins.length ? `Send ${pins.length} & resume` : "Looks good"}</button>
            </div>
          </section>}
        </section>

        <aside className="panel">
          <div className="tabs" role="tablist" aria-label="Panels">
            {([["findings", "Canals", !meta], ["agent", "Agent", false], ["doctor", "Dentist", !meta || locked]] as const).map(([id, name, off]) => (
              <button key={id} role="tab" aria-selected={tab === id} aria-controls="panel" className={tab === id ? "on" : ""} disabled={off} onClick={() => setTab(id)}>
                {name}{id === "findings" && result ? ` (${result.canal_count})` : ""}{id === "agent" && phase === "running" && <span className="live">live</span>}</button>
            ))}
          </div>
          <div className="panelbody" id="panel" role="tabpanel">
          {tab === "findings" && meta ? (
            <CanalsPanel lines={lines} traces={rec.traces} r={result} meta={meta} items={found} sel={fid} pick={pickFinding} setHot={setHot} final={final} switches={sourceSwitches} onDraw={canDraw ? toggleDraw : null} />
          ) : tab === "doctor" && meta ? (
            <DoctorPanel key={meta.id} rec={rec} setRec={setRec} section={section} setSection={setSection} onFocusAnnotation={uid => { setFocusAnnotationUID(uid); setView("xray"); }} draft={draft} setDraft={setDraft} drawing={drawing} setDrawing={setDrawing} mask={mask} adjust={adjust} setAdjust={setAdjust} tool={annotationTool} setTool={(name) => { setAnnotationTool(name); if (name) { setView("xray"); setAdjust(false); } }} calibrated={!!meta.mm_per_px} />
          ) : (
            <div className="feed">
              {meta && <div className="setup">
                <button className="primary" disabled={!canRun} onClick={() => start("agent")}>{phase === "running" && <span className="spin" />}Analyse</button>
                <button className="ghost" disabled={!canRun} onClick={() => start("quick")} title="Trace again from the selected mask with all local filters. No AI model is used.">{result ? "Redraw traces" : "Quick trace"}</button>
                <label className="check" title="Pause once on the X-ray for up to 30 seconds"><input type="checkbox" checked={askOutline} disabled={locked} onChange={(e) => setAskOutline(e.target.checked)} />Ask me about the mask during the analysis</label>
              </div>}
          {meta && !archived && !meta.public && (
                <label className="consent">
                  <input type="checkbox" checked={consent} disabled={phase === "running"} onChange={(e) => setConsent(e.target.checked)} />
                  <span>Send a crop of this tooth to Google Gemini for a second opinion on this case. Google's free tier may keep and review it and is not cleared for clinical use. Off = Gemini sees nothing.</span>
                </label>
              )}
          {cycles.length > 0 && <section className="maskcheck">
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
              {!audit && final?.result && !final.result.ai_mask && (
                <div className="maskcheck">Original segmentation displayed. No AI mask change recorded for this run.</div>
              )}
              {audit && (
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
              {phase === "error" && <div className="err">{msg}</div>}
              {meta && <section className="agent-overview" aria-label="Agent progress">
                <div className="agent-overview-head"><strong>Review progress</strong><span className={`agent-state ${phase === "running" ? "active" : ""}`}>{phase === "running" ? "Running" : phase === "error" ? "Needs attention" : final?.result?.review_status === "reviewed" ? "Reviewed" : final?.result?.review_status === "flagged" ? "Flagged" : final ? "Incomplete" : "Ready"}</span></div>
                <p role="status" aria-live="polite">{phase === "running" ? (todos.find(t => t.status === "in_progress")?.content || "Preparing the review") : msg || "Select a tooth and start an analysis."}</p>
                {steps.some(s => s.title === "Orchestrator budget") && <p className="agent-budget">Maximum 10 minutes · 36 review turns · 24 agent code runs</p>}
              </section>}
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
                      {e.n}. {byAgent(e.agent)}{e.tool} {e.canal_id ?? ""} — {e.status === "ok" ? "done" : e.text.replace(/^Rejected: /, "refused: ").slice(0, 90)}
                    </button>
                  ))}
                </div>
              )}
              {steps.map((s, i) => <StepCard key={i} s={s} />)}
              </details>}
              <Bubbles frames={frames} running={phase === "running"} />
              {!steps.length && phase !== "error" && phase !== "running" && <div className="empty">{meta ? "Press Analyse. Each thing the agents do appears here as it happens." : "Open an X-ray to start."}</div>}
            </div>
          )}
          </div>
        </aside>
      </main>

      <footer className="timeline">
        {timeline && meta && !question && <Strip frames={frames} cur={cur} meta={meta} attempts={attempts} running={phase === "running"} sel={sel} setSel={setSel} pick={pickStep} setHot={setHot} steps={steps} />}
        <StatusBar frames={frames} todos={todos} running={phase === "running"} t0={t0} t1={t1} follow={follow} setFollow={setFollow} bounded={steps.some(s => s.title === "Orchestrator budget")}
          hint={status} open={timeline} setOpen={setTimeline} stop={stop} stopping={stopping} />
      </footer>
    </div>
  );
}

function StepCard({ s }: { s: Step }) {
  const icon = { say: "◆", write: "✎", edit: "±", run: "▶", output: "↳", read: "◌", tool: "◌" }[s.kind];
  if (s.kind === "say") return <div className="say">{s.agent && <b>{agentName(s.agent)}: </b>}{s.body}</div>;
  const sheet = s.lang.startsWith("stack:") ? s.lang.slice(6) : "";
  const open = s.kind === "run" || s.kind === "edit" || !!sheet;
  if (s.kind === "read") return <div className="step read line"><span className="ic">{icon}</span>{byAgent(s.agent)}{s.title}</div>;
  return (
    <details className={`step ${s.kind}`} open={open}>
      <summary><span className="ic">{icon}</span>{byAgent(s.agent)}{s.title || s.kind}{s.kind === "write" && <em>{s.body.split("\n").length} lines</em>}</summary>
      {sheet && <img className="stacksheet" src={sheet} alt="tooth, stacked filters, candidate lines" />}
      <pre className={sheet ? "" : s.lang}>{s.lang === "diff" ? s.body.split("\n").map((l, i) => <span key={i} className={l[0] === "+" ? "add" : l[0] === "-" ? "del" : ""}>{l + "\n"}</span>) : s.body}</pre>
    </details>
  );
}

