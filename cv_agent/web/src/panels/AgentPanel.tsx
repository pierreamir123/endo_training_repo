import type { ReactNode } from "react";
import type { MaskReview, Meta, Result, Step } from "../api";
import Markdown from "../Markdown";
import Bubbles from "../Bubbles";
import { agentName, byAgent, type Frame } from "../frames";
import { useRun } from "../state/run";
import Steps from "./Steps";

type Root = MaskReview["roots"][number];
/** what the mask review can do on the X-ray */
export type MaskView = {
  audit: MaskReview | null | undefined; latest: Result["mask_view"]; showSeg: boolean; source: string;
  compare: (file: string) => void; showTip: (r: Root, outline: boolean) => void;
};

function MaskCheck({ audit, latest, showSeg, source, compare, showTip }: MaskView) {
  if (!audit) return null;
  return (
    <details className="fold maskcheck" data-state={audit.status} open={!!latest || audit.status === "unresolved" || undefined}>
      <summary>Segmentation: {({ checking: "checking the root outlines", corrected: "corrected and retraced",
        unchanged: "checked, unchanged", unresolved: audit.partial ? "partly corrected" : "uncertain edges" })[audit.status]}</summary>
      {audit.message && <div>{audit.message}</div>}
      {audit.draft_url && <div>
        <a href={audit.draft_url} target="_blank" rel="noreferrer">View proposed mask changes</a>
        <div>Draft only. Green shows additions and red shows removals. Traces use the original mask.</div>
      </div>}
      {latest && <div className="maskcompare">
        {([["mask.png", "Before"], ["mask_ai.png", "After"], ["diff", "Changes"]] as const).map(([key, label]) =>
          <button key={key} aria-pressed={showSeg && source === key} onClick={() => compare(key)}>{label}</button>)}
        <span>+{latest.added} px</span><span>-{latest.removed} px</span>
      </div>}
      {audit.roots.map(r => <details key={r.root}>
        <summary>Root {r.root} / {r.action}{r.change && (audit.status === "corrected" || audit.partial) ? " / " + r.change : ""}</summary>
        {r.gap != null && <div>Film-only tip estimate / {r.gap} px outside the original mask</div>}
        {r.evidence && r.evidence !== r.reason && <div>{r.evidence}</div>}
        <div>{r.reason}</div>
        {r.automatic_url && <a href={r.automatic_url} target="_blank" rel="noreferrer">
          <img src={r.automatic_url} alt={`Root ${r.root} automatic alternative`} />
          Additional automatic proposal in green
        </a>}
        {r.refined_url && <a href={r.refined_url} target="_blank" rel="noreferrer">
          <img src={r.refined_url} alt={`Root ${r.root} code proposal`} />
          Agent code proposed {r.refined_pixels} green pixels for review.
        </a>}
        {r.flood && <div>Flood fill / {r.flood}</div>}
        {r.flood_url && <a href={r.flood_url} target="_blank" rel="noreferrer">
          <img src={r.flood_url} alt={`Root ${r.root} flood fill proposal`} />
          Green shows the proposal. Cyan shows the original outline.
        </a>}
        {r.outline_url && <button className="link" onClick={() => showTip(r, true)}>Show outline filter on X-ray</button>}
        {r.map_url && <div>
          <a href={r.map_url} target="_blank" rel="noreferrer">
            <img src={r.map_url} alt={`Root ${r.root} deformation and filter maps`} />
            Open deformation and filter maps
          </a>
          {r.outline_url && <div>Bright arcs show edges near the original outline. Gaps are inconclusive.</div>}
          <div>Cyan shows the original outline. Yellow arrows suggest shifts toward nearby edges.</div>
        </div>}
        <button className="link" onClick={() => showTip(r, false)}>Zoom to tip</button>
      </details>)}
    </details>
  );
}

/** every time the agents worked on the mask in code: what they tried and what came of it */
function maskCycles(steps: Step[]) {
  const items: { label: string; code?: string; outcome?: string }[] = [];
  for (const step of steps) {
    if (/^Mask cycle [0-9]+$/.test(step.title) || step.title === "Developing mask correction") items.push({ label: step.body });
    const current = items.at(-1);
    if (!current) continue;
    if (/^Mask cycle [0-9]+ code$/.test(step.title) || step.title === "Root correction code") current.code = step.body;
    if (/^Mask cycle [0-9]+ result$/.test(step.title) || step.title === "Mask code results") current.outcome = step.body;
  }
  return items;
}

const STATE = { reviewed: "Reviewed", flagged: "Flagged", unreviewed: "Not reviewed", pending_retrace: "Not reviewed" };

/** start an analysis, and follow it: the plan, what runs now, the versions of the traces and every step by agent */
export default function AgentPanel({ meta, setup, frames, sel, hl, pick, show, setHot, mask, shown, showVersion, stackSel, setStackSel, openCanals }: {
  meta: Meta | null; setup: ReactNode; frames: Frame[]; sel: number | null; hl: number | null;
  pick: (i: number) => void; show: (i: number, item: number | null) => void; setHot: (id: string | null) => void;
  mask: MaskView; shown: number; showVersion: (i: number | null) => void; stackSel: number | null; setStackSel: (i: number | null) => void; openCanals: () => void;
}) {
  const { phase, msg, todos, steps, attempts, stacks, edits, final } = useRun();
  const running = phase === "running", cycles = maskCycles(steps);
  const state = running ? "Running" : phase === "error" ? "Needs attention" : final?.result ? STATE[final.result.review_status ?? "unreviewed"] : "";
  const done = todos.filter((t) => t.status === "completed").length;
  return (
    <div className="feed">
      {setup}
      {phase === "error" && <p className="err" role="alert">{msg}</p>}
      {steps.filter((s) => s.title === "warning" || s.title === "Incomplete review").map((s, i) => <p key={i} className="notice">{s.body}</p>)}
      <Bubbles frames={frames} running={running} />
      {meta && (state || todos.length > 0) && <section className="plan" aria-label="Plan">
        <h3>Plan{todos.length > 0 && ` ${done} of ${todos.length}`}<span className={running ? "active" : ""}>{state}</span></h3>
        <ol>{todos.map((t, i) => <li key={i} className={t.status}>{t.content}<small>{{ completed: "done", in_progress: running ? "now" : "not finished", pending: "" }[t.status]}</small></li>)}</ol>
        {steps.some((s) => s.title === "Orchestrator budget") && <p className="dimnote">Limits: 10 minutes, 36 review turns, 24 code runs.</p>}
      </section>}

      {attempts.length > 1 && <section aria-label="Versions of the traces">
        <h3>Versions of the traces</h3>
        <div className="chips">
          {attempts.map((a, i) => <button key={i} className={shown === i ? "on" : ""} aria-pressed={shown === i} onClick={() => showVersion(i === attempts.length - 1 ? null : i)}>
            {i + 1}: {a.canal_count} canal{a.canal_count === 1 ? "" : "s"}{a.canals.some((c) => c.kind === "hidden") ? `, ${a.canals.filter((c) => c.kind === "hidden").length} hidden` : ""}</button>)}
        </div>
      </section>}
      {stacks.length > 0 && <section aria-label="Enhanced views">
        <h3>Enhanced views on the X-ray</h3>
        <div className="chips">
          {stacks.map((st, i) => <button key={i} className={stackSel === i ? "on" : ""} aria-pressed={stackSel === i} onClick={() => setStackSel(stackSel === i ? null : i)} title={st.layer?.caption ?? st.text}>View {i + 1}</button>)}
        </div>
      </section>}

      {meta && <Steps frames={frames} meta={meta} sel={sel} hl={hl} show={show} pick={pick} setHot={setHot} />}

      <MaskCheck {...mask} />
      {!mask.audit && final?.result && !final.result.ai_mask && <p className="dimnote">The agents did not change the segmentation in this run.</p>}
      {cycles.length > 0 && <details className="fold maskcheck">
        <summary>Mask correction: {cycles.length} cycle{cycles.length === 1 ? "" : "s"}</summary>
        {cycles.map((c, i) => <details key={i}>
          <summary>{i + 1}. {c.outcome ?? (running ? c.label : "No result recorded")}</summary>
          <div>{c.label}</div>{c.code && <pre>{c.code}</pre>}
        </details>)}
        {final?.result?.verification_notes && <button className="link" onClick={openCanals}>View provisional findings</button>}
      </details>}
      {steps.length > 0 && <details className="fold logs"><summary>Code and logs ({steps.length})</summary>
        {!frames.length && edits.map((e) => <button key={e.n} className="link" onClick={() => showVersion(e.attempt < attempts.length ? e.attempt : null)}>{e.n}. {e.tool} {e.canal_id ?? ""}: {e.status === "ok" ? "done" : e.text.slice(0, 90)}</button>)}
        {steps.map((s, i) => <StepCard key={i} s={s} />)}
      </details>}
      {!steps.length && phase !== "error" && !running && <p className="empty">{meta ? "Press Analyse. Each thing the agents do appears here as it happens." : "Open an X-ray to start."}</p>}
    </div>
  );
}

function StepCard({ s }: { s: Step }) {
  if (s.kind === "say") return <div className="say">{s.agent && <b>{agentName(s.agent)}</b>}<Markdown text={s.body} /></div>;
  const sheet = s.lang.startsWith("stack:") ? s.lang.slice(6) : "";
  const open = s.kind === "run" || s.kind === "edit" || !!sheet;
  if (s.kind === "read") return <div className="step read line">{byAgent(s.agent)}{s.title}</div>;
  return (
    <details className={`step ${s.kind}`} open={open}>
      <summary>{byAgent(s.agent)}{s.title || s.kind}{s.kind === "write" && <em>{s.body.split("\n").length} lines</em>}</summary>
      {sheet && <img className="stacksheet" src={sheet} alt="tooth, stacked filters, candidate lines" />}
      {s.title === "Sub-agent report" || s.title === "Verification checklist" ? <Markdown text={s.body} /> : <pre className={sheet ? "" : s.lang}>{s.lang === "diff" ? s.body.split("\n").map((l, i) => <span key={i} className={l[0] === "+" ? "add" : l[0] === "-" ? "del" : ""}>{l + "\n"}</span>) : s.body}</pre>}
    </details>
  );
}

