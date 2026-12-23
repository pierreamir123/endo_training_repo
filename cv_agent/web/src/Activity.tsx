/** Layout B: the status line at the bottom, and above it, when opened, the agent's steps as a filmstrip with a card for the step on screen. */
import { useEffect, useRef, useState } from "react";
import { byAgent, type Frame } from "./frames";
import Icon from "./shell/Icon";
import type { Meta, Result, Step, Todo } from "./api";
import { plotOf } from "./plot";
import { sourceOf } from "./lines";

const clock = (ms: number) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;
const WORDS = { working: "Working", done: "Done", accepted: "Accepted", refused: "Refused", stopped: "Stopped" };
const statusLabel = (f: Frame) =>
  f.call.tool === "review_outline" && f.status === "refused" ? "Unresolved" : WORDS[f.status];

/** ticks once a second while `on` */
function useNow(on: boolean) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!on) return;
    setNow(Date.now());
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [on]);
  return now;
}

export function Thumb({ box, meta, result, tried }: { box: number[] | null; meta: Meta; result: Result | null; tried?: number[][] | null }) {
  const [x0, y0, x1, y1] = box ?? [0, 0, meta.width, meta.height];
  const s = Math.max(x1 - x0, y1 - y0, meta.width / 8); // square crop, never a sliver
  return (
    <svg className="thumb" viewBox={`${(x0 + x1 - s) / 2} ${(y0 + y1 - s) / 2} ${s} ${s}`} aria-hidden="true">
      <image href={`/api/cases/${meta.id}/image.png`} width={meta.width} height={meta.height} />
      {result?.mask_view && <image href={result.mask_view.diff} width={meta.width} height={meta.height} />}
      {result?.canals.map((c) => <polyline key={c.id} className={sourceOf(c)} points={c.centreline.map((p) => p.join(",")).join(" ")} />)}
      {tried && <polyline className="tried" points={tried.map((p) => p.join(",")).join(" ")} />}
    </svg>
  );
}

type StripProps = {
  frames: Frame[]; cur: Frame | null; meta: Meta; attempts: Result[]; running: boolean; sel: number | null;
  setSel: (i: number | null) => void; pick: (i: number) => void; setHot: (id: string | null) => void;
  steps: Step[];
};

export function Strip({ frames, cur, meta, attempts, running, sel, setSel, pick, setHot, steps }: StripProps) {
  const [playing, setPlaying] = useState(false);
  const row = useRef<HTMLDivElement>(null);
  const now = useNow(running);
  const i = cur ? frames.indexOf(cur) : -1;

  useEffect(() => {
    row.current?.querySelector(`[data-i="${i}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [i, frames.length]);
  useEffect(() => { if (running || sel == null) setPlaying(false); }, [running, sel]);
  useEffect(() => {
    if (!playing) return;
    if (i >= frames.length - 1) { setPlaying(false); return; }
    const t = setTimeout(() => setSel(i + 1), 1600);
    return () => clearTimeout(t);
  }, [playing, i, frames.length, setSel]);

  if (!frames.length) return null;
  const play = () => {
    if (playing) { setPlaying(false); return; }
    if (sel == null || i >= frames.length - 1) setSel(0);
    setPlaying(true);
  };
  const go = (d: number) => { setPlaying(false); pick(Math.min(frames.length - 1, Math.max(0, (sel == null ? frames.length : i) + d))); };
  const logs = steps.filter((s) => s.kind !== "say");
  return (
    <section className="strip" aria-label="what the agent did">
      <div className="striprow">
        {running ? (sel != null && <button className="tbtn wide" onClick={() => setSel(null)}>Back to live</button>) : (
          <div className="transport" role="group" aria-label="replay">
            <button className="tbtn" onClick={() => go(-1)} aria-label="previous step"><Icon name="prev" /></button>
            <button className="tbtn" onClick={play} aria-label={playing ? "pause" : "play"}><Icon name={playing ? "pause" : "play"} /></button>
            <button className="tbtn" onClick={() => go(1)} aria-label="next step"><Icon name="next" /></button>
            {sel != null && <button className="tbtn wide" onClick={() => setSel(null)}>Final result</button>}
          </div>
        )}
        <div className="film" ref={row}>
          {frames.map((f, k) => (
            <button key={f.id} data-i={k} className={`frame ${f.status} ${k === i ? "on" : ""}`} title={f.title}
              aria-label={`Step ${f.n}: ${f.title}. ${statusLabel(f)}`} aria-current={k === i}
              onClick={() => { setPlaying(false); pick(k); }}
              onMouseEnter={() => setHot(f.id)} onMouseLeave={() => setHot(null)} onFocus={() => setHot(f.id)} onBlur={() => setHot(null)}>
              <Thumb box={f.box} meta={meta} result={attempts[f.attempt] ?? null} tried={f.status === "refused" ? f.res?.edit?.tried : null} />
              <span>{f.n}</span>
            </button>
          ))}
        </div>
      </div>
      {cur && (
        <div className={`card ${cur.status}`} onMouseEnter={() => setHot(cur.id)} onMouseLeave={() => setHot(null)}>
          <button className="cardmain" onClick={() => pick(i)} title="zoom to this step">
            <span className="cardicon" aria-hidden="true">{cur.icon}</span>
            <span className="cardtext">
              <b>{cur.title}</b>
              <span>
                {byAgent(cur.call.agent)}{statusLabel(cur)} · {clock((cur.t1 ?? now) - cur.t0)}
                {cur.status === "refused" ? ` · ${cur.note}` : cur.note ? ` · ${cur.note}` : ""}
              </span>
            </span>
          </button>
          <details>
            <summary>Details</summary>
            <pre>{cur.res ? cur.res.text : "waiting for the answer..."}</pre>
            {logs.length > 0 && <p>Code and full logs for the whole run are under “Code and logs” in the Agent tab.</p>}
          </details>
        </div>
      )}
    </section>
  );
}

export function StatusBar({ frames, todos, running, hint, t0, t1, follow, setFollow, bounded, open, setOpen, stop, stopping }: {
  frames: Frame[]; todos: Todo[]; running: boolean; hint: string; t0: number | null; t1: number | null;
  follow: boolean; setFollow: (b: boolean) => void; bounded: boolean;
  open: boolean; setOpen: (b: boolean) => void; stop: () => void; stopping: boolean;
}) {
  const now = useNow(running);
  const last = frames.at(-1), res = [...frames].reverse().find((f) => f.res)?.res;
  const done = todos.filter((t) => t.status === "completed").length;
  const step = !running ? hint : !last ? "Tracing the canals" : last.status === "working" ? last.title : "Thinking about the next step";
  return (
    <div className="statusbar">
      <b role="status" aria-live="polite" title={step}>{running && <span className="spin" />}{step}</b>
      {frames.length > 0 && <>
        <span className="opt" title={todos.find((t) => t.status === "in_progress")?.content}>{todos.length ? `Plan ${done}/${todos.length}` : ""}</span>
        <span className="opt" title="Agent tool calls">Actions {res?.calls ?? 0}</span>
      </>}
      {t0 && <span title="Elapsed time and maximum run time">{clock((t1 ?? now) - t0)}{bounded ? " / 10:00" : ""}</span>}
      {frames.length > 0 && <>
        <button className="ghost opt" aria-pressed={follow} onClick={() => setFollow(!follow)}
          title="Move the X-ray to wherever the agent is working. Turns off when you pan or zoom.">Follow agent</button>
        <button className="ghost" aria-expanded={open} onClick={() => setOpen(!open)}><Icon name="steps" />{open ? "Hide steps" : `Steps (${frames.length})`}</button>
      </>}
      {running && <button className="stop" disabled={stopping} onClick={stop} title="End the analysis after the agent's current step. The traces so far are kept.">{stopping ? "Stopping" : "Stop"}</button>}
    </div>
  );
}

/** every step the agent took, in order, each with what it asked for and what came back; the output's coordinates are drawn on the X-ray */
export function StepList({ frames, cur, meta, pick, setHot }: {
  frames: Frame[]; cur: Frame | null; meta: Meta; pick: (i: number) => void; setHot: (id: string | null) => void;
}) {
  if (!frames.length) return null;
  const t0 = frames[0].t0;
  return (
    <section className="steplist" aria-label="every step the agent took">
      <h3>Every step ({frames.length})</h3>
      {frames.map((f, k) => {
        const shown = f.res ? plotOf(f.res.text, meta.width, meta.height) : null;
        const args = Object.entries(f.call).filter(([key, v]) => !["type", "id", "tool", "at_ms"].includes(key) && v != null);
        return (
          <details key={f.id} className={`sl ${f.status} ${cur?.id === f.id ? "on" : ""}`} open={cur?.id === f.id}
            onMouseEnter={() => setHot(f.id)} onMouseLeave={() => setHot(null)}>
            <summary>
              <span className="n">{f.n}</span><span className="ic" aria-hidden="true">{f.icon}</span>
              <b>{f.title}</b>
              <em>{byAgent(f.call.agent)}{statusLabel(f)} · {clock((f.t1 ?? f.t0) - t0)}{(f.status === "refused" || f.status === "working") && f.note ? ` · ${f.note}` : ""}</em>
            </summary>
            <div className="slbody">
              <button className="ghost" onClick={() => pick(k)}>Show on the X-ray{shown ? ` (${shown.lines.length} lines, ${shown.points.length} points drawn)` : ""}</button>
              <div className="slh">{f.call.tool}</div>
              <pre>{args.length ? args.map(([key, v]) => `${key}: ${JSON.stringify(v)}`).join("\n") : "(no arguments)"}</pre>
              <div className="slh">Output</div>
              <pre>{f.res ? f.res.text : "waiting for the answer..."}</pre>
            </div>
          </details>
        );
      })}
    </section>
  );
}
