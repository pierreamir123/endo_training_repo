/** Layout B: the status line at the bottom, and above it, when opened, the agent's steps as a filmstrip with a card for the step on screen. */
import Markdown, { isMarkdown } from "./Markdown";
import { useEffect, useRef, useState } from "react";
import { byAgent, type Frame } from "./frames";
import Icon from "./shell/Icon";
import type { Meta, Result, Todo } from "./api";
import { sourceOf } from "./lines";

export const clock = (ms: number) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;
const WORDS = { working: "Working", done: "Done", accepted: "Accepted", refused: "Refused", stopped: "Stopped" };
export const statusLabel = (f: Frame) =>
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
};

export function Strip({ frames, cur, meta, attempts, running, sel, setSel, pick, setHot }: StripProps) {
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
            <span className="cardicon" aria-hidden="true">{cur.n}</span>
            <span className="cardtext">
              <b>{cur.title}</b>
              <span>
                {byAgent(cur.call.agent)}{statusLabel(cur)}, {clock((cur.t1 ?? now) - cur.t0)}
                {cur.note && `: ${cur.note}`}
              </span>
            </span>
          </button>
          <details>
            <summary>Details</summary>
            {cur.res && isMarkdown(cur.call.tool, cur.call.path) ? <Markdown text={cur.res.text} /> : <pre>{cur.res ? cur.res.text : "Waiting for the answer."}</pre>}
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
