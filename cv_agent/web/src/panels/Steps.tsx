/** Every step of the run, grouped by the agent that took it. A step opens to what it asked for or the code it ran, and what
 *  came back; lines and points in that output are chips: click one to light it up on the X-ray and zoom to it. */
import { useEffect, useRef, useState } from "react";
import type { Meta } from "../api";
import { groups, matches, type Frame } from "../frames";
import Markdown, { isMarkdown } from "../Markdown";
import { plotOf } from "../plot";
import { clock, statusLabel } from "../Activity";

export const CODE = new Set(["execute", "write_file", "edit_file"]); // code output is drawn only when the code says so (PLOT lines)
const named = (label: string | undefined, kind: string, j: number) => (label && !/^\d+$/.test(label) ? label : `${kind} ${label || j + 1}`);
const copy = (s: string) => navigator.clipboard?.writeText(s).catch(() => undefined);
type Shared = { meta: Meta; sel: number | null; hl: number | null; show: (i: number, item: number | null) => void; pick: (i: number) => void; setHot: (id: string | null) => void; q: string };

function StepBody({ f, i, meta, sel, hl, show, pick, q }: Shared & { f: Frame; i: number }) {
  const code = CODE.has(f.call.tool), on = sel === i, text = f.res?.text ?? "";
  const plot = f.res ? plotOf(text, meta.width, meta.height, code) : null;
  const hits = q ? text.split("\n").filter((l) => l.toLowerCase().includes(q.toLowerCase())) : [];
  const args = Object.entries(f.call).filter(([k, v]) => !["type", "id", "tool", "at_ms", "agent"].includes(k) && v != null);
  const asked = code ? f.call.code ?? "(no code in this call)" : args.map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`).join("\n");
  return (
    <div className="stepmore">
      <div className="chips" role="group" aria-label="Show on the X-ray">
        <button className={on && hl == null ? "on" : ""} onClick={() => (plot ? show(i, null) : pick(i))}>Show on the X-ray</button>
        {plot?.lines.map((l, j) => <button key={`l${j}`} className={on && hl === j ? "on" : ""} onClick={() => show(i, j)} title={`${l.length} points`}>{named(plot.labels[j], "Line", j)}</button>)}
        {plot?.points.map((p, j) => <button key={`p${j}`} className={on && hl === plot.lines.length + j ? "on" : ""} onClick={() => show(i, plot.lines.length + j)} title={`${p[0]}, ${p[1]}`}>{named(plot.pointLabels[j], "Point", j)}</button>)}
        {plot?.note && <small>{plot.note}</small>}
      </div>
      {asked && <><h4>{code ? (f.call.tool === "write_file" ? `Script ${f.call.path ?? ""}` : "Code") : `Request: ${f.call.tool}`}<button className="link" onClick={() => copy(asked)}>Copy</button></h4><pre>{asked}</pre></>}
      <h4>Answer{hits.length > 0 && `, ${hits.length} matching line${hits.length > 1 ? "s" : ""}`}{text && <button className="link" onClick={() => copy(text)}>Copy</button>}</h4>
      {f.res && !hits.length && isMarkdown(f.call.tool, f.call.path) ? <Markdown text={text} /> : <pre>{f.res ? (hits.length ? hits.join("\n") : text) : f.status === "stopped" ? "The run ended before an answer came." : "Waiting for the answer."}</pre>}
    </div>
  );
}

function StepRow(p: Shared & { f: Frame; i: number; t0: number }) {
  const { f, i, t0, sel, setHot } = p, on = sel === i;
  const [open, setOpen] = useState(on), row = useRef<HTMLDetailsElement>(null);
  useEffect(() => { if (on) { setOpen(true); row.current?.scrollIntoView({ block: "nearest" }); } }, [on]);
  return (
    <details ref={row} className={`sl ${f.status} ${on ? "on" : ""}`} open={open} onToggle={(e) => setOpen(e.currentTarget.open)}
      onMouseEnter={() => setHot(f.id)} onMouseLeave={() => setHot(null)}>
      <summary><span className="n">{f.n}</span><b>{f.title}</b>
        <em>{statusLabel(f)}, {clock((f.t1 ?? f.t0) - t0)}{(f.status === "refused" || f.status === "working") && f.note ? `: ${f.note}` : ""}</em></summary>
      {open && <StepBody {...p} />}
    </details>
  );
}

export default function Steps({ frames, ...rest }: Omit<Shared, "q"> & { frames: Frame[] }) {
  const [q, setQ] = useState("");
  const [shut, setShut] = useState<Record<string, boolean>>({}); // groups the dentist opened (false) or closed (true)
  const { sel } = rest, picked = sel != null ? frames[sel] : null;
  const all = groups(frames), mine = picked && all.find((g) => g.items.some((x) => x.f === picked))?.name;
  useEffect(() => { if (mine) setShut((s) => ({ ...s, [mine]: false })); }, [mine, sel]);
  if (!frames.length) return null;
  const found = all.map((g) => ({ ...g, hits: q ? g.items.filter((x) => matches(x.f, q)) : g.items })).filter((g) => g.hits.length);
  return (
    <section className="steps" aria-label="Steps by agent">
      <h3>Steps by agent</h3>
      <input type="search" placeholder="Find in titles, code and answers" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find in the steps" />
      {q && !found.length && <p className="dimnote">No step contains “{q}”.</p>}
      {found.map((g) => {
        const open = q ? true : shut[g.name] === false || (all.length === 1 && shut[g.name] == null), last = g.items.at(-1)!.f;
        return (
          <div className="agentgroup" key={g.name}>
            <button className="agenthead" aria-expanded={open} disabled={!!q} onClick={() => setShut((s) => ({ ...s, [g.name]: open }))}>
              <b>{g.name}</b>
              <span>{q ? `${g.hits.length} of ` : ""}{g.items.length} step{g.items.length === 1 ? "" : "s"}{g.refused ? `, ${g.refused} refused` : ""}</span>
              <small>{g.working ? "Now: " : "Last: "}{last.title}</small>
            </button>
            {open && g.hits.map(({ f, i }) => <StepRow key={f.id} f={f} i={i} t0={frames[0].t0} q={q} {...rest} />)}
          </div>
        );
      })}
    </section>
  );
}
