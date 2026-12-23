/** Every piece of code the agents ran in the sandbox, with its output. Each line or point the code printed with
 *  cvout.emit (or any coordinates in the text) is a chip: click it to light that item up on the X-ray and zoom to it. */
import { useState } from "react";
import type { Frame } from "./frames";
import type { Meta } from "./api";
import { plotOf } from "./plot";

const CODE = new Set(["execute", "write_file", "edit_file"]);
const copy = (s: string) => navigator.clipboard?.writeText(s).catch(() => undefined);

export default function CodeRuns({ frames, meta, cur, hl, show }: {
  frames: Frame[]; meta: Meta; cur: Frame | null; hl: number | null; show: (frameIndex: number, item: number | null) => void;
}) {
  const [filter, setFilter] = useState("");
  const runs = frames.map((f, i) => ({ f, i })).filter(({ f }) => CODE.has(f.call.tool));
  if (!runs.length) return null;
  return (
    <section className="coderuns" aria-label="code the agents ran">
      <h3>Code the agents ran ({runs.length})</h3>
      <input className="crfilter" placeholder="filter outputs…" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="filter outputs" />
      {runs.map(({ f, i }, k) => {
        const text = f.res?.text ?? "";
        const plot = f.res ? plotOf(text, meta.width, meta.height, true) : null;
        const lines = filter ? text.split("\n").filter((l) => l.toLowerCase().includes(filter.toLowerCase())).join("\n") : text;
        const on = cur?.id === f.id;
        return (
          <details key={f.id} className={`cr ${f.status} ${on ? "on" : ""}`} open={on || k === runs.length - 1}>
            <summary>
              <span className="n">{k + 1}</span><span className="ic" aria-hidden="true">{f.icon}</span>
              <b>{f.call.agent ? `${f.call.agent} · ` : ""}{f.title}</b>
              <em>{f.t1 == null ? "running…" : f.status === "refused" ? "failed" : "done"}</em>
            </summary>
            <div className="crbody">
              <div className="crhead">
                <span>{f.call.tool === "write_file" ? `Script ${f.call.path ?? ""}` : "Code"}</span>
                <button className="ghost" onClick={() => copy(f.call.code ?? "")}>Copy code</button>
              </div>
              <pre className="python">{f.call.code ?? "(no code in this call)"}</pre>
              <div className="crhead">
                <span>Output</span>
                <button className="ghost" onClick={() => copy(text)}>Copy output</button>
              </div>
              {plot && (
                <div className="chips" role="group" aria-label="items drawn from the output">
                  {plot.title && <b>{plot.title}</b>}
                  <button className={on && hl == null ? "on" : ""} onClick={() => show(i, null)}>All on X-ray</button>
                  {plot.lines.map((l, j) => (
                    <button key={`l${j}`} className={on && hl === j ? "on" : ""} onClick={() => show(i, j)} title={`${l.length} points`}>
                      {plot.labels[j] || `line ${j + 1}`}
                    </button>
                  ))}
                  {plot.points.map((p, j) => (
                    <button key={`p${j}`} className={on && hl === plot.lines.length + j ? "on" : ""} onClick={() => show(i, plot.lines.length + j)} title={`${p[0]}, ${p[1]}`}>
                      {plot.pointLabels[j] || `point ${j + 1}`}
                    </button>
                  ))}
                  {plot.note && <small>{plot.note}</small>}
                </div>
              )}
              <pre>{f.res ? lines || "(no output lines match the filter)" : "running…"}</pre>
            </div>
          </details>
        );
      })}
    </section>
  );
}
