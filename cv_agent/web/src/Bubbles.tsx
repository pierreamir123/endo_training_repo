/** Transparent bubbles over the X-ray for what the agent is doing right now. Calls the model sent in one reply run in
 *  parallel: they pop up together under a "parallel" header, and each fades a moment after its answer arrives. */
import { useEffect, useState } from "react";
import type { Frame } from "./frames";

const LINGER = 2200; // ms a finished call stays on screen
const secs = (ms: number) => `${Math.max(0, Math.floor(ms / 1000))}s`;

export default function Bubbles({ frames, running }: { frames: Frame[]; running: boolean }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!running && !frames.some((f) => f.t1 && Date.now() - f.t1 < LINGER)) return;
    const t = setInterval(() => setNow(Date.now()), 400);
    return () => clearInterval(t);
  }, [running, frames]);

  const live = frames.filter((f) => f.t1 == null && running);
  const gone = frames.filter((f) => f.t1 != null && now - f.t1 < LINGER).slice(-3);
  const shown = [...gone, ...live].slice(-6);
  if (!shown.length) return null;
  return (
    <div className="bubbles" aria-hidden="true">
      {live.length > 1 && <div className="bubblehead">Working in parallel · {live.length}</div>}
      {shown.map((f) => {
        const idx = live.indexOf(f);
        return (
          <div key={f.id} className={`bubble ${f.t1 == null ? "live" : f.status}`} style={{ animationDelay: `${(idx < 0 ? 0 : idx) * 90}ms, ${(idx < 0 ? 0 : idx) * 0.5}s` }}>
            <span className="bicon">{f.icon}</span>
            <span className="btext">
              <b>{f.title}</b>
              <small>
                {f.call.agent ? `${f.call.agent} · ` : ""}{f.t1 == null ? `${live.length > 1 ? `parallel ${idx + 1}/${live.length} · ` : ""}working ${secs(now - f.t0)}` : f.status === "refused" ? `refused · ${f.note}` : "done"}
              </small>
            </span>
            {f.t1 == null && <span className="spin" />}
          </div>
        );
      })}
    </div>
  );
}
