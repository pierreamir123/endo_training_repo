import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { flagged, sendFeedback, type Doctor, type Meta, type Result } from "../api";
import { Thumb } from "../Activity";
import { METHOD_NAMES } from "../methodNames";
import type { Finding } from "../frames";
import { distanceText, matched, type Line, type Nearest } from "../lines";
/** 0..100 as a ring in the finding's colour */
function Ring({ pct, label }: { pct: number; label: string }) {
  return (
    <span className="ring" role="img" aria-label={`${label} ${pct}%`} title={label}>
      <svg viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="15.9" /><circle className="val" cx="18" cy="18" r="15.9" pathLength={100} strokeDasharray={`${pct} 100`} /></svg>
      <b>{pct}<small>%</small></b>
    </span>
  );
}

/** Schneider angle on a slight / moderate / high track (breaks at 10 and 30 degrees, scale ends at 45) */
function Curve({ deg }: { deg: number }) {
  const word = deg < 10 ? "slight" : deg <= 30 ? "moderate" : "high";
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
function FindingCard({ f, meta, r, sel, pick, setHot, line, near, children }: {
  line?: Line; near?: Nearest | null; f: Finding; meta: Meta; r: Result; sel: string | null; pick: (id: string | null) => void; setHot: (id: string | null) => void; children?: ReactNode;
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
      {line && <p className="fsrc"><i className={`src ${line.source}`} aria-hidden="true" />{line.source === "agent" ? "Drawn by the agent" : "Drawn by the tracer"}{line.flagged ? " · Flagged" : ""}{near ? ` · ${distanceText(near, meta.mm_per_px)}` : ""}</p>}
      {children && <details><summary>Details</summary>{children}</details>}
    </div>
  );
}

const union = (items: Finding[]) => {
  const b = items.flatMap((x) => (x.box ? [x.box] : []));
  return b.length ? [Math.min(...b.map((x) => x[0])), Math.min(...b.map((x) => x[1])), Math.max(...b.map((x) => x[2])), Math.max(...b.map((x) => x[3]))] : null;
};

export default function FindingsPanel({ lines, traces, r, meta, items, sel, pick, setHot, final }: {
  lines: Line[]; traces: Doctor["traces"]; r: Result; meta: Meta; items: Finding[]; sel: string | null; pick: (id: string | null) => void; setHot: (id: string | null) => void;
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
  const card = (id: string, children?: ReactNode) => {
    const f = items.find((x) => x.id === id);
    const line = lines.find((l) => l.canal && id === `c:${l.canal.id}`);
    return f && <FindingCard key={id} line={line} near={line && matched(line, lines, traces)} f={f} meta={meta} r={r} sel={sel} pick={(x) => { setPlaying(false); pick(x); }} setHot={setHot}>{children}</FindingCard>;
  };
  const [fb, setFb] = useState<"" | "correct">("");
  const [corr, setCorr] = useState({ canal_count: "", vertucci_type: "", working_length_mm: "" });
  const [comment, setComment] = useState("");
  const [sent, setSent] = useState("");
  const curv = (a: number) => (a < 10 ? "slight" : a <= 30 ? "moderate" : "high");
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
        : r.review_status === "flagged" ? `The agents did not accept ${flagged(r)}. Check them on the film.`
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
              {c.review?.status === "flagged" && <p className="warn">Flagged: {c.review.why || "not accepted by the agents"}</p>}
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
      {final && <a className="export" href={`/api/cases/${final.run_id ?? caseId}/export.zip`} download>Export masks, traces and measurements (ZIP)</a>}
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
