import { useEffect, useRef, useState, type ReactNode } from "react";
import { flagged, type Canal, type Doctor, type Meta, type Result } from "../api";
import Markdown from "../Markdown";
import { METHOD_NAMES } from "../methodNames";
import { PAIRED, type Finding } from "../frames";
import { distanceText, lengthText, rows, type Line, type Row } from "../lines";
import Icon from "../shell/Icon";

const curv = (a: number) => (a < 10 ? "slight" : a <= 30 ? "moderate" : "high");
const names = (methods: string[]) => methods.map((m) => METHOD_NAMES[m] ?? m).join(", ");

/** one line of the list. Selecting it zooms the X-ray to it and opens its details below. */
function RowCard({ id, on, pick, setHot, children, details }: {
  id: string; on: boolean; pick: (id: string | null) => void; setHot: (id: string | null) => void; children: ReactNode; details?: ReactNode;
}) {
  return (
    <li className={`row ${on ? "on" : ""}`} data-fid={id} onMouseEnter={() => setHot(id)} onMouseLeave={() => setHot(null)}>
      <button type="button" className="rowmain" aria-expanded={on} title={on ? "Close and show the whole tooth" : "Show on the X-ray"}
        onClick={() => pick(on ? null : id)} onFocus={() => setHot(id)} onBlur={() => setHot(null)}>{children}</button>
      {on && details && <div className="rowmore">{details}</div>}
    </li>
  );
}

function CanalDetails({ c, replaced, pick }: { c: Canal; replaced: boolean; pick: (id: string) => void }) {
  return <>
    {c.review?.status === "flagged" && <p className="warn">Flagged: {c.review.why || "the agents did not accept it"}</p>}
    {c.paired && <p className="warn">{PAIRED[c.paired.verdict ?? "none"].replace(/([^?])$/, "$1.")} {c.paired.reason ?? "The dark band is double width with two dark lines inside."} An oval or C-shaped canal can look the same: check with an angled view or CBCT.
      {" "}<button type="button" className="link" onClick={() => pick(`p:${c.id}`)}>Show the wide part</button></p>}
    {replaced && <p>The agent redrew this canal. The tracer's first line is under “Not in the result”.</p>}
    <dl>
      <dt>Working length, estimate</dt><dd>{c.working_length_est_mm != null ? `${c.working_length_est_mm} mm` : "unknown"}</dd>
      <dt>Curvature</dt><dd>{c.schneider_deg}° ({curv(c.schneider_deg)})</dd>
      <dt title={c.confidence_basis}>Confidence score</dt><dd>{c.confidence_pct ?? Math.round(c.confidence * 100)}%</dd>
      {c.probability != null && <><dt>Mean canal probability</dt><dd>{c.probability.toFixed(2)}</dd></>}
      <dt>Length / root length</dt><dd>{c.length_ratio ?? "unknown"}</dd>
      <dt>Width / root width</dt><dd>{c.width_ratio ?? "unknown"}{c.width_ratio_apical != null ? `, near the apex ${c.width_ratio_apical}` : ""}</dd>
      <dt>Found by</dt><dd>{names(c.methods)}</dd>
    </dl>
    {c.narrow && <p className="warn">Narrow: possible calcification</p>}
  </>;
}

const SOURCE = { tracer: "Tracer", agent: "Agent", dentist: "You", refused: "Refused" };

/** every canal as a row, by root: who drew it, its length, its flag and how far it is from the dentist's own trace */
export default function CanalsPanel({ lines, traces, r, meta, items, sel, pick, setHot, final, switches, onDraw, onFeedback }: {
  lines: Line[]; traces: Doctor["traces"]; r: Result | null; meta: Meta; items: Finding[]; sel: string | null; pick: (id: string | null) => void; setHot: (id: string | null) => void;
  final: { run_id?: string; script: string; search_log: string; plan?: string; export?: boolean } | null;
  switches: ReactNode; onDraw: (() => void) | null; onFeedback: (() => void) | null;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false);
  const i = items.findIndex((x) => x.id === sel);
  useEffect(() => {
    if (sel) box.current?.querySelector(`[data-fid="${CSS.escape(sel.replace(/^p:/, "c:"))}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);
  useEffect(() => {
    if (!playing) return;
    if (i >= items.length - 1) { setPlaying(false); return; }
    const t = setTimeout(() => pick(items[i + 1].id), 2500);
    return () => clearTimeout(t);
  }, [playing, i, items]); // eslint-disable-line
  const choose = (id: string | null) => { setPlaying(false); pick(id); };
  const go = (d: number) => choose(items[Math.min(items.length - 1, Math.max(0, i + d))].id);
  const play = () => {
    if (playing) { setPlaying(false); return; }
    if (i < 0 || i >= items.length - 1) pick(items[0].id);
    setPlaying(true);
  };

  const { used, unused } = rows(lines, traces);
  const row = ({ id, line, near }: Row) => {
    const c = line.canal;
    return (
      <RowCard key={id} id={id} on={sel === id || (!!c && sel === `p:${c.id}`)} pick={choose} setHot={setHot}
        details={c && <CanalDetails c={c} pick={choose} replaced={unused.some((u) => u.line.source === "tracer" && u.line.label === `T ${c.id}`)} />}>
        <b className={`rowname ${line.source}`}>{line.label}</b>
        <span className="rowlen">{line.source === "refused" ? "" : lengthText(line, meta.mm_per_px)}</span>
        <span className="rowtags">{line.flagged && <em className="flag">Flagged</em>}{c?.paired && <em className="flag">{c.paired.verdict === "one" ? "1 wide canal" : "2 canals?"}</em>}{line.source === "dentist" && <em>Yours</em>}</span>
        <span className="rownote">{c ? `${SOURCE[line.source]}, ${c.kind} canal` : line.source === "dentist" ? "Your trace" : `${SOURCE[line.source]}: ${line.note}`}</span>
        {near && <span className="rownote">{distanceText(near, meta.mm_per_px)}</span>}
      </RowCard>
    );
  };
  const loose = used.filter((u) => u.root == null);
  const doubts = items.filter((x) => /^[rf]:/.test(x.id));
  const doubt = (x: Finding) => {
    const k = +x.id.slice(2), cand = x.id[0] === "r" ? r!.hidden_search.rejected[k] : null;
    return (
      <RowCard key={x.id} id={x.id} on={sel === x.id} pick={choose} setHot={setHot}
        details={cand ? <p>Seen by {names(cand.methods) || "no single method"}{cand.length_mm != null ? `, ${cand.length_mm} mm long` : ""}{cand.from_orifice_mm != null ? `, starts ${cand.from_orifice_mm} mm from the orifice` : ""}.</p>
          : <p>Fast break: {r!.fast_breaks[k].kind}</p>}>
        <b className="rowname">{x.n}</b><span className="rowlen">{x.title}</span><span className="rowtags" />
        <span className="rownote">{x.note}{x.pct != null ? `, probability ${x.pct}%` : ""}</span>
      </RowCard>
    );
  };

  return (
    <div className="findings canals" ref={box}>
      {lines.length > 0 && switches}
      {!r && <p className="empty">{traces.length ? "No analysis yet. These are your own traces." : "No canals yet. Run the analysis in the Agent tab, or draw a canal yourself."}</p>}
      {r?.verification_notes && <details className="step" open><summary>Provisional canal review</summary><Markdown text={r.verification_notes} /></details>}
      {r && !r.verification_notes && r.review_status !== "reviewed" && <p className="notice">{r.review_status === "pending_retrace"
        ? "The mask changed without a successful retrace. These paths belong to the previous mask."
        : r.review_status === "flagged" ? `The agents did not accept ${flagged(r)}. Check them on the X-ray.`
        : "No completed AI review for these traces."}</p>}
      {r && <div className="toothline">
        <b>{r.fdi ? `Tooth ${r.fdi}` : "Selected tooth"}</b>
        <span>{r.root_count} root{r.root_count === 1 ? "" : "s"}, {r.canal_count} canal{r.canal_count === 1 ? "" : "s"}{r.tooth_length_mm != null ? `, ${r.tooth_length_mm} mm long` : ""}</span>
        {items.length > 0 && <div className="walk" role="group" aria-label="Walk through the findings">
          <button className="tbtn" onClick={() => go(-1)} aria-label="Previous finding"><Icon name="prev" /></button>
          <button className="tbtn" onClick={play} aria-label={playing ? "Pause" : "Play"}><Icon name={playing ? "pause" : "play"} /></button>
          <button className="tbtn" onClick={() => go(1)} aria-label="Next finding"><Icon name="next" /></button>
          <span aria-live="polite">{i < 0 ? `${items.length} finding${items.length > 1 ? "s" : ""}` : `${i + 1} of ${items.length}`}</span>
        </div>}
      </div>}

      {r?.roots.map((root) => {
        const own = used.filter((u) => u.root === root.root);
        return (
          <section key={root.root} aria-label={`Root ${root.root}`}>
            <h3>{/^root \d+$/i.test(root.name) ? root.name : `Root ${root.root}, ${root.name.toLowerCase()}`} <span>Vertucci {root.vertucci_type ?? "unknown"} ({root.configuration})</span></h3>
            <p className="rootnote">{root.form}, {root.curvature} curvature ({root.max_schneider_deg}°), {root.shape}
              {root.dilaceration && <strong> Dilaceration {root.dilaceration.deg}°{root.dilaceration.at_mm != null ? ` at ${root.dilaceration.at_mm} mm` : ""}.</strong>}</p>
            {own.length ? <ul className="rows">{own.map(row)}</ul> : <p className="warn">No canal found in this root.</p>}
          </section>
        );
      })}
      {loose.length > 0 && <section aria-label="Your other traces">{r && <h3>Your traces with no matching canal</h3>}<ul className="rows">{loose.map(row)}</ul></section>}
      {onDraw && <button type="button" className="ghost" onClick={onDraw}><Icon name="draw" />Draw canal</button>}

      {unused.length > 0 && <details className="fold" open={unused.some((u) => u.id === sel) || undefined}>
        <summary>Not in the result ({unused.length})</summary><ul className="rows">{unused.map(row)}</ul></details>}
      {doubts.length > 0 && <details className="fold" open={doubts.some((x) => x.id === sel) || undefined}>
        <summary>To double-check ({doubts.length})</summary><ul className="rows">{doubts.map(doubt)}</ul></details>}
      {r && <ResultNotes r={r} final={final} />}
      {r && final && <div className="bar">
        <a className="export" href={`/api/cases/${final.run_id ?? meta.id}/report.pdf`} download>Report (PDF)</a>
        {final.export !== false && <a className="export" href={`/api/cases/${final.run_id ?? meta.id}/export.zip`} download>Masks, traces, measurements (ZIP)</a>}
        {onFeedback && r.review_status !== "pending_retrace" && <button type="button" className="ghost" onClick={onFeedback}>Approve or correct this run</button>}
      </div>}
    </div>
  );
}

type Final = { run_id?: string; script: string; search_log: string; plan?: string; export?: boolean };

/** how the count and the search came about: closed until asked for */
function ResultNotes({ r, final }: { r: Result; final: Final | null }) {
  const seen = Object.entries(r.findings ?? {}).filter(([, v]) => v === true).map(([k]) => k === "apical_periodontitis" ? "possible apical radiolucency" : k.replace(/_/g, " "));
  return <>
    <p className="rootnote">Also seen on this tooth: {seen.length ? seen.join(", ") : "no filling, crown, root filling or apical lesion"}.</p>
      {r.canal_count_probability && (
        <details className="fold">
          <summary>Number of canals: probability</summary>
          {Object.entries(r.canal_count_probability.distribution).map(([n, p]) => (
            <div className="cbar" key={n}>
              <span>{n} canals</span>
              <div><i style={{ width: `${p}%` }} /><em style={{ left: `${r.canal_count_probability!.prior[n] ?? 0}%` }} title="literature prevalence" /></div>
              <b>{p}%</b><u>prevalence {r.canal_count_probability!.prior[n] ?? "<1"}%</u>
            </div>
          ))}
          <p className="dimnote">{r.canal_count_probability.basis}. Estimate from this view + literature prevalence, not a measured accuracy.</p>
        </details>
      )}
      <details className="fold">
        <summary>How the hidden-canal search ran</summary>
        <p>{r.hidden_search.methods_run.map((m) => METHOD_NAMES[m] ?? m).join(", ")}{r.hidden_search.enhance !== "none" ? `, ${r.hidden_search.enhance}` : ""}: {r.hidden_search.candidates} candidates, {r.hidden_search.accepted} confirmed by ≥{r.hidden_search.min_agree} technique families, {r.hidden_search.rejected.length} unconfirmed candidates (thin traces, coloured by probability).</p>
      </details>
      {(r.notes.length > 0 || (r.method?.length ?? 0) > 0) && (
        <details className="fold notes"><summary>Notes and method</summary>
          {r.notes.map((n, i) => <p key={i}>{n}</p>)}
          {r.method?.map((m, i) => <p key={`m${i}`} className="method">{m}</p>)}
        </details>
      )}
      {final?.plan && !r.verification_notes && <details className="step" open><summary>Summary by the agents (not validated)</summary><Markdown text={final.plan} /></details>}
      {final?.search_log && <details className="step"><summary>Search log</summary><Markdown text={final.search_log} /></details>}
      {final?.script && <details className="step"><summary>Code used</summary><pre className="python">{final.script}</pre></details>}
      <p className="disclaimer">Hidden canals are candidates from one 2-D view. Working length is a planning estimate: confirm with an apex locator / radiograph.</p>
  </>;
}
