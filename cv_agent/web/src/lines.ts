/** Every canal line on the X-ray, with who drew it, and how far a line is from the dentist's own trace. */
import type { Canal, Doctor, EditEv, Pt, Result } from "./api";
import { plainReason } from "./frames.ts";

export type Source = "tracer" | "agent" | "dentist" | "refused";
export type Line = {
  key: string; label: string; source: Source; points: Pt[];
  canal: Canal | null;   // set when the line is in the result on screen
  flagged: boolean;      // the agents did not accept it
  note: string;          // why it is not a current canal
};

export const sourceOf = (c: Canal): Source => (c.methods.length === 1 && c.methods[0] === "ai-edit" ? "agent" : "tracer");
const same = (a: Pt[], b: Pt[]) => JSON.stringify(a) === JSON.stringify(b);

/** the tracer's own canals: of its latest run, as they were before any agent changed or removed one */
function tracerCanals(history: Result[]) {
  let own: Canal[] = [];
  for (const r of history) {
    const now = r.canals.filter((c) => sourceOf(c) === "tracer");
    // a tracer line that was not there before means the tracer ran again, so its earlier lines are out of date
    if (now.some((c) => !own.some((o) => o.id === c.id && same(o.centreline, c.centreline)))) own = now;
  }
  return own;
}

/** history = the results up to the one on screen; final = that one with its review, if the run has ended */
export function lines(history: Result[], final: Result | null, rec: Pick<Doctor, "traces">, edits: (EditEv & { n: number; attempt: number })[]): Line[] {
  const shown = final ?? history.at(-1) ?? null, out: Line[] = [];
  const line = (source: Source, label: string, points: Pt[], more: Partial<Line> = {}) => {
    if (points.length > 1) out.push({ key: `${source}:${label}:${out.length}`, label, source, points, canal: null, flagged: false, note: "", ...more });
  };
  if (shown) {
    edits.filter((e) => e.status === "rejected" && e.tried && e.attempt < Math.max(1, history.length)).forEach((e, i) =>
      line("refused", `R${i + 1}`, e.tried!, { note: `${e.canal_id ? e.canal_id + ": " : ""}${plainReason(e.text)}` }));
    for (const c of tracerCanals(history)) {
      const now = shown.canals.find((x) => x.id === c.id);
      if (!now || sourceOf(now) === "agent") line("tracer", `T ${c.id}`, c.centreline, { note: now ? "replaced by the agent" : "removed by the agent" });
    }
    for (const c of shown.canals)
      line(sourceOf(c), `${sourceOf(c) === "agent" ? "A" : "T"} ${c.id}`, c.centreline, { canal: c, flagged: c.review?.status === "flagged" });
  }
  rec.traces.forEach((t, i) => line("dentist", dentistLabel(t, i), t.points));
  return out;
}
const dentistLabel = (t: { label: string }, i: number) => `D${i + 1}${t.label ? " " + t.label : ""}`;

/** points at most 2 px apart along a line, so a long straight stretch counts by its length */
function walk(l: Pt[]) {
  const out: Pt[] = [l[0]];
  for (let i = 1; i < l.length; i++) {
    const [a, b] = [l[i - 1], l[i]], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2));
    for (let k = 1; k <= n; k++) out.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
  }
  return out;
}
function toLine(p: Pt, l: Pt[]) {
  let best = Infinity;
  for (let i = 1; i < l.length; i++) {
    const [ax, ay] = l[i - 1], dx = l[i][0] - ax, dy = l[i][1] - ay;
    const t = Math.min(1, Math.max(0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy || 1)));
    best = Math.min(best, Math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy));
  }
  return best;
}
/** px between two lines, measured from both sides: a line that stops early shows its missing end in `max` */
export function distance(a: Pt[], b: Pt[]) {
  const d = [...walk(a).map((p) => toLine(p, b)), ...walk(b).map((p) => toLine(p, a))].sort((x, y) => x - y);
  const px = (x: number) => Math.round(x * 10) / 10; // a pixel is the finest thing a trace can say
  return { median: px(d[Math.floor(d.length / 2)]), max: px(d.at(-1)!) };
}
export type Nearest = { label: string; median: number; max: number };
/** the dentist trace this line is closest to */
export function nearest(points: Pt[], traces: Doctor["traces"]): Nearest | null {
  return traces.flatMap((t, i) => (t.points.length > 1 ? [{ label: dentistLabel(t, i), ...distance(points, t.points) }] : []))
    .sort((a, b) => a.median - b.median)[0] ?? null;
}
/** the dentist trace of this canal: the nearest one, unless another canal in the result is closer to it */
export function matched(line: Line, all: Line[], traces: Doctor["traces"]): Nearest | null {
  const near = nearest(line.points, traces);
  const t = near && traces.find((x, i) => dentistLabel(x, i) === near.label);
  return t && !all.some((o) => o.canal && o !== line && distance(o.points, t.points).median < near.median) ? near : null;
}
export function distanceText(n: Nearest, mmPerPx: number | null) {
  const say = (px: number) => (mmPerPx ? `${(px * mmPerPx).toFixed(2)} mm` : `${Math.round(px)} px`);
  return `Distance to your trace ${n.label}: median ${say(n.median)}, largest ${say(n.max)}`;
}

export type Row = { id: string; line: Line; root: number | null; near: Nearest | null };
/** the Canals list: every canal of the result with the dentist's trace of it below, and the lines that are not in the result */
export function rows(all: Line[], traces: Doctor["traces"]): { used: Row[]; unused: Row[] } {
  const canals = all.filter((l) => l.canal).map((l) => ({ id: `c:${l.canal!.id}`, line: l, root: l.canal!.root as number | null, near: matched(l, all, traces) }));
  const mine = all.filter((l) => l.source === "dentist").map((l) => ({ id: l.key, line: l, root: canals.find((c) => c.near?.label === l.label)?.root ?? null, near: null }));
  return {
    used: [...canals.flatMap((c) => [c, ...mine.filter((m) => canals.find((k) => k.near?.label === m.line.label) === c)]), ...mine.filter((m) => m.root == null)],
    unused: all.filter((l) => !l.canal && l.source !== "dentist").map((l) => ({ id: l.key, line: l, root: null, near: null })),
  };
}
export function lengthText(l: Line, mmPerPx: number | null) {
  if (l.canal?.length_mm != null) return `${l.canal.length_mm.toFixed(1)} mm`;
  const px = l.canal?.length_px ?? l.points.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - l.points[i][0], p[1] - l.points[i][1]), 0);
  return mmPerPx ? `${(px * mmPerPx).toFixed(1)} mm` : `${Math.round(px)} px`;
}
