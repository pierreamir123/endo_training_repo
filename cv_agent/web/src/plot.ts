/** Pull image coordinates out of a tool's text output so they can be drawn on the X-ray, and clicked one by one.
 *  1. `PLOT: {"title", "lines": {label: [[x, y], ...]}, "points": {label: [x, y]}, "note"}` lines (cvout.emit in the agent's code);
 *  2. else any `"from": [x, y], "to": [x, y]` segment, `[[x, y], ...]` list, or lone `[x, y]`. */
export type Pt = [number, number];
export type Plot = { lines: Pt[][]; points: Pt[]; labels: string[]; pointLabels: string[]; title?: string; note?: string };

const NUM = String.raw`-?\d+(?:\.\d+)?`;
const PAIR = new RegExp(String.raw`\[\s*(${NUM})\s*,\s*(${NUM})\s*\]`, "g");
const LIST = new RegExp(String.raw`\[\s*(?:\[\s*${NUM}\s*,\s*${NUM}\s*\]\s*,?\s*){2,}\]`, "g");
const SEG = new RegExp(String.raw`"from":\s*\[\s*(${NUM})\s*,\s*(${NUM})\s*\],\s*"to":\s*\[\s*(${NUM})\s*,\s*(${NUM})\s*\]`, "g");

/** strict: only `PLOT:` lines count (the agent's own code decides what is drawn); else any coordinates in the text are drawn too */
export function plotOf(text: string | undefined, w: number, h: number, strict = false): Plot | null {
  if (!text) return null;
  const ok = (p: Pt) => Number.isFinite(p[0]) && Number.isFinite(p[1]) && p[0] >= 0 && p[1] >= 0 && p[0] <= w && p[1] <= h;
  const out: Plot = { lines: [], points: [], labels: [], pointLabels: [] };
  let tagged = false;
  for (const ln of text.split("\n")) {
    if (!ln.startsWith("PLOT: ")) continue;
    try {
      const j = JSON.parse(ln.slice(6)) as { title?: string; note?: string; lines?: Record<string, Pt[]>; points?: Record<string, Pt> };
      tagged = true;
      out.title = j.title ?? out.title; out.note = j.note ?? out.note;
      for (const [k, l] of Object.entries(j.lines ?? {})) if (l.length > 1 && l.every(ok)) { out.lines.push(l); out.labels.push(k); }
      for (const [k, p] of Object.entries(j.points ?? {})) if (ok(p)) { out.points.push(p); out.pointLabels.push(k); }
    } catch { /* a PLOT line that is not JSON is ordinary text */ }
  }
  if (!tagged && !strict) {
    let rest = text;
    for (const m of text.matchAll(SEG)) { const a: Pt = [+m[1], +m[2]], b: Pt = [+m[3], +m[4]]; if (ok(a) && ok(b)) { out.lines.push([a, b]); out.labels.push(String(out.lines.length)); } }
    rest = rest.replace(SEG, " ");
    for (const m of rest.matchAll(LIST)) {
      const l = [...m[0].matchAll(PAIR)].map((p) => [+p[1], +p[2]] as Pt);
      if (l.every(ok)) { out.lines.push(l); out.labels.push(String(out.lines.length)); }
    }
    rest = rest.replace(LIST, " ");
    for (const m of rest.matchAll(PAIR)) { const p: Pt = [+m[1], +m[2]]; if (ok(p) && out.points.length < 200) { out.points.push(p); out.pointLabels.push(""); } }
  }
  return out.lines.length || out.points.length ? out : null;
}

/** padded box around one item of a plot: index < lines.length = a line, else a point */
export function itemBox(p: Plot, i: number, pad = 80): [number, number, number, number] {
  const pts = i < p.lines.length ? p.lines[i] : [p.points[i - p.lines.length]];
  const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
}
