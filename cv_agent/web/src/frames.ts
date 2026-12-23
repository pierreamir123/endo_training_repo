/** What the agent is doing, in the dentist's words, derived from the run's `call` / `result` / `attempt` events. */
import type { CallEv, Event, Result, ResultEv } from "./api";

export type Box = [number, number, number, number];
export type Frame = {
  id: string; n: number; call: CallEv; res: ResultEv | null; t0: number; t1: number | null;
  attempt: number;          // index into `attempts`: the traces as they were after this step
  status: "working" | "done" | "accepted" | "refused" | "stopped";
  title: string; note: string; box: Box | null; focus: boolean;
};

const ROLES: Record<string, string> = { engineer: "Engineer", endodontist: "Endodontist", anatomy: "Anatomy doctor", orchestrator: "Orchestrator" };
/** "engineer-root-2" -> "Engineer, root 2"; empty when the run does not say */
export function agentName(agent?: string | null) {
  if (!agent) return "";
  const [role, root] = agent.split("-root-");
  return (ROLES[role] ?? role) + (root ? `, root ${root}` : "");
}
export const byAgent = (agent?: string | null) => (agent ? `${agentName(agent)} · ` : "");

const EDITS = new Set(["set_trace", "move_point", "extend_trace", "trim_trace", "accept_candidate", "delete_trace", "edit_mask", "retrace"]);
const id = (c: CallEv) => (c.canal_id ? ` ${c.canal_id}` : "");
const TOOLS: Record<string, (c: CallEv, where: string) => string> = {
  look: (c, w) => (c.box ? `Looking at ${w}` : "Looking at the whole tooth"),
  evidence: (c, w) => (c.box ? `Searching ${w} for hidden canals` : "Searching the tooth for hidden canals"),
  filter_stack: () => "Enhancing dark lines on the tooth",
  lab_candidates: () => "Checking its own image enhancement",
  set_trace: (c) => `Drawing canal${id(c)}`,
  accept_candidate: (c) => `Adding a suggested canal${id(c) ? " as" + id(c) : ""}`,
  delete_trace: (c) => `Removing canal${id(c)}`,
  move_point: (c) => `Adjusting canal${id(c)}`,
  extend_trace: (c) => `Lengthening canal${id(c)}`,
  trim_trace: (c) => `Shortening canal${id(c)}`,
  inspect_original: () => "Inspecting current canal paths",
  search_mask: () => "Comparing graph cut and local threshold masks",
  revise_mask: () => "Revising code after image review",
  refine_mask: () => "Writing and running mask correction code",
  focus_outline: () => "Rechecking uncertain tips on magnified X-rays",
  review_outline: () => "Checking the segmentation at every root tip",
  extend_root: (c) => `Extending the outline near ${id(c)}`,
  mask_ok: () => "Accepting the current segmentation",
  edit_mask: () => "Correcting the tooth outline",
  retrace: () => "Tracing again with the corrected outline",
  check_two_canals: (c) => `Checking if${id(c) || " it"} is two canals`,
  judge_two_canals: (c) => `Deciding if${id(c) || " it"} is two canals`,
  submit_decision: () => "Writing its conclusion",
  task: (c) => `Asking ${agentName(c.to) || "an agent"}${c.brief ? ": " + c.brief.slice(0, 70) : ""}`,
  execute: (c) => { const t = c.code?.match(/^#\s*(.+)$/m)?.[1]; return t ? `Code: ${t.slice(0, 80)}` : "Running an extra image analysis"; },
  write_file: () => "Preparing an extra image analysis",
  edit_file: () => "Preparing an extra image analysis",
  note: () => "Writing a note for the other agents",
  record_review: () => "Recording its review",
  record_anatomy: () => "Recording the anatomy check",
  record_report: () => "Reporting its result",
  case_status: () => "Checking what is left to do",
  measurements: () => "Reading the measurements",
};
const READING = () => "Reading its notes";

const REASONS: [RegExp, string][] = [
  [/somewhere else/i, "the new line is not on that canal"],
  [/budget/i, "it used all its actions for this run"],
  [/editing is closed/i, "too many edits in a row were refused"],
  [/already sent/i, "the same edit was already refused"],
  [/not recorded/i, "it still has suggested canals to check"],
  [/outside/i, "part of the line is outside the tooth"],
  [/zig|sharp|kink/i, "the line turns too sharply for a canal"],
  [/edge|wall/i, "too close to the outer edge of the root"],
  [/duplicate|same (as|canal)|copy|already/i, "it repeats a canal that is already drawn"],
  [/support|evidence|not dark|no dark/i, "not enough sign of a canal there"],
  [/10%|too large|too much/i, "the change is larger than it is allowed to make"],
];
export const plainReason = (text: string) => REASONS.find(([re]) => re.test(text))?.[1] ?? "the safety checks did not allow it";

export function bounds(pts: number[][], pad: number): Box | null {
  if (!pts.length) return null;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
}

/** "the mesial root, apex": third of the tooth from the crown-apex axis; the root is named only when one root's canals are in the box */
export function region(box: number[], r: Result | null) {
  if (!r?.axis) return "this area";
  const [c, a] = [r.axis.crown_xy, r.axis.apex_xy], dx = a[0] - c[0], dy = a[1] - c[1];
  const t = (((box[0] + box[2]) / 2 - c[0]) * dx + ((box[1] + box[3]) / 2 - c[1]) * dy) / (dx * dx + dy * dy || 1);
  const part = t < 0.35 ? "crown" : t < 0.7 ? "middle third" : "apex";
  const inside = new Set(r.canals.filter((k) => k.centreline.some(([x, y]) => x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3])).map((k) => k.root));
  const name = inside.size === 1 ? r.roots.find((x) => inside.has(x.root))?.name : undefined;
  if (part !== "crown" && name && /mesial|distal|buccal|palatal|lingual/i.test(name)) return `the ${name.toLowerCase()} root, ${part}`;
  return part === "crown" ? "the crown" : part === "apex" ? "the apical third" : "the middle third";
}

/** anything that gets a numbered pin and a box on the X-ray: an agent step or a finding */
export type Mark = Pick<Frame, "id" | "n" | "title" | "note" | "box"> & { status: string; focus?: boolean; noun?: string };
export type Finding = Mark & { line: [number, number][] | null; pct?: number | null; deg?: number };

export const PAIRED = { none: "2 canals?", two: "2 canals likely", one: "1 wide canal", unsure: "2 canals? can't tell" };

/** everything in a result that has a place on the X-ray, in reading order: canals by root, then what to double-check */
export function findings(r: Result, pad: number): Finding[] {
  const out: Omit<Finding, "n" | "noun">[] = [];
  for (const root of r.roots) for (const c of r.canals.filter((k) => k.root === root.root))
    out.push({ id: `c:${c.id}`, title: `Canal ${c.id}, ${root.name.toLowerCase().replace(/ root$/, "")} root`, line: c.centreline, box: bounds(c.centreline, pad),
      status: c.kind === "hidden" ? "hidden" : "accepted", pct: c.confidence_pct ?? Math.round(c.confidence * 100), deg: c.schneider_deg,
      note: c.kind === "hidden" ? "Hidden canal" : "Visible canal" });
  for (const c of r.canals) if (c.paired)
    out.push({ id: `p:${c.id}`, title: `${c.id}: ${PAIRED[c.paired.verdict ?? "none"]}`, line: null, box: bounds(c.paired.edges.flat(), pad), status: "two",
      note: c.paired.reason ?? "Wide dark band with two lines inside. Check with an angled view or CBCT." });
  r.hidden_search.rejected.forEach((x, i) => {
    const box = bounds(x.centreline, pad);
    out.push({ id: `r:${i}`, title: `Possible canal in ${box ? region(box, r) : "this tooth"}`, line: x.centreline, box, status: "maybe",
      pct: x.probability != null ? Math.round(x.probability * 100) : null, note: "Not confirmed" });
  });
  r.fast_breaks.forEach((f, i) => out.push({ id: `f:${i}`, title: "Canal fades out suddenly", line: null, box: bounds([f.xy], pad * 2), status: "break",
    note: f.from_orifice_mm != null ? `${f.from_orifice_mm} mm from the orifice` : "Check for a split or calcification" }));
  return out.map((x, i) => ({ ...x, n: i + 1, noun: "Finding" }));
}

export type Timed = { e: Event; t: number };

export function frames(evs: Timed[], running: boolean, pad: number): Frame[] {
  const out: Frame[] = [], waiting = new Set<Frame>(), results: Result[] = [];
  for (const { e, t } of evs) {
    if (e.type === "attempt") {
      results.push(e.result);
      waiting.forEach((f) => { f.attempt = results.length - 1; });
      waiting.clear();
    } else if (e.type === "call") {
      const attempt = Math.max(0, results.length - 1), r = results[attempt] ?? null;
      const b = e.box?.length === 4 ? (e.box as Box) : bounds(e.points ?? (e.at ? [e.at] : []), pad)
        ?? bounds(r?.canals.find((k) => k.id === e.canal_id)?.centreline ?? [], pad);
      const say = TOOLS[e.tool] ?? READING;
      out.push({ id: e.id, n: out.length + 1, call: e, res: null, t0: t, t1: null, attempt, status: "working",
        title: say(e, b ? region(b, r) : "this area"), note: e.reason ?? "", box: b,
        focus: (e.tool === "look" || e.tool === "evidence") && e.box?.length === 4 });
    } else if (e.type === "mask_review" && e.review.status === "checking" && e.review.message) {
      const f = out.find(x => x.call.tool === "review_outline" && !x.res);
      if (f) f.note = e.review.message;
    } else if (e.type === "result") {
      const f = out.find((x) => x.id === e.id && !x.res);
      if (!f) continue;
      f.res = e; f.t1 = t; f.attempt = Math.max(0, results.length - 1);
      const edit = EDITS.has(f.call.tool);
      f.status = e.status === "rejected" ? "refused" : edit ? "accepted" : "done";
      if (e.edit?.attempt) f.attempt = e.edit.attempt - 1;
      if (f.call.tool === "review_outline") f.note = "";
      if (e.status === "rejected") f.note = ["review_outline", "focus_outline"].includes(f.call.tool) ? e.text : plainReason(e.text);
      else if ((edit && !e.edit?.attempt) || (f.call.tool === "review_outline" && e.text.startsWith("Corrected"))) waiting.add(f);
      f.box ??= bounds(e.edit?.after ?? e.edit?.tried ?? [], pad);
    }
  }
  if (!running) out.forEach((f) => { if (f.status === "working") f.status = "stopped"; });
  return out;
}

export type Group = { name: string; items: { f: Frame; i: number }[]; refused: number; working: number };
/** the steps of each agent, agents in the order they first acted; i = place in the run */
export function groups(all: Frame[]): Group[] {
  const named = all.some((f) => f.call.agent), out = new Map<string, Group>();
  all.forEach((f, i) => {
    const name = agentName(f.call.agent) || (named ? "Orchestrator" : "Agent"); // a team run leaves the orchestrator's own calls unnamed
    const g = out.get(name) ?? { name, items: [], refused: 0, working: 0 };
    g.items.push({ f, i });
    if (f.status === "refused") g.refused++;
    if (f.status === "working") g.working++;
    out.set(name, g);
  });
  return [...out.values()];
}
export const matches = (f: Frame, q: string) => [f.title, f.note, f.call.tool, f.call.code, f.res?.text].some((x) => x?.toLowerCase().includes(q.toLowerCase()));
