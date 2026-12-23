// Types mirror cv_agent/server.py and the canal-trace result schema (skills/canal-trace/SKILL.md).
export type Tooth = { id: number; outline: [number, number][]; area_px: number; centroid: [number, number] };
export type Meta = {
  id: string; width: number; height: number; mm_per_px: number | null;
  classes: string[]; legend: Record<string, string>; teeth: Tooth[]; public?: boolean;
};
export type MapImage = { name: string; url: string; caption: string };
/** RGBA overlay in X-ray image space; bbox = [x0, y0, x1, y1] image px (x1/y1 exclusive) */
export type Layer = MapImage & { bbox: [number, number, number, number] };
/** [x, y, p] points along a trace, p = canal probability 0..1 */
export type ProbTrace = [number, number, number][];
export type Todo = { content: string; status: "pending" | "in_progress" | "completed" };
export type Canal = {
  id: string; root: number; kind: "visible" | "hidden"; confidence: number; methods: string[];
  confidence_pct: number; confidence_basis: string;
  length_ratio: number | null; width_ratio: number | null; width_ratio_apical: number | null; narrow: boolean | null;
  length_px: number; length_mm: number | null; working_length_est_mm: number | null;
  schneider_deg: number; centreline: [number, number][];
  prob_trace?: ProbTrace; probability?: number;
  review?: { status: "reviewed" | "flagged" | "unreviewed"; why: string };
  paired?: {
    edges: [number, number][][]; width_px: number; share: number;
    verdict?: "two" | "one" | "unsure"; reason?: string; proposed?: [number, number][][];  // set by the agent
  } | null;
};
export type MaskReview = {
  draft_url?: string;
  partial?: boolean;
  source?: "markup";
  status: "checking" | "corrected" | "unchanged" | "unresolved";
  message?: string;
  roots: { root: number; box: number[]; action: string; reason: string; gap?: number; map_url?: string; outline_url?: string; automatic_url?: string; refined_url?: string; refined_pixels?: number; flood_url?: string; flood?: string; evidence?: string; change?: string }[];
};
export type Result = {
  mask_review?: MaskReview;
  verification_notes?: string;
  before_mask?: { url: string; outlines: Pt[][]; pulp: Pt[][] };
  mask_view?: { url: string; diff: string; added: number; removed: number; outlines: Pt[][]; pulp: Pt[][] };
  fdi: number | null; tooth: string | null; prior_multi_canal: number | null; prior_min_canals: number | null;
  root_count: number; canal_count: number; configuration: string; vertucci_type: string | null;
  roots: {
    root: number; name: string; configuration: string; vertucci_type: string | null; canals: string[];
    form: string; curvature: string; max_schneider_deg: number; shape: string; taper_ratio: number | null;
    dilaceration: { deg: number; at_mm: number | null } | null;
  }[];
  review_status?: "reviewed" | "flagged" | "unreviewed" | "pending_retrace";
  ai_mask?: boolean;
  projection: string; mm_per_px: number | null; tooth_length_mm: number | null; tooth_length_px: number;
  axis: { crown_xy: [number, number]; apex_xy: [number, number] };
  canals: Canal[];
  fast_breaks: { kind: string; xy: [number, number]; from_orifice_mm: number | null }[];
  hidden_search: {
    methods_run: string[]; families_run?: string[]; min_agree: number; enhance: string; candidates: number; accepted: number;
    rejected: { methods: string[]; length_mm: number | null; from_orifice_mm: number | null; centreline: [number, number][];
      prob_trace?: ProbTrace; probability?: number }[];
  };
  findings: Record<string, boolean | number>;
  notes: string[];
  canal_count_probability: { distribution: Record<string, number>; most_likely: number; prior: Record<string, number>; basis: string } | null;
  method?: string[];
};
export type Step = { type: "step"; kind: "say" | "write" | "edit" | "run" | "output" | "read" | "tool"; title: string; body: string; lang: string; agent?: string | null };  // agent: missing in runs recorded before it was added
/** what the model is about to try (before the tool answers) */
export type Proposal = { type: "proposal"; agent?: string | null; tool: string; canal_id: string | null; points: [number, number][] | null; at: [number, number] | null };
/** what an edit call did: ok = the trace changed (before -> after), rejected = it was refused and why (tried path, sharp turns) */
export type EditEv = {
  type: "edit"; agent?: string | null; attempt?: number; tool: string; canal_id: string | null; status: "ok" | "rejected"; text: string;
  before: [number, number][] | null; after: [number, number][] | null; kinks: [number, number][]; tried: [number, number][] | null;
};
/** a filter stack the agent ran: its overlay on the X-ray, the 3-panel sheet, and the candidate lines S1, S2 ... it found */
export type Stack = {
  type: "stack"; agent?: string | null; names: string[]; mode: string; top_pct: number; text: string; sheet: string;
  layer: Layer | null; cands: Record<string, { centreline: [number, number][]; stack: number }>;
};
/** UI-only: a tool call the model made, and its answer (paired by id) */
export type CallEv = {
  type: "call"; id: string; tool: string; box: number[] | null; canal_id: string | null;
  points: [number, number][] | null; at: [number, number] | null; reason: string | null;
  agent?: string; to?: string | null; brief?: string | null; code?: string | null; path?: string | null;  // agent: set when a subagent made the call
};
export type ResultEv = { type: "result"; id: string; status: "ok" | "rejected"; text: string; edit: Omit<EditEv, "type"> | null; calls: number; budget: number };
export type OutlineMark = { x: number; y: number; kind: "missing" | "excess" };
export type OutlineQuestion = { type: "outline_question"; token: string; run_id: string; expires: number };
export const answerOutline = (q: OutlineQuestion, choice: "marked" | "clear" | "skip", marks: OutlineMark[]) =>
  fetch(`/api/replay/${q.run_id}/outline`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: q.token, choice, marks }) }).then(json<{ accepted: boolean }>);

export type Event =
  | OutlineQuestion
  | { type: "outline_answer"; run_id: string; choice: "marked" | "clear" | "skip" | "timeout" | "stopped"; marks: OutlineMark[] }
  | CallEv
  | { type: "mask_review"; review: MaskReview }
  | ResultEv
  | { type: "todos"; todos: Todo[] }
  | Stack
  | Proposal
  | EditEv
  | Step
  | { type: "attempt"; n: number; result: Result }
  | { type: "images"; attempt: number; images: MapImage[] }
  | { type: "layers"; attempt: number; layers: Layer[] }
  | { type: "final"; run_id?: string; result: Result | null; script: string; search_log: string; plan?: string; stopped?: boolean }
  | { type: "error"; message: string };

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? r.statusText);
  return r.json();
}

export const upload = (f: File) => {
  const fd = new FormData();
  fd.append("file", f);
  return fetch("/api/cases", { method: "POST", body: fd }).then(json<Meta>);
};

export const select = (id: string, teeth: number[]) =>
  fetch(`/api/cases/${id}/select`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ teeth }) })
    .then(json<{ teeth: number[]; outlines: [number, number][][]; pulp_outlines: [number, number][][]; area_px: number; pulp_px: number }>);

export type Painted = { edits: number; teeth: Tooth[] };
const post = (url: string, body?: object) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: body && JSON.stringify(body) }).then(json<Painted>);
/** the dentist paints class `label` (0 = background ... 9) over a polygon; the server returns the re-split teeth */
export const paintMask = (id: string, label: number, polygon: [number, number][]) => post(`/api/cases/${id}/mask`, { label, polygon });
/** SAM 2.1 proposes region outlines from include/exclude clicks (preview only) */
export const samMask = (id: string, points: Pt[], labels: number[]) =>
  fetch(`/api/cases/${id}/mask/sam`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ points, labels }) })
    .then(json<{ polygons: Pt[][] }>).then((r) => r.polygons);
export const undoMask = (id: string, action: "undo" | "reset") => post(`/api/cases/${id}/mask/${action}`);

export const sendFeedback = (id: string, verdict: "approve" | "correct", corrections: object, comment: string, run_id?: string) =>
  fetch(`/api/cases/${id}/feedback`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ verdict, corrections, comment, run_id }) })
    .then(json<{ message: string }>);

export type Pt = [number, number];
export type AnnotationReviewState = "unreviewed" | "reviewed" | "uncertain";
export type ImageAnnotation = Record<string, unknown> & {
  version?: 1; recordId?: string; annotationUID?: string; type?: string; source?: "clinician" | "agent";
  label?: string; tooth?: number | string | null; root?: string | null; canal?: string | null; visible?: boolean; reviewState?: AnnotationReviewState;
};
export function reconcileAnnotations(items: Record<string, unknown>[], existing: ImageAnnotation[] = []): ImageAnnotation[] {
  const byUID = new Map(existing.filter(a => a.annotationUID).map(a => [String(a.annotationUID), a]));
  return items.map((item, index) => {
    const uid = item.annotationUID ? String(item.annotationUID) : undefined;
    const prior = uid ? byUID.get(uid) : undefined;
    const merged = { ...prior, ...item } as ImageAnnotation;
    const name = String((merged.metadata as Record<string, unknown> | undefined)?.toolName ?? "Image mark");
    const reviewState: AnnotationReviewState = prior?.reviewState ?? (merged.reviewState as AnnotationReviewState | undefined) ?? "unreviewed";
    return {
      ...merged,
      version: 1,
      recordId: prior?.recordId ?? (uid ? `cornerstone:${uid}` : `legacy:${index}`),
      annotationUID: uid ?? merged.annotationUID,
      type: prior?.type ?? merged.type ?? name,
      source: prior?.source ?? merged.source ?? "clinician",
      label: prior?.label ?? merged.label ?? "",
      root: prior?.root ?? merged.root ?? null,
      canal: prior?.canal ?? merged.canal ?? null,
      visible: prior?.visible ?? merged.visible ?? true,
      reviewState,
    };
  });
}
export type Doctor = { traces: { points: Pt[]; label: string; root?: string; canal_type?: string }[]; roots?: { name: string; root_type: string; canal_type: string; notes: string }[]; annotations?: ImageAnnotation[]; pulpal: string; apical: string; notes: string };
export type Status = { docker: boolean; llm: string; gemini: boolean };

export const stopRun = (id: string) => fetch(`/api/cases/${id}/stop`, { method: "POST" }).then(json<{ stopping: boolean }>);
export const getStatus = () => fetch("/api/status").then(json<Status>);
export const getDoctor = (id: string) => fetch(`/api/doctor/${id}`).then(json<Doctor>);
export const saveDoctor = (id: string, d: Doctor) =>
  fetch(`/api/cases/${id}/doctor`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(d) })
    .then(json<{ message: string }>);

/** POST + server-sent events: calls onEvent for every agent action as it happens. */
export async function run(id: string, body: { mode: "agent" | "quick"; fdi: number | null; projection: string; gemini_consent: boolean; ask_outline: boolean }, onEvent: (e: Event) => void) {
  const r = await fetch(`/api/cases/${id}/run`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return consume(r, onEvent);
}

export type Entry = { id: string; mode: string; started: number };
export const listCases = () => fetch("/api/history").then(json<Entry[]>);
export const reopen = (id: string) => fetch(`/api/history/${encodeURIComponent(id)}`).then(json<{
  meta: Meta; selection: Awaited<ReturnType<typeof select>> | null; edits: number; doctor: Doctor;
  fdi: number | null; projection: string; run: string | null; started: number | null; legacy: Event | null;
}>);
export type Recorded = Event & { at_ms?: number };
export async function replay(id: string, onEvent: (event: Recorded) => void) {
  return consume(await fetch(`/api/replay/${id}`), onEvent);
}

async function consume(r: Response, onEvent: (event: Recorded) => void) {
  let terminal = false;
  if (!r.ok || !r.body) throw new Error((await r.json().catch(() => null))?.detail ?? r.statusText);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const line = buf.slice(0, i);
      buf = buf.slice(i + 2);
      if (line.startsWith("data: ")) {
        const e: Recorded = JSON.parse(line.slice(6));
        terminal = e.type === "final" || e.type === "error";
        onEvent(e);
      }
    }
  }
  if (!terminal) throw new Error("Connection lost. Reload to reconnect to this analysis.");
}

/** live-wire: the path through these waypoints along the darkest line (same snap the AI uses) */
export const snapTrace = (id: string, points: Pt[]) =>
  fetch(`/api/cases/${id}/trace/snap`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ points }) })
    .then(json<{ path: Pt[] }>).then((r) => r.path);

/** canals the agents did not accept, "C1, C2" */
export const flagged = (r: Result) => r.canals.filter((c) => c.review?.status !== "reviewed").map((c) => c.id).join(", ");
