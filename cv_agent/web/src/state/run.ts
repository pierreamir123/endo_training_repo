import { create } from "zustand";
import { flagged, type EditEv, type Event, type Layer, type MapImage, type MaskReview, type OutlineQuestion, type Proposal, type Recorded, type Result, type Stack, type Step, type Todo } from "../api.ts";
import type { Timed } from "../frames.ts";

export type Phase = "empty" | "uploading" | "select" | "ready" | "running" | "done" | "error";
/** one run as the server told it. What the dentist looks at (tab, overlay, camera) is not here. */
export type Run = {
  phase: Phase; msg: string; stopping: boolean;
  t0: number | null; t1: number | null;
  todos: Todo[]; steps: Step[];
  evs: Timed[];                                       // call / result / attempt / mask_review, with arrival times
  attempts: Result[];
  images: Record<number, MapImage[]>;                 // attempt number -> agent image outputs
  layers: Record<number, Layer[]>;                    // attempt number -> overlays in X-ray space
  ghost: Proposal | null;                             // what an agent is about to try
  edits: (EditEv & { n: number; attempt: number })[]; // every try, the refused ones too; attempt = index into `attempts`
  stacks: Stack[];                                    // filter stacks the agents ran
  maskCheck: MaskReview | null;
  question: OutlineQuestion | null;
  final: Extract<Event, { type: "final" }> | null;
};
export const IDLE: Run = {
  phase: "empty", msg: "", stopping: false, t0: null, t1: null, todos: [], steps: [], evs: [], attempts: [], images: {}, layers: {},
  ghost: null, edits: [], stacks: [], maskCheck: null, question: null, final: null,
};

const output = (title: string, body: string, lang = "", agent?: string | null): Step => ({ type: "step", kind: "output", title, body, lang, agent });

function finalText(e: Extract<Event, { type: "final" }>) {
  if (!e.result) return "No trace produced.";
  if (e.stopped) return "Analysis stopped. Showing what the agent had done so far.";
  if (e.result.verification_notes) return "Automatic review finished. Provisional findings are available.";
  if (e.result.review_status === "reviewed") return "Review complete.";
  if (e.result.review_status === "flagged") return `Review finished. Check ${flagged(e.result)}: the agents did not accept them.`;
  return "Trace available without a completed review.";
}

/** the run after one server event. Pure: `now` is the arrival time, used when the event has no recorded one. */
export function reduce(s: Run, e: Recorded, now: number): Run {
  const t = e.at_ms ?? now;
  switch (e.type) {
    case "outline_question":
      return e.expires > now ? { ...s, question: e, msg: "Paused for mask feedback" } : s; // a replay meets old questions
    case "outline_answer":
      return { ...s, question: null, msg: e.choice === "marked" ? "Inspecting the marked areas..." : "Checking root outlines...",
        steps: [...s.steps, output("Canvas feedback", e.choice === "marked" ? e.marks.map((p, i) => `${i + 1}. ${p.kind} at (${p.x}, ${p.y})`).join("\n")
          : { clear: "No problem reported.", skip: "Automatic review selected.", timeout: "Resumed automatically.", stopped: "Stopped." }[e.choice])] };
    case "call":
      return { ...s, evs: [...s.evs, { e, t }],
        ...(e.tool === "review_outline" && { msg: "Checking segmentation at each root tip...", maskCheck: { status: "checking" as const, roots: [] } }) };
    case "result": return { ...s, evs: [...s.evs, { e, t }] };
    case "mask_review":
      return { ...s, evs: [...s.evs, { e, t }], maskCheck: e.review,
        msg: e.review.message ?? { checking: "Verifying mask changes...", corrected: "Updated segmentation and traces.",
          unchanged: "Outline checked. No change proposed.", unresolved: "Automatic review found uncertain margins." }[e.review.status] };
    case "attempt":
      return { ...s, evs: [...s.evs, { e, t }], attempts: [...s.attempts, e.result], ghost: e.result.ai_mask || e.n === 1 ? null : s.ghost };
    case "todos": return { ...s, todos: e.todos };
    case "step": return { ...s, steps: [...s.steps, e] };
    case "proposal": return { ...s, ghost: e };
    case "stack":
      return { ...s, stacks: [...s.stacks, e], steps: [...s.steps, output(
        e.mode === "code" ? "Filters from the agent's own code" : `Filter stack: ${e.names.join(" + ")} (${e.mode})`, e.text, e.sheet ? "stack:" + e.sheet : "", e.agent)] };
    case "edit": {
      const ok = s.edits.filter((x) => x.status === "ok").length + (e.status === "ok" ? 1 : 0); // old runs do not say the attempt
      return { ...s, ghost: null, edits: [...s.edits, { ...e, n: s.edits.length + 1, attempt: e.attempt != null ? e.attempt - 1 : ok }] };
    }
    case "images": return { ...s, images: { ...s.images, [e.attempt]: e.images } };
    case "layers": return { ...s, layers: { ...s.layers, [e.attempt]: e.layers } };
    case "final": return { ...ended(s, t), final: e, phase: e.result ? "done" : "error", msg: finalText(e) };
    case "error": return { ...ended(s, t), phase: "error", msg: e.message };
  }
}
const ended = (s: Run, t1: number): Run => ({ ...s, question: null, ghost: null, stopping: false, t1,
  maskCheck: s.maskCheck?.status === "checking" ? { ...s.maskCheck, status: "unresolved", message: "Segmentation review interrupted." } : s.maskCheck });

export const useRun = create<Run>()(() => IDLE);
export const patchRun = (p: Partial<Run>) => useRun.setState(p);
/** forget the run; the phase and the message belong to whoever clears it */
export const clearRun = () => useRun.setState(({ phase, msg }) => ({ ...IDLE, phase, msg }));
export const receiveRun = (e: Recorded) => useRun.setState((s) => reduce(s, e, Date.now()));
