// Run with node --experimental-strip-types --test run.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { agentName, frames } from "./src/frames.ts";
import { IDLE, reduce } from "./src/state/run.ts";

const play = (events, from = { ...IDLE, phase: "running" }) => events.reduce((s, e, i) => reduce(s, e, 1000 + i), from);
const canal = (id, status) => ({ id, root: 1, centreline: [[1, 1], [2, 2]], review: { status, why: "" } });
const edit = (status, more) => ({ type: "edit", tool: "set_trace", canal_id: "C1", status, text: status === "ok" ? "C1 drawn." : "Rejected: too close to the wall", before: null, after: null, kinks: [], tried: [[1, 2], [3, 4]], ...more });

test("a flagged run is not called reviewed", () => {
  const s = play([{ type: "final", script: "", search_log: "", result: { review_status: "flagged", canals: [canal("C1", "reviewed"), canal("C2", "flagged")] } }]);
  assert.equal(s.phase, "done");
  assert.match(s.msg, /C2/);
  assert.doesNotMatch(s.msg, /C1|complete/);
});

test("a refused edit is kept with its reason, its path and its agent", () => {
  const s = play([{ type: "attempt", n: 1, result: { canals: [] } }, edit("rejected", { attempt: 1, agent: "engineer-root-2" }), edit("ok", { attempt: 2 })]);
  assert.deepEqual(s.edits.map((e) => [e.n, e.status, e.attempt]), [[1, "rejected", 0], [2, "ok", 1]]);
  assert.match(s.edits[0].text, /wall/);
  assert.deepEqual(s.edits[0].tried, [[1, 2], [3, 4]]);
  assert.equal(s.edits[0].agent, "engineer-root-2");
});

test("an old run without agent names still replays", () => {
  const s = play([
    { type: "attempt", n: 1, result: { canals: [] } }, { type: "step", kind: "say", title: "", body: "hi", lang: "" },
    { type: "call", id: "a", tool: "set_trace", at_ms: 5 }, edit("ok"), { type: "result", id: "a", status: "ok", text: "ok", edit: null, at_ms: 9 },
    { type: "attempt", n: 2, result: { canals: [] } }, { type: "final", result: null, script: "", search_log: "", at_ms: 20 },
  ]);
  assert.equal(s.phase, "error");
  assert.equal(s.attempts.length, 2);
  assert.equal(s.t1, 20);
  assert.deepEqual(frames(s.evs, false, 10).map((f) => [f.t0, f.t1, f.call.agent]), [[5, 9, undefined]]);
  assert.equal(agentName(undefined), "");
});

test("an event never changes the state it was given", () => {
  const before = structuredClone(IDLE);
  play([{ type: "attempt", n: 1, result: { canals: [] } }, edit("ok"), { type: "todos", todos: [] }], IDLE);
  assert.deepEqual(IDLE, before);
});

test("a stopped mask check does not stay on checking, and an expired question is not asked", () => {
  const s = play([{ type: "outline_question", token: "t", run_id: "r", expires: 10 }, { type: "call", id: "m", tool: "review_outline" }, { type: "error", message: "lost" }]);
  assert.equal(s.question, null);
  assert.equal(s.maskCheck.status, "unresolved");
  assert.equal(s.msg, "lost");
});

test("agent names in the dentist's words", () => {
  assert.equal(agentName("engineer-root-2"), "Engineer, root 2");
  assert.equal(agentName("anatomy-root-1"), "Anatomy doctor, root 1");
  assert.equal(agentName("orchestrator"), "Orchestrator");
  const [f] = frames([{ t: 1, e: { type: "call", id: "a", tool: "task", to: "endodontist-root-1", brief: "Judge C1" } }], true, 10);
  assert.equal(f.title, "Asking Endodontist, root 1: Judge C1");
});
