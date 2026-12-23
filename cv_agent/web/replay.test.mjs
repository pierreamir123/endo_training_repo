// Run with node --test replay.test.mjs (Node 24).
import test from "node:test";
import assert from "node:assert/strict";
import { frames, groups, matches } from "./src/frames.ts";

test("replay follows the corrected outline and the exact parallel edits, even out of order", () => {
  const attempt = n => ({ type: "attempt", n, result: { canals: [] } });
  const call = (id, tool) => ({ type: "call", id, tool });
  const result = (id, n) => ({ type: "result", id, status: "ok", text: "ok", edit: { attempt: n } });
  const events = [
    attempt(1), call("mask", "review_outline"),
    { type: "result", id: "mask", status: "ok", text: "Corrected and retraced." }, attempt(2),
    call("a", "set_trace"), call("b", "extend_trace"), attempt(3), attempt(4), result("b", 4), result("a", 3)
  ];
  const replay = frames(events.map((e, t) => ({e, t})), false, 30);
  assert.deepEqual(replay.map(f => f.attempt), [1, 2, 3]);
});

const C = (id, agent, more) => ({ type: "call", id, tool: "look", ...(agent !== undefined && { agent }), ...more });
const R = (id, status = "ok") => ({ type: "result", id, status, text: "x", edit: null });
const built = (events, running = false) => groups(frames(events.map((e, t) => ({ e, t })), running, 30));

test("steps are grouped by agent in the order the agents first appear, and keep their place in the run", () => {
  const g = built([C("a", null), C("b", "engineer-root-1"), R("a"), R("b", "rejected"), C("c", "endodontist-root-1"), C("d", "engineer-root-1")], true);
  assert.deepEqual(g.map((x) => [x.name, x.items.map((s) => s.i), x.refused, x.working]),
    [["Orchestrator", [0], 0, 0], ["Engineer, root 1", [1, 3], 1, 1], ["Endodontist, root 1", [2], 0, 1]]);
});

test("a run recorded before agents were named is one group", () => {
  assert.deepEqual(built([C("a"), R("a"), C("b"), R("b")]).map((x) => [x.name, x.items.length]), [["Agent", 2]]);
});

test("a step is found by its title, code or output", () => {
  const [f] = frames([{ e: C("a", null, { tool: "execute", code: "# Ridge test\nx=1" }), t: 0 }, { e: { ...R("a"), text: "line C2 found" }, t: 1 }], false, 30);
  assert.deepEqual(["ridge", "x=1", "c2 FOUND", "nothing"].map((q) => matches(f, q)), [true, true, true, false]);
});
