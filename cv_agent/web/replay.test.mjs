// Run with node --test replay.test.mjs (Node 24).
import test from "node:test";
import assert from "node:assert/strict";
import { frames } from "./src/frames.ts";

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
