// Run with node --experimental-strip-types --test record.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { closeDraft, forget, isDirty, keep, recall, saveRecord } from "./src/record.ts";

const EMPTY = { traces: [], roots: [], annotations: [], pulpal: "", apical: "", notes: "" };
const LINE = [[1, 2], [3, 4]];
const memory = () => { const m = new Map(); return { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v), removeItem: k => m.delete(k) }; };

test("save includes an open draft", async () => {
  let posted;
  const out = await saveRecord(EMPTY, LINE, async rec => { posted = rec; return { message: "ok" }; });
  assert.deepEqual(posted.traces, [{ points: LINE, label: "" }]);
  assert.equal(out.ok, true);
  assert.equal(isDirty(out.rec, [], JSON.stringify(out.rec)), false);
});

test("an open draft is unsaved work, a single click is not", () => {
  const saved = JSON.stringify(EMPTY);
  assert.equal(isDirty(EMPTY, LINE, saved), true);
  assert.equal(isDirty(EMPTY, [[1, 2]], saved), false);
  assert.equal(closeDraft(EMPTY, [[1, 2]]), EMPTY);
});

test("a failed save keeps the drawn line and stays dirty", async () => {
  const out = await saveRecord(EMPTY, LINE, async () => { throw new Error("server down"); });
  assert.equal(out.ok, false);
  assert.match(out.message, /server down/);
  assert.equal(isDirty(out.rec, [], JSON.stringify(EMPTY)), true);
});

test("unsaved work comes back for the same case only", () => {
  const box = memory(), rec = closeDraft(EMPTY, LINE);
  keep(box, "case-a", rec);
  assert.deepEqual(recall(box, "case-a", EMPTY), rec);
  assert.equal(recall(box, "case-b", EMPTY), null);
  assert.equal(recall(box, "case-a", rec), null, "already saved");
  forget(box, "case-a");
  assert.equal(recall(box, "case-a", EMPTY), null);
});

test("blocked or broken browser storage never stops the app", () => {
  const broken = { getItem: () => "{", setItem: () => { throw new Error("full"); }, removeItem: () => { throw new Error("blocked"); } };
  assert.equal(recall(broken, "a", EMPTY), null);
  keep(broken, "a", EMPTY); forget(broken, "a");
});
