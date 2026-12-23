// Run with node --experimental-strip-types --test lines.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { distance, distanceText, lengthText, lines, matched, nearest, rows } from "./src/lines.ts";

const L = (x) => [[x, 0], [x, 50], [x, 100]];
const tracer = (id, x, more) => ({ id, root: 1, kind: "visible", methods: ["profile", "frangi"], centreline: L(x), ...more });
const agent = (id, x, more) => ({ ...tracer(id, x, more), methods: ["ai-edit"] });
const res = (...canals) => ({ canals });
const NONE = { traces: [] };
const show = (ls) => ls.map((l) => [l.label, l.source, l.points[0][0], l.note]);

test("an agent redraw keeps the tracer's old line", () => {
  assert.deepEqual(show(lines([res(tracer("C1", 10)), res(agent("C1", 20))], null, NONE, [])),
    [["T C1", "tracer", 10, "replaced by the agent"], ["A C1", "agent", 20, ""]]);
});

test("the tracer's line survives several redraws, and a removed canal stays visible as removed", () => {
  const ls = lines([res(tracer("C1", 10), tracer("C2", 40)), res(agent("C1", 20), tracer("C2", 40)), res(agent("C1", 25))], null, NONE, []);
  assert.deepEqual(show(ls), [["T C1", "tracer", 10, "replaced by the agent"], ["T C2", "tracer", 40, "removed by the agent"], ["A C1", "agent", 25, ""]]);
});

test("a second tracer run replaces the first one", () => {
  const ls = lines([res(tracer("C1", 10), tracer("C2", 40)), res(tracer("C1", 12)), res(agent("C1", 20))], null, NONE, []);
  assert.deepEqual(show(ls), [["T C1", "tracer", 12, "replaced by the agent"], ["A C1", "agent", 20, ""]]);
});

test("a canal the agent added is the agent's, and a flag is kept", () => {
  const ls = lines([res(tracer("C1", 10)), res(tracer("C1", 10), agent("C2", 30, { review: { status: "flagged", why: "" } }))], null, NONE, []);
  assert.deepEqual(ls.map((l) => [l.label, l.flagged]), [["T C1", false], ["A C2", true]]);
});

test("a refused try has a line and a reason; one without a path has no line", () => {
  const e = { tool: "set_trace", canal_id: "C1", status: "rejected", attempt: 0, n: 1, text: "Rejected: 40% of it runs along the root wall", tried: L(5) };
  const ls = lines([res(tracer("C1", 10))], null, NONE, [e, { ...e, n: 2, tried: null }, { ...e, n: 3, status: "ok" }, { ...e, n: 4, attempt: 1 }]);
  assert.deepEqual(show(ls).filter((l) => l[1] === "refused"), [["R1", "refused", 5, "C1: too close to the outer edge of the root"]]);
});

test("the dentist's lines are drawn without any run", () => {
  assert.deepEqual(show(lines([], null, { traces: [{ points: L(7), label: "MB" }] }, [])), [["D1 MB", "dentist", 7, ""]]);
});

test("distance: the same line is zero, also with other points on it", () => {
  assert.deepEqual(distance(L(10), L(10)), { median: 0, max: 0 });
  assert.ok(distance(L(10), [[10, 0], [10, 33], [10, 100]]).max < 1e-9);
});

test("distance: a shifted line is the shift, a short line shows the missing end", () => {
  assert.deepEqual(distance(L(10), L(14)), { median: 4, max: 4 });
  assert.equal(distance(L(10), [[10, 0], [10, 60]]).max, 40);
});

test("the nearest dentist trace is used, in mm only when the pixel size is known", () => {
  const n = nearest(L(10), [{ points: L(90), label: "" }, { points: L(14), label: "MB" }]);
  assert.equal(n.label, "D2 MB");
  assert.equal(distanceText(n, null), "Distance to your trace D2 MB: median 4 px, largest 4 px");
  assert.equal(distanceText(n, 0.05), "Distance to your trace D2 MB: median 0.20 mm, largest 0.20 mm");
  assert.equal(nearest(L(10), []), null);
});

test("a dentist trace counts only for the canal closest to it", () => {
  const ls = lines([res(tracer("C1", 10), tracer("C2", 90))], null, { traces: [{ points: L(14), label: "" }] }, []);
  const [c1, c2] = ls;
  assert.equal(matched(c1, ls, [{ points: L(14), label: "" }]).median, 4);
  assert.equal(matched(c2, ls, [{ points: L(14), label: "" }]), null);
});

test("rows: each canal, then the dentist trace of that canal, then what is not in the result", () => {
  const traces = [{ points: L(44), label: "ML" }, { points: L(300), label: "" }];
  const e = { tool: "set_trace", canal_id: "C1", status: "rejected", attempt: 0, n: 1, text: "Rejected: x", tried: L(5) };
  const ls = lines([res(tracer("C1", 10), tracer("C2", 40, { root: 2 })), res(agent("C1", 12), tracer("C2", 40, { root: 2 }))], null, { traces }, [e]);
  const { used, unused } = rows(ls, traces);
  assert.deepEqual(used.map((r) => [r.id, r.line.label, r.root, r.near?.median ?? null]),
    [["c:C1", "A C1", 1, null], ["c:C2", "T C2", 2, 4], [ls.find((l) => l.label === "D1 ML").key, "D1 ML", 2, null], [ls.find((l) => l.label === "D2").key, "D2", null, null]]);
  assert.deepEqual(unused.map((r) => [r.line.label, r.line.note !== ""]), [["R1", true], ["T C1", true]]);
});

test("a length is the measured one for a canal, and follows the line for a trace", () => {
  const ls = lines([res(tracer("C1", 10, { length_mm: 13.4, length_px: 670 }))], null, { traces: [{ points: L(7), label: "" }] }, []);
  assert.equal(lengthText(ls[0], 0.02), "13.4 mm");
  assert.equal(lengthText(ls[1], 0.02), "2.0 mm");
  assert.equal(lengthText(ls[1], null), "100 px");
});
