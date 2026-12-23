import test from "node:test";
import assert from "node:assert/strict";
import { move, windowKey } from "./src/keys.ts";

test("arrow keys move the pointer, Shift moves one pixel", () => {
  assert.deepEqual(move([100, 100], "ArrowRight", false, 400, 300), { p: [110, 100], pan: [0, 0] });
  assert.deepEqual(move([100, 100], "ArrowUp", true, 400, 300), { p: [100, 99], pan: [0, 0] });
  assert.equal(move([100, 100], "a", false, 400, 300), null);
});

test("at the edge the image moves instead of the pointer", () => {
  assert.deepEqual(move([396, 100], "ArrowRight", false, 400, 300), { p: [400, 100], pan: [-6, 0] });
  assert.deepEqual(move([50, 0], "ArrowUp", false, 400, 300), { p: [50, 0], pan: [0, 10] });
});

test("contrast keys keep the centre, brightness keys keep the width, the range never closes", () => {
  assert.deepEqual(windowKey({ lower: 0, upper: 200 }, "]"), { lower: 10, upper: 190 });
  assert.deepEqual(windowKey({ lower: 0, upper: 200 }, "."), { lower: -10, upper: 190 });
  assert.equal(windowKey({ lower: 0, upper: 200 }, "x"), null);
  let r = { lower: 0, upper: 200 };
  for (let i = 0; i < 200; i++) r = windowKey(r, "]");
  assert.ok(r.upper > r.lower);
});
