import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

const css = (f) => readFileSync(new URL(`./src/styles/${f}`, import.meta.url), "utf8");
const token = Object.fromEntries([...css("tokens.css").matchAll(/--([\w-]+): (#[0-9a-f]{6});/g)].map((m) => [m[1], m[2]]));
const lum = (hex) => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a, b) => { const [x, y] = [lum(token[a]), lum(token[b])].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

test("text and line colours are readable on every surface", () => {
  for (const surface of ["bg", "surface", "raised"])
    for (const c of ["text", "muted", "accent", "danger", "warn", "ok", "live", "tracer", "agent", "dentist", "refused", "hidden", "maybe"])
      assert.ok(contrast(c, surface) >= 4.5, `${c} on ${surface}: ${contrast(c, surface).toFixed(1)}`);
  assert.ok(contrast("on-accent", "accent") >= 4.5);
  assert.ok(contrast("border-control", "surface") >= 3);
});

test("no text is smaller than 12 px", () => {
  const small = [...css("app.css").matchAll(/font(?:-size)?:[^;}]*?([\d.]+)px/g)].filter((m) => +m[1] < 12).map((m) => m[0]);
  assert.deepEqual(small, []);
});

test("app.css takes its colours from the tokens", () => {
  assert.deepEqual(css("app.css").match(/#[0-9a-f]{3,8}\b/gi) ?? [], []);
});
