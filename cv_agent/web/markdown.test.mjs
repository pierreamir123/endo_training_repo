import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import Markdown, { isMarkdown } from "./src/Markdown.ts";

const html = (text) => renderToStaticMarkup(createElement(Markdown, { text }));

test("headings, lists and tables are rendered", () => {
  const out = html("## To check\n\n- C1: **flagged**\n\n| Canal | Length |\n|---|---|\n| C1 | 8.04 mm |");
  assert.match(out, /<h4>To check<\/h4>/);
  assert.match(out, /<li>C1: <strong>flagged<\/strong><\/li>/);
  assert.match(out, /<td>8\.04 mm<\/td>/);
});

test("a model's text cannot load images, run HTML or strike out numbers", () => {
  const out = html("![x](https://example.com/a.png) <script>alert(1)</script> [go](javascript:alert(1)) ~18.6 mm and ~20 mm");
  assert.doesNotMatch(out, /<img|<script|javascript:|<del/);
  assert.match(out, /~18\.6 mm and ~20 mm/);
});

test("the reader's line marker and the skill header are left out", () => {
  const out = html("@@ lines 1-5 of 5 @@\n---\nname: x\n---\n# Notes");
  assert.equal(out.replace(/\n/g, ""), '<div class="md"><h4>Notes</h4></div>');
});

test("only prose answers are Markdown, never code output", () => {
  assert.ok(isMarkdown("task") && isMarkdown("read_file", "/notes/root-1.md"));
  assert.ok(!isMarkdown("execute") && !isMarkdown("read_file", "/case/trace.py"));
});
