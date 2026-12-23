import test from "node:test";
import assert from "node:assert/strict";
import { reconcileAnnotations } from "./src/api.ts";

test("annotation reconciliation preserves custom clinician metadata across geometry events", () => {
  const existing = [{
    version: 1, recordId: "cornerstone:mark-1", annotationUID: "mark-1", type: "ArrowAnnotate", source: "clinician",
    label: "MB orifice", tooth: 36, root: "Mesial", canal: "MB", visible: false, reviewState: "uncertain",
    extension: { keep: true }, metadata: { toolName: "ArrowAnnotate" }, data: { oldGeometry: true },
  }];
  const updated = reconcileAnnotations([{
    annotationUID: "mark-1", metadata: { toolName: "ArrowAnnotate" }, data: { handles: { points: [[1, 2, 0], [3, 4, 0]] } },
  }], existing);

  assert.equal(updated.length, 1);
  assert.deepEqual(updated[0].data, { handles: { points: [[1, 2, 0], [3, 4, 0]] } });
  assert.equal(updated[0].label, "MB orifice");
  assert.equal(updated[0].root, "Mesial");
  assert.equal(updated[0].canal, "MB");
  assert.equal(updated[0].tooth, 36);
  assert.equal(updated[0].visible, false);
  assert.equal(updated[0].reviewState, "uncertain");
  assert.deepEqual(updated[0].extension, { keep: true });
});

test("legacy annotations receive metadata defaults without losing Cornerstone geometry", () => {
  const [item] = reconcileAnnotations([{
    annotationUID: "legacy-1", metadata: { toolName: "Length" }, data: { handles: { points: [[2, 3, 0], [5, 8, 0]] } },
  }]);
  assert.equal(item.version, 1);
  assert.equal(item.recordId, "cornerstone:legacy-1");
  assert.equal(item.type, "Length");
  assert.equal(item.source, "clinician");
  assert.equal(item.reviewState, "unreviewed");
  assert.equal(item.visible, true);
  assert.deepEqual(item.data, { handles: { points: [[2, 3, 0], [5, 8, 0]] } });
});
