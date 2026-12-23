import type { Doctor, Pt } from "./api";

/** the record with the canal being drawn added to it; one click is not a line yet */
export const closeDraft = (rec: Doctor, draft: Pt[]): Doctor =>
  draft.length < 2 ? rec : { ...rec, traces: [...rec.traces, { points: draft, label: "" }] };

/** saved = JSON of the record the server has */
export const isDirty = (rec: Doctor, draft: Pt[], saved: string) => JSON.stringify(closeDraft(rec, draft)) !== saved;

/** post the record with the open draft in it. The caller keeps `rec` either way, so a failed save loses nothing. */
export async function saveRecord(rec: Doctor, draft: Pt[], post: (rec: Doctor) => Promise<{ message: string }>) {
  const next = closeDraft(rec, draft);
  try { return { rec: next, ok: true, message: (await post(next)).message }; }
  catch (e) { return { rec: next, ok: false, message: (e as Error).message }; }
}

// Unsaved work stays in this browser until it is saved. Storage can be full or blocked: then the app works without it.
type Box = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const key = (id: string) => `endo-unsaved:${id}`;
export function keep(box: Box, id: string, rec: Doctor) {
  try { box.setItem(key(id), JSON.stringify(rec)); } catch { /* the tab still warns before it closes */ }
}
export function forget(box: Box, id: string) {
  try { box.removeItem(key(id)); } catch { /* nothing stored */ }
}
/** unsaved work of this case, null if there is none or the server already has it */
export function recall(box: Box, id: string, server: Doctor): Doctor | null {
  try {
    const text = box.getItem(key(id));
    return text && text !== JSON.stringify(server) ? JSON.parse(text) : null;
  } catch { return null; }
}
