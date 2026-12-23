import { create } from "zustand";
import { temporal } from "zundo";
import type { Doctor } from "./api";

export const NO_RECORD: Doctor = { traces: [], roots: [], annotations: [], pulpal: "", apical: "", notes: "" };

/** the dentist's record, with undo/redo of every change (plain data snapshots, last 50) */
export const useRec = create<{ rec: Doctor; setRec: (d: Doctor) => void }>()(
  temporal((set) => ({ rec: NO_RECORD, setRec: (rec) => set({ rec }) }), { limit: 50, partialize: (s) => ({ rec: s.rec }) }),
);
export const history = () => useRec.temporal.getState();

/** `centre` with the stretch around handle i (i-k .. i+k) replaced by `leg` */
export function splice(centre: [number, number][], i: number, k: number, leg: [number, number][]) {
  const a = Math.max(0, i - k), b = Math.min(centre.length - 1, i + k);
  return [...centre.slice(0, a), ...leg, ...centre.slice(b + 1)];
}
