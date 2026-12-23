// The X-ray without a mouse: arrow keys move a pointer over it, Enter clicks there.
type P = [number, number];
const DIR: Record<string, P> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

/** next pointer position in a w x h stage; what would go over the edge is how far the image must move instead */
export function move([x, y]: P, key: string, fine: boolean, w: number, h: number): { p: P; pan: P } | null {
  const d = DIR[key], step = fine ? 1 : 10;
  if (!d) return null;
  const to: P = [x + d[0] * step, y + d[1] * step];
  const p: P = [Math.min(w, Math.max(0, to[0])), Math.min(h, Math.max(0, to[1]))];
  return { p, pan: [p[0] - to[0] || 0, p[1] - to[1] || 0] };
}

/** [ ] = less and more contrast, comma and dot = darker and brighter */
export function windowKey({ lower, upper }: { lower: number; upper: number }, key: string) {
  const s = (upper - lower) * 0.05;
  const d = ({ "[": [-s, s], "]": [s, -s], ",": [s, s], ".": [-s, -s] } as Record<string, P>)[key];
  return d ? { lower: lower + d[0], upper: upper + d[1] } : null;
}
