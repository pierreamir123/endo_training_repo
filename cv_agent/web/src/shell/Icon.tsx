/** one inline icon set, 24 px grid, stroked with the text colour; always next to a label or an aria-label */
const PATHS = {
  select: "M6 3l12 9-5 1 3 6-3 1.5-3-6L6 18z",
  draw: "M8 3c-2 5 3 6 1 10-1.5 3-1 5 1 8M14 20l6-6-2.500-2.500-6 6V20z",
  adjust: "M4 18C8 6 16 18 20 6M4 16a2 2 0 100 4 2 2 0 000-4M20 4a2 2 0 100 4 2 2 0 000-4M12 10a2 2 0 100 4 2 2 0 000-4",
  measure: "M3 15L15 3l6 6L9 21zM7 11l2 2M10 8l3 3M13 5l2 2",
  outline: "M5 5h14v14H5zM3 3h4v4H3zM17 3h4v4h-4zM3 17h4v4H3zM17 17h4v4h-4z",
  mask: "M7 4c3-1 7-1 10 0 3 2 2 7 0 10-1 2-1 6-3 6s-1-5-2-5-1 5-3 5-1-4-2-6C5 11 4 6 7 4z",
  note: "M5 19L17 7M10 6h8v8M4 4h4",
  erase: "M9 20h11M4 14L14 4l6 6-10 10H8z",
  keys: "M3 6h18v12H3zM7 10h.01M11 10h.01M15 10h.01M7 14h10",
  layers: "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5",
  fit: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
  plus: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  prev: "M18 5l-9 7 9 7zM6 5v14",
  next: "M6 5l9 7-9 7zM18 5v14",
  play: "M8 5l11 7-11 7z",
  pause: "M8 5v14M16 5v14",
  open: "M3 7h6l2 2h10v10H3z",
  steps: "M4 6h16M4 12h16M4 18h16",
} as const;
export type IconName = keyof typeof PATHS;

export default function Icon({ name }: { name: IconName }) {
  return <svg className="icon" viewBox="0 0 24 24" aria-hidden="true"><path d={PATHS[name]} /></svg>;
}
