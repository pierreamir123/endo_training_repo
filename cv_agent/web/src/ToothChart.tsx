/** FDI tooth picker: two dental arches in perspective. Only premolars and molars 4-7 can be picked (what the tracer supports). */
const KIND = ["central incisor", "lateral incisor", "canine", "first premolar", "second premolar", "first molar", "second molar", "third molar"];
const QUAD = ["", "upper right", "upper left", "lower left", "lower right"];
const SIZE = [[15, 13], [13, 12], [15, 16], [17, 19], [17, 19], [23, 24], [22, 23], [20, 21]]; // along the arch, across it
// drawn as the dentist faces the patient: the patient's right is on the left
const ARCHES = [{ quads: [1, 2], cy: 160, dir: -1 }, { quads: [4, 3], cy: 200, dir: 1 }];
const RX = 118, RY = 128;

const TEETH = ARCHES.flatMap(({ quads, cy, dir }) => {
  const row = [...[8, 7, 6, 5, 4, 3, 2, 1].map((p) => quads[0] * 10 + p), ...[1, 2, 3, 4, 5, 6, 7, 8].map((p) => quads[1] * 10 + p)];
  const widths = row.map((n) => SIZE[(n % 10) - 1][0] + 2), total = widths.reduce((a, b) => a + b);
  let run = 0;
  return row.map((n, i) => {
    const t = Math.PI * (1 - (run + widths[i] / 2) / total); // pi (viewer's left) .. 0 (right), spaced by tooth width
    run += widths[i];
    const x = 180 + RX * Math.cos(t), y = cy + dir * RY * Math.sin(t);
    const rot = (Math.atan2(dir * RY * Math.cos(t), -RX * Math.sin(t)) * 180) / Math.PI;
    return { n, x, y, rot, lx: 180 + (RX + 25) * Math.cos(t), ly: cy + dir * (RY + 24) * Math.sin(t) };
  });
});

const name = (n: number) => `${QUAD[Math.floor(n / 10)]} ${KIND[(n % 10) - 1]}`;

export default function ToothChart({ value, onChange, disabled }: { value: number | null; onChange: (n: number | null) => void; disabled: boolean }) {
  return (
    <div className={`toothchart ${disabled ? "off" : ""}`}>
      <svg viewBox="0 0 360 360" role="group" aria-label="tooth number">
        <defs>
          <radialGradient id="enamel" cx=".35" cy=".3" r=".9">
            <stop offset="0" stopColor="#fffdf6" /><stop offset=".55" stopColor="#e4dccb" /><stop offset="1" stopColor="#a99f8c" />
          </radialGradient>
          <radialGradient id="enamelOn" cx=".35" cy=".3" r=".9">
            <stop offset="0" stopColor="#d8fbff" /><stop offset=".55" stopColor="#3fb6c9" /><stop offset="1" stopColor="#1d6975" />
          </radialGradient>
        </defs>
        {TEETH.map(({ n, x, y, rot, lx, ly }) => {
          const p = n % 10, ok = p >= 4 && p <= 7, on = n === value, [w, h] = SIZE[p - 1], r = p < 3 ? 5 : 7;
          const pick = () => { if (ok && !disabled) onChange(on ? null : n); };
          return (
            <g key={n} className={`t ${ok ? "ok" : "na"} ${on ? "on" : ""}`}
              {...(ok ? { role: "button", tabIndex: disabled ? -1 : 0, "aria-pressed": on, "aria-disabled": disabled, "aria-label": `${n}, ${name(n)}`, onClick: pick,
                onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } } } : { "aria-hidden": true })}>
              <title>{`${n} · ${name(n)}`}</title>
              {/* dark copies stacked downwards give the crown its height */}
              {[6, 4, 2].map((d) => (
                <g key={d} transform={`translate(${x} ${y + (on ? d - 2 : d)}) rotate(${rot})`}><rect x={-w / 2} y={-h / 2} width={w} height={h} rx={r} className="side" /></g>
              ))}
              <g transform={`translate(${x} ${y - (on ? 2 : 0)}) rotate(${rot})`}>
                <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={r} className="top" fill={`url(#${on ? "enamelOn" : "enamel"})`} />
                {p >= 6 && <path d={`M${-w / 4} 0H${w / 4}M0 ${-h / 4}V${h / 4}`} className="groove" />}
                {(p === 4 || p === 5) && <path d={`M${-w / 4} 0H${w / 4}`} className="groove" />}
              </g>
              {ok && <text x={lx} y={ly + 4} textAnchor="middle">{n}</text>}
            </g>
          );
        })}
      </svg>
      <div className="toothname" aria-live="polite">
        {value ? <><b>{value}</b> {name(value)}</> : disabled ? "Select a tooth on the X-ray first" : "Tooth number (optional)"}
      </div>
    </div>
  );
}
