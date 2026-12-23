import { useEffect, useRef, useState } from "react";
import { init as csInit, RenderingEngine, Enums, utilities, eventTarget, type Types } from "@cornerstonejs/core";
import { init as dicomLoaderInit } from "@cornerstonejs/dicom-image-loader";
import { init as toolsInit, addTool, ToolGroupManager, PanTool, ZoomTool, WindowLevelTool, annotation, Enums as ToolEnums } from "@cornerstonejs/tools";
import { ANNOTATION_TOOLS } from "./annotationTools";
import { useDrag } from "@use-gesture/react";
import { snapTrace, type Canal, type Stack, type EditEv, type Layer, type Meta, type ProbTrace, type Proposal, type Result } from "./api";
import { splice } from "./store";
import { move, windowKey } from "./keys";
import { PAIRED, type Mark } from "./frames";
import type { Plot } from "./plot";
import type { Line } from "./lines";

/** plasma colour ramp (perceptual, colour-blind safe, distinct from the green visible canals): p 0..1 -> css */
const PLASMA = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];
export function pColor(p: number) {
  const x = Math.min(1, Math.max(0, p)) * (PLASMA.length - 1), i = Math.min(PLASMA.length - 2, Math.floor(x)), t = x - i;
  const c = PLASMA[i].map((v, k) => Math.round(v + (PLASMA[i + 1][k] - v) * t));
  return `rgb(${c.join(",")})`;
}
export const PLASMA_CSS = `linear-gradient(90deg, ${PLASMA.map((c) => `rgb(${c.join(",")})`).join(", ")})`;

/** a trace drawn as short segments, each coloured by its canal probability */
function ProbLine({ t, cls }: { t: ProbTrace; cls: string }) {
  return <>{t.slice(1).map((q, i) => (
    <line key={i} x1={t[i][0]} y1={t[i][1]} x2={q[0]} y2={q[1]} stroke={pColor((t[i][2] + q[2]) / 2)} className={cls} />
  ))}</>;
}

// Mouse: click a tooth = select it (shift+click adds/removes a piece), left-drag = pan, right-drag / wheel = zoom,
// shift+left-drag = window/level. Keyboard: see onKey.
const RE = "endo-re", VP = "endo-vp", TG = "endo-tg";
let ready: Promise<void> | null = null;
function setup() {
  ready ??= (async () => {
    csInit();
    dicomLoaderInit({ maxWebWorkers: 1 });
    toolsInit();
    [PanTool, ZoomTool, WindowLevelTool, ...ANNOTATION_TOOLS.map(x => x.tool)].forEach((t) => addTool(t));
  })();
  return ready;
}

/** ray casting: is image point p inside polygon poly? */
function inside(p: number[], poly: [number, number][]) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > p[1] !== yj > p[1] && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

type Props = {
  meta: Meta | null;
  selected: number[];
  outlines: [number, number][][];
  pulp: [number, number][][];
  result: Result | null;
  showSeg: boolean;
  maskOpacity?: number;
  segFile: string;
  showCanals: boolean;             // candidates and fast breaks, the tracer's hints
  lines: Line[];                   // the canals to draw, each with who drew it
  layer: Layer | null;   // method / probability overlay drawn over the X-ray
  opacity: number;
  onPick: (toothId: number, shift: boolean) => void;
  pins?: import("./api").OutlineMark[];
  draft: [number, number][];      // the one being drawn
  drawing: boolean;               // true: a click adds a point instead of selecting a tooth
  onPoint: (p: [number, number]) => void;
  closed?: boolean;               // the draft is a region (closed polygon), not a canal
  live?: { ghost: Proposal | null; flash: (EditEv & { n: number }) | null };  // the AI's edit in progress / just done
  handles?: { id: string; points: [number, number][] }[];  // traces whose vertices the dentist may drag (live-wire snapped)
  onTraceEdit?: (canalId: string, path: [number, number][]) => void;
  stack?: Stack | null;           // the agent's filter stack: heat overlay + its candidate lines
  focus?: { box: number[]; label: string } | null;  // where the agent is looking: outlined, the rest dimmed
  plotHl?: number | null;         // which item of `plot` is lit (lines first, then points); null = all
  plot?: Plot | null;             // coordinates found in the output of the step on screen, drawn on the image
  marks?: Mark[];                // one marker per agent step that has a place on the image
  hot?: string | null;            // the step whose box is lit (hovered card, or the step on screen)
  onMark?: (id: string) => void;
  hotLine?: string | null;        // key of the line under the pointer or selected in the list: drawn thicker
  onLine?: (l: Line) => void;     // its label was clicked
  cam?: { box: number[] | null; key: number; zoom?: number } | null;  // a new key = move the camera to box (null = whole image), or only zoom by a factor
  onZoom?: (percent: number) => void; // 100 = the whole image fits
  onUserCamera?: () => void;      // the dentist panned or zoomed
  annotationTool?: string;
  focusAnnotationUID?: string | null;
  savedAnnotations?: Record<string, unknown>[];
  onAnnotations?: (annotations: Record<string, unknown>[]) => void;
};
const K = 3; // a dragged handle re-snaps the stretch from K points before it to K points after it

/** the double-width stretch of a canal that may be two canals: pulsing band, a label beside the root, the agent's two lines */
function Paired({ id, p, fb }: { id: string; p: NonNullable<Canal["paired"]>; fb: number }) {
  const [a, b] = p.edges, poly = (q: number[][]) => q.map((x) => x.join(",")).join(" ");
  const k = Math.floor(b.length / 3), from = b[k], out = from[0] - a[k][0] < 0 ? -1 : 1;
  const text = PAIRED[p.verdict ?? "none"], fs = fb * 0.95, w = text.length * fs * 0.6 + fs;
  const x = from[0] + out * fb * 4 - (out < 0 ? w : 0), y = from[1] - fb * 2.5;
  return (
    <g className="paired">
      <polygon points={poly([...a, ...b.slice().reverse()])} className="band" />
      {p.proposed?.map((l, i) => (
        <g key={i}>
          <polyline points={poly(l)} className={`twin ${"ab"[i]}`} />
          <text x={l.at(-1)![0] + (i ? -fb * 2.4 : fb * 0.5)} y={l.at(-1)![1] + fb} fontSize={fb * 0.95} className={`twinlbl ${"ab"[i]}`}>{id}{"ab"[i]}</text>
        </g>
      ))}
      <line x1={from[0]} y1={from[1]} x2={out < 0 ? x + w : x} y2={y + fs * 0.75} className="lead" />
      <rect x={x} y={y} width={w} height={fs * 1.5} rx={fs * 0.4} className="pill" />
      <text x={x + w / 2} y={y + fs * 1.08} fontSize={fs} textAnchor="middle" className="pilltext">{text}</text>
    </g>
  );
}

export default function Viewer({ meta, selected, outlines, pulp, result, showSeg, maskOpacity = 0.65, segFile, showCanals, layer, opacity, onPick, lines, pins, draft, drawing, onPoint, closed, live, handles, onTraceEdit, stack, focus, plot, plotHl, marks, hot, onMark, hotLine, onLine, cam, onZoom, onUserCamera, annotationTool, focusAnnotationUID, savedAnnotations, onAnnotations }: Props) {
  const el = useRef<HTMLDivElement>(null);
  const vpRef = useRef<Types.IStackViewport | null>(null);
  const imageId = useRef("");
  const [m, setM] = useState<string>("matrix(1 0 0 1 0 0)");
  const [hover, setHover] = useState<number | null>(null);
  const [why, setWhy] = useState<string | null>(null); // refused line whose reason is open
  const down = useRef<[number, number] | null>(null);
  const toolRef = useRef(annotationTool);
  const savedRef = useRef(savedAnnotations);
  const onAnnotationsRef = useRef(onAnnotations);
  const restoring = useRef(false);
  toolRef.current = annotationTool;
  savedRef.current = savedAnnotations;
  onAnnotationsRef.current = onAnnotations;

  const selectAnnotationTool = (name?: string) => {
    const tg = ToolGroupManager.getToolGroup(TG);
    if (!tg) return;
    for (const item of ANNOTATION_TOOLS) tg.setToolPassive(item.tool.toolName);
    if (name) {
      tg.setToolPassive(PanTool.toolName);
      tg.setToolActive(name, { bindings: [{ mouseButton: ToolEnums.MouseBindings.Primary }] });
      tg.setToolActive(PanTool.toolName, { bindings: [{ mouseButton: ToolEnums.MouseBindings.Auxiliary }] });
    } else {
      tg.setToolActive(PanTool.toolName, { bindings: [{ mouseButton: ToolEnums.MouseBindings.Primary }, { mouseButton: ToolEnums.MouseBindings.Auxiliary }] });
    }
  };
  useEffect(() => { selectAnnotationTool(annotationTool); }, [annotationTool]);

  // image -> canvas transform for the SVG layer, recomputed whenever the camera moves
  const sync = () => {
    const vp = vpRef.current;
    if (!vp || !imageId.current) return;
    const c = (x: number, y: number) => vp.worldToCanvas(utilities.imageToWorldCoords(imageId.current, [x, y])!);
    const [o, ax, ay] = [c(0, 0), c(1, 0), c(0, 1)];
    onZoom?.(Math.round(vp.getZoom() * 100));
    setM(`matrix(${ax[0] - o[0]} ${ax[1] - o[1]} ${ay[0] - o[0]} ${ay[1] - o[1]} ${o[0]} ${o[1]})`);
  };

  /** image pixel under a mouse event, via canvas -> world */
  const pixelAtXY = (cx: number, cy: number) => {
    const vp = vpRef.current;
    if (!vp || !meta || !imageId.current) return null;
    const r = el.current!.getBoundingClientRect();
    const p = utilities.worldToImageCoords(imageId.current, vp.canvasToWorld([cx - r.left, cy - r.top]));
    return p ? ([Math.round(p[0]), Math.round(p[1])] as [number, number]) : null;
  };
  const pixelAt = (e: React.MouseEvent) => pixelAtXY(e.clientX, e.clientY);

  // dragging a vertex: the stretch around it follows the darkest line to the cursor (debounced server call), released = committed
  const [prev, setPrev] = useState<{ id: string; path: [number, number][] } | null>(null);
  const timer = useRef(0);
  const landed = useRef<{ id: string; p: [number, number] } | null>(null); // where the arrow keys dropped a vertex
  const bind = useDrag(({ args: [cid, i], xy: [cx, cy], movement, last, event }) => {
    event.stopPropagation();
    const byKey = event.type.startsWith("key");
    if (byKey) { // the handle stays put until the drop, so its own place plus the movement is the target
      const r = (event.target as Element).getBoundingClientRect();
      [cx, cy] = [r.left + r.width / 2 + movement[0], r.top + r.height / 2 + movement[1]];
    }
    const c = handles?.find((h) => h.id === cid), p = pixelAtXY(cx, cy);
    if (!c || !p || !meta) return;
    const a = Math.max(0, i - K), b = Math.min(c.points.length - 1, i + K);
    const wp = i === a ? [p, c.points[b]] : i === b ? [c.points[a], p] : [c.points[a], p, c.points[b]];
    const go = () => snapTrace(meta.id, wp).then((leg) => {
      const path = splice(c.points, i, K, leg);
      if (last) { if (byKey) landed.current = { id: cid, p }; onTraceEdit?.(cid, path); setPrev(null); } else setPrev({ id: cid, path });
    }).catch(() => setPrev(null));
    clearTimeout(timer.current);
    if (last) go(); else timer.current = window.setTimeout(go, 80);
  }, { pointer: { capture: true }, keyboardDisplacement: 4 });
  useEffect(() => { // the edited trace has new vertices: keep the focus on the one that was moved
    const at = landed.current;
    if (!at) return;
    landed.current = null;
    const far = (c: Element) => Math.hypot(+c.getAttribute("cx")! - at.p[0], +c.getAttribute("cy")! - at.p[1]);
    [...document.querySelectorAll<SVGElement>(`.handle[data-canal="${at.id}"]`)].sort((a, b) => far(a) - far(b))[0]?.focus();
  }, [handles]);

  // Without a mouse: the arrows move a pointer over the image and Enter clicks there. The keys send real mouse events, so
  // tooth selection, drawing, pins and the Cornerstone tools need no second code path. With a tool, Enter presses, then releases.
  const [ptr, setPtr] = useState<[number, number] | null>(null); // px inside the stage; null = not in use
  const [pressed, setPressed] = useState(false);
  const mouse = (type: string, [x, y]: [number, number], buttons: number, shiftKey = false) => {
    const r = el.current!.getBoundingClientRect();
    el.current!.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, view: window, button: 0, buttons, shiftKey, clientX: r.left + x, clientY: r.top + y }));
  };
  const release = () => { if (pressed && ptr) mouse("mouseup", ptr, 0); setPressed(false); };
  useEffect(() => { if (!annotationTool) release(); }, [annotationTool]); // eslint-disable-line
  function onKey(e: React.KeyboardEvent) {
    const vp = vpRef.current, box = el.current;
    if (!vp || !box || !imageId.current || e.ctrlKey || e.metaKey || e.altKey) return;
    const at = ptr ?? [box.clientWidth / 2, box.clientHeight / 2] as [number, number];
    const next = move(at, e.key, e.shiftKey, box.clientWidth, box.clientHeight);
    const range = vp.getProperties().voiRange, voi = range && windowKey(range, e.key);
    if (next) {
      if (next.pan[0] || next.pan[1]) {
        const [x, y] = vp.getPan();
        vp.setPan([x + next.pan[0], y + next.pan[1]]); vp.render(); onUserCamera?.();
      }
      setPtr(next.p); mouse("mousemove", next.p, pressed ? 1 : 0);
    } else if (e.key === "Enter" || e.key === " ") {
      setPtr(at);
      if (e.repeat) { /* one press, one click */ }
      else if (pressed) release();
      else { mouse("mousedown", at, 1, e.shiftKey); if (annotationTool) setPressed(true); else mouse("mouseup", at, 0, e.shiftKey); }
    } else if (voi) { vp.setProperties({ voiRange: voi }); vp.render(); } else return;
    e.preventDefault();
  }
  const toothAt = (e: React.MouseEvent): number | null => {
    const p = pixelAt(e);
    if (!meta || !p) return null;
    return meta.teeth.find((t) => inside(p, t.outline))?.id ?? null;
  };

  useEffect(() => {
    if (!meta || !el.current) return;
    let alive = true;
    const element = el.current;
    (async () => {
      await setup();
      if (!alive) return;
      const re = new RenderingEngine(RE);
      re.enableElement({ viewportId: VP, type: Enums.ViewportType.STACK, element, defaultOptions: { background: [0.02, 0.03, 0.05] } });
      element.removeAttribute("tabindex"); // set by Cornerstone; without it a click focuses the parent
      const vp = re.getViewport(VP) as Types.IStackViewport;
      vpRef.current = vp;
      const nextImageId = `wadouri:${location.origin}/api/cases/${meta.id}/image.dcm`;
      imageId.current = "";
      await vp.setStack([nextImageId]);
      if (!alive) return;
      imageId.current = nextImageId;
      vp.render();
      const tg = ToolGroupManager.createToolGroup(TG)!;
      [PanTool, ZoomTool, WindowLevelTool, ...ANNOTATION_TOOLS.map(x => x.tool)].forEach((t) => tg.addTool(t.toolName));
      tg.addViewport(VP, RE);
      const B = ToolEnums.MouseBindings;
      tg.setToolActive(PanTool.toolName, { bindings: [{ mouseButton: B.Primary }, { mouseButton: B.Auxiliary }] });
      tg.setToolActive(WindowLevelTool.toolName, { bindings: [{ mouseButton: B.Primary, modifierKey: ToolEnums.KeyboardBindings.Shift }] });
      tg.setToolActive(ZoomTool.toolName, { bindings: [{ mouseButton: B.Secondary }, { mouseButton: B.Wheel }] });
      restoring.current = true;
      annotation.state.removeAllAnnotations();
      for (const item of savedRef.current ?? []) {
        try {
          const restored = structuredClone(item) as unknown as Parameters<typeof annotation.state.addAnnotation>[0];
          if (restored.metadata) restored.metadata.referencedImageId = imageId.current;
          annotation.state.addAnnotation(restored, element);
          if (restored.annotationUID && (item as Record<string, unknown>).visible === false) annotation.visibility.setAnnotationVisibility(restored.annotationUID, false);
        }
        catch (error) { console.warn("Could not restore annotation", error); }
      }
      selectAnnotationTool(toolRef.current);
      restoring.current = false;
      vp.render();
      element.addEventListener(Enums.Events.CAMERA_MODIFIED, sync);
      element.addEventListener(Enums.Events.IMAGE_RENDERED, sync);
      sync();
    })();
    const ro = new ResizeObserver(() => { const re = vpRef.current?.getRenderingEngine(); re?.resize(true, false); sync(); });
    ro.observe(element);
    const changed = () => {
      if (restoring.current) return;
      const items = annotation.state.getAllAnnotations();
      onAnnotationsRef.current?.(JSON.parse(JSON.stringify(items)));
    };
    const events = [ToolEnums.Events.ANNOTATION_COMPLETED, ToolEnums.Events.ANNOTATION_MODIFIED, ToolEnums.Events.ANNOTATION_REMOVED];
    events.forEach(name => eventTarget.addEventListener(name, changed));
    return () => {
      alive = false;
      events.forEach(name => eventTarget.removeEventListener(name, changed));
      ro.disconnect();
      ToolGroupManager.destroyToolGroup(TG);
      vpRef.current?.getRenderingEngine()?.destroy();
      vpRef.current = null;
      imageId.current = "";
    };
  }, [meta?.id]);

  useEffect(() => {
    const vp = vpRef.current, iid = imageId.current;
    if (!cam || !vp || !meta || !iid) return;
    const from = vp.getCamera();
    if (!cam.zoom) vp.resetCamera();
    let to = vp.getCamera();
    if (cam.zoom) to = { ...to, parallelScale: to.parallelScale! / cam.zoom };
    else if (cam.box) {
      const [x0, y0, x1, y1] = cam.box;
      const zoom = Math.min(5, Math.max(1, Math.min(meta.width / (x1 - x0), meta.height / (y1 - y0)) / 1.8));
      const c = utilities.imageToWorldCoords(iid, [(x0 + x1) / 2, (y0 + y1) / 2])!;
      to = { ...to, parallelScale: to.parallelScale! / zoom, focalPoint: c, position: to.position!.map((v, k) => c[k] + v - to.focalPoint![k]) as Types.Point3 };
    }
    let raf = 0;
    const t0 = performance.now(), ms = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 350;
    const mix = (a: Types.Point3, b: Types.Point3, t: number) => a.map((v, k) => v + (b[k] - v) * t) as Types.Point3;
    const step = () => {
      const x = ms ? Math.min(1, (performance.now() - t0) / ms) : 1, t = x * x * (3 - 2 * x);
      vp.setCamera({ parallelScale: from.parallelScale! + (to.parallelScale! - from.parallelScale!) * t,
        focalPoint: mix(from.focalPoint!, to.focalPoint!, t), position: mix(from.position!, to.position!, t) });
      vp.render();
      if (x < 1) raf = requestAnimationFrame(step);
    };
    step();
    return () => cancelAnimationFrame(raf);
  }, [cam?.key]);

  useEffect(() => {
    const vp = vpRef.current, iid = imageId.current;
    if (!focusAnnotationUID || !vp || !meta || !iid) return;
    const item = annotation.state.getAnnotation(focusAnnotationUID);
    const points = item?.data.handles?.points ?? item?.data.contour?.polyline ?? [];
    const pixels = points.map(point => utilities.worldToImageCoords(iid, point)).filter((point): point is [number, number] => !!point);
    if (!pixels.length) return;
    const xs = pixels.map(point => point[0]), ys = pixels.map(point => point[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const zoom = Math.min(5, Math.max(1, Math.min(meta.width / Math.max(1, x1 - x0), meta.height / Math.max(1, y1 - y0)) / 1.8));
    const center = utilities.imageToWorldCoords(iid, [(x0 + x1) / 2, (y0 + y1) / 2]);
    if (!center) return;
    const camera = vp.getCamera();
    vp.setCamera({ focalPoint: center, position: camera.position!.map((value, index) => center[index] + value - camera.focalPoint![index]) as Types.Point3,
      parallelScale: camera.parallelScale! / zoom });
    vp.render();
  }, [focusAnnotationUID, meta?.id]);

  const fb = (meta?.width ?? 1000) / 60; // marker size in image px
  const ui = 12 / (parseFloat(m.slice(7)) || 1); // 12 screen px in image px: agent markers keep their size at any zoom
  const poly = (o: [number, number][]) => o.map((p) => p.join(",")).join(" ");
  return (
    <div className="viewer">
      {/* the focus sits on a parent: Cornerstone's own key listener on .cs swallows every key, Tab too */}
      <div className="xray" tabIndex={0} role="application" aria-label="X-ray" aria-describedby="xray-keys"
        onKeyDown={onKey}
        onFocus={(e) => {
          if (!e.currentTarget.matches(":focus-visible")) return;
          const c: [number, number] = [e.currentTarget.clientWidth / 2, e.currentTarget.clientHeight / 2];
          setPtr(c); mouse("mousemove", c, 0);
        }}
        onBlur={() => { release(); setPtr(null); setHover(null); }}>
      <div
        ref={el}
        className={`cs ${drawing ? "draw" : hover != null ? "pick" : ""}`}
        onContextMenu={(e) => e.preventDefault()}
        onMouseMove={(e) => {
          if (e.nativeEvent.isTrusted && ptr) { release(); setPtr(null); }
          if (!e.buttons) { setHover(toothAt(e)); return; }
          const d = down.current;  // a left drag past the click threshold, or a right/middle drag, is a pan or zoom
          if (e.buttons !== 1 || (d && Math.hypot(e.clientX - d[0], e.clientY - d[1]) >= 4)) onUserCamera?.();
        }}
        onWheel={() => onUserCamera?.()}
        onMouseLeave={() => setHover(null)}
        onMouseDown={(e) => { if (e.button === 0) down.current = [e.clientX, e.clientY]; }}
        onMouseUp={(e) => {
          const d = down.current;
          down.current = null;
          // a click (not a pan/window drag) selects the tooth under the cursor
          if (e.button !== 0 || !d || Math.hypot(e.clientX - d[0], e.clientY - d[1]) >= 4) return;
          if (annotationTool) return;
          if (drawing) { const p = pixelAt(e); if (p) onPoint(p); return; }
          const id = toothAt(e);
          if (id != null) onPick(id, e.shiftKey || e.ctrlKey || e.metaKey);
        }}
      />
      </div>
      {meta && (
        <svg className="layer">
          <g transform={m}>
            {showSeg && <image href={segFile} width={meta.width} height={meta.height} opacity={maskOpacity} />}
            {layer && (
              <image href={layer.url} x={layer.bbox[0]} y={layer.bbox[1]} width={layer.bbox[2] - layer.bbox[0]}
                height={layer.bbox[3] - layer.bbox[1]} opacity={opacity} preserveAspectRatio="none" className="ovl" />
            )}
            {stack?.layer && (
              <image href={stack.layer.url} x={stack.layer.bbox[0]} y={stack.layer.bbox[1]} width={stack.layer.bbox[2] - stack.layer.bbox[0]}
                height={stack.layer.bbox[3] - stack.layer.bbox[1]} opacity={opacity} preserveAspectRatio="none" className="ovl" />
            )}
            {showSeg && meta.teeth.filter(t => !selected.includes(t.id)).map((t) => (
              <polygon key={t.id} points={poly(t.outline)}
                className={`inst ${t.id === hover ? "hover" : ""} ${selected.includes(t.id) ? "picked" : ""}`} />
            ))}
            {showSeg && outlines.map((o, i) => <polygon key={`s${i}`} points={poly(o)} className="tooth" />)}
            {showSeg && pulp.map((o, i) => <polygon key={`p${i}`} points={poly(o)} className="pulp" />)}
            {showCanals && result && (
              <>
                {result.hidden_search?.rejected?.map((r, i) => r.prob_trace?.length ? (
                  <g key={`r${i}`}>
                    <ProbLine t={r.prob_trace} cls="pcand" />
                    <text x={r.prob_trace.at(-1)![0] + fb * 0.5} y={r.prob_trace.at(-1)![1]} fontSize={ui} className="plbl">
                      p {(r.probability ?? 0).toFixed(2)}</text>
                  </g>
                ) : <polyline key={`r${i}`} points={poly(r.centreline)} className="cand" />)}
                {result.fast_breaks?.map((f, i) => (
                  <g key={`f${i}`} className="fb">
                    <circle cx={f.xy[0]} cy={f.xy[1]} r={fb * 0.6} />
                    <text x={f.xy[0] + fb} y={f.xy[1]} fontSize={ui}>fast break</text>
                  </g>
                ))}
              </>
            )}
            {lines.map((l) => {
              const old = l.source === "tracer" && !l.canal, at = (old || l.source === "refused" ? l.points[0] : l.points.at(-1)!), open = why === l.key;
              const free = !drawing && !annotationTool, act = l.source === "refused" ? () => setWhy(open ? null : l.key) : onLine && free ? () => onLine(l) : null;
              return (
                <g key={l.key} className={`tline ${l.source} ${l.flagged ? "flagged" : ""} ${old ? "old" : ""} ${hotLine === l.key ? "hot" : ""}`}>
                  <polyline points={poly(l.points)} />
                  <g {...(act && { className: free ? "ask" : "", role: "button", tabIndex: 0, "aria-label": l.source === "refused" ? `Refused line ${l.label}. ${l.note}` : `Show ${l.label} in the list`,
                    onClick: act, onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } } })}>
                    {l.source === "refused" && <polyline points={poly(l.points)} className="hit" />}
                    <text x={at[0] + ui * 0.6} y={at[1]} fontSize={ui * 1.1}>{l.label}{open ? ` refused: ${l.note}` : ""}</text>
                  </g>
                  {l.canal?.paired && <Paired id={l.canal.id} p={l.canal.paired} fb={ui * 1.06} />}
                </g>
              );
            })}
            {stack && Object.entries(stack.cands).map(([id, c]) => (
              <g key={id} className="scand">
                <polyline points={poly(c.centreline)} />
                <text x={c.centreline.at(-1)![0] + fb * 0.6} y={c.centreline.at(-1)![1]} fontSize={ui}>{id}</text>
              </g>
            ))}
            {plot && (
              <g className="outPlot">
                {plot.lines.map((l, i) => (
                  <g key={i} className={plotHl == null ? "" : plotHl === i ? "lit" : "dim"}>
                    <polyline points={poly(l)} /><text x={l[0][0] + fb * 0.5} y={l[0][1]} fontSize={ui}>{plot.labels[i] || i + 1}</text>
                  </g>
                ))}
                {plot.points.map((p, i) => (
                  <g key={`p${i}`} className={plotHl == null ? "" : plotHl === plot.lines.length + i ? "lit" : "dim"}>
                    <circle cx={p[0]} cy={p[1]} r={fb * 0.3} />{plot.pointLabels[i] && <text x={p[0] + fb * 0.5} y={p[1]} fontSize={ui}>{plot.pointLabels[i]}</text>}
                  </g>
                ))}
              </g>
            )}
            {live?.ghost && (live.ghost.points ? (
              <g className="aiGhost">
                <polyline points={poly(live.ghost.points)} />
                {live.ghost.points.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={fb * 0.22} />)}
              </g>
            ) : live.ghost.at && <g className="aiGhost"><circle cx={live.ghost.at[0]} cy={live.ghost.at[1]} r={fb * 0.45} /></g>)}
            {live?.flash && (live.flash.status === "ok"
              ? live.flash.after && <polyline key={live.flash.n} points={poly(live.flash.after)} className="flash ok" />
              : <g key={live.flash.n} className="flash bad">
                  {live.flash.tried && <polyline points={poly(live.flash.tried)} />}
                  {live.flash.kinks.map((k, i) => <circle key={i} cx={k[0]} cy={k[1]} r={fb * 0.5} />)}
                </g>)}
            {focus && (() => {
              const [x0, y0, x1, y1] = focus.box, f = ui, w = focus.label.length * f * 0.55 + f, top = y0 - f * 1.7;
              return (
                <g className="focusbox">
                  <path fillRule="evenodd" d={`M-99999 -99999H99999V99999H-99999Z M${x0} ${y0}V${y1}H${x1}V${y0}Z`} className="dimout" />
                  <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} className="edge" />
                  <rect x={x0} y={top} width={w} height={f * 1.5} rx={f * 0.3} className="tag" />
                  <text x={x0 + f * 0.5} y={top + f * 1.07} fontSize={f}>{focus.label}</text>
                </g>
              );
            })()}
            {marks?.map((k, i) => {
              if (!k.box) return null;
              const [x0, y0, x1, y1] = k.box, f = ui, lit = k.id === hot;
              // pins that land on the same corner stack downwards
              const same = marks.slice(0, i).filter((o) => o.box && Math.abs(o.box[2] - x1) < f && Math.abs(o.box[1] - y0) < f).length;
              const why = k.status === "refused" ? `Refused: ${k.note}` : "";
              return (
                <g key={k.id} className={`mark ${k.status} ${lit ? "lit" : ""}`}>
                  {lit && !(focus && k.focus) && <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} className="edge" />}
                  {why && (lit || k === marks.filter((o) => o.status === "refused").at(-1)) && <>
                    <rect x={x0} y={y1 + f * 0.3} width={why.length * f * 0.53 + f} height={f * 1.5} rx={f * 0.3} className="tag" />
                    <text x={x0 + f * 0.5} y={y1 + f * 1.37} fontSize={f}>{why}</text>
                  </>}
                  <g className="pin" role="button" tabIndex={0} aria-label={`${k.noun ?? "Step"} ${k.n}: ${k.title}${why ? ". " + why : ""}`}
                    onClick={() => onMark?.(k.id)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onMark?.(k.id); } }}>
                    <circle cx={x1} cy={y0 + same * f * 1.7} r={f * 0.8} />
                    <text x={x1} y={y0 + same * f * 1.7 + f * 0.32} fontSize={f} textAnchor="middle">{k.n}</text>
                  </g>
                </g>
              );
            })}
            {prev && <polyline points={poly(prev.path)} className="doc draft" />}
            {handles?.map((h) => h.points.map((p, i) => (i % K === 0 || i === h.points.length - 1) && (
              <circle key={`${h.id}${i}`} cx={p[0]} cy={p[1]} r={fb * 0.3} className="handle" data-canal={h.id} tabIndex={0} role="button" aria-label={`${h.id}, point ${i + 1} of ${h.points.length}. Arrow keys move it.`} {...bind(h.id, i)} />
            )))}
            {closed && draft.length > 2 ? <polygon points={poly(draft)} className="doc draft" fillOpacity={0.15} /> : <polyline points={poly(draft)} className="doc draft" />}
            {pins?.map((p, i) => {
              const color = p.kind === "missing" ? "#55f4ca" : "#ff9b70";
              return <g key={i} transform={`translate(${p.x},${p.y})`} pointerEvents="none">
                <circle r={ui*.85} fill="none" stroke={color} strokeWidth={ui*.16} />
                <circle r={ui*.16} fill={color} />
                <circle cx={ui} cy={-ui} r={ui*.73} fill={color} />
                <text x={ui} y={-ui*.68} textAnchor="middle" fill="#091520" fontWeight="bold" fontSize={ui}>{i+1}</text>
              </g>;
            })}
            {draft.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={fb * 0.25} className="docpt" />)}
          </g>
        </svg>
      )}
      {ptr && <i className={`keyptr ${pressed ? "down" : ""}`} style={{ left: ptr[0], top: ptr[1] }} aria-hidden="true" />}
      <p id="xray-keys" className={ptr ? "keyhint" : "sr"} role="status">
        {!ptr ? "Arrow keys move the pointer, Enter clicks." : pressed ? "Arrow keys drag. Enter releases."
          : annotationTool ? "Arrow keys move. Enter presses, Enter again releases." : drawing ? "Arrow keys move. Enter adds a point."
          : hover != null ? "Tooth here. Enter selects it, Shift + Enter joins it." : "Arrow keys move the pointer. Shift: small steps."}</p>
    </div>
  );
}
