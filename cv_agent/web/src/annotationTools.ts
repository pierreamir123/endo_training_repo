import { LengthTool, HeightTool, AngleTool, CobbAngleTool, BidirectionalTool, ProbeTool,
  RectangleROITool, EllipticalROITool, CircleROITool, PlanarFreehandROITool,
  SplineROITool, LivewireContourTool, ArrowAnnotateTool, EraserTool } from "@cornerstonejs/tools";

// Tools designed for a single 2-D image. Volume and ultrasound tools need different data.
export const ANNOTATION_TOOLS = ([
  { id: "length", tool: LengthTool, label: "Length", shortcut: "L", group: "Measure", calibrated: true },
  { id: "height", tool: HeightTool, label: "Height", shortcut: "H", group: "Measure", calibrated: true },
  { id: "bidirectional", tool: BidirectionalTool, label: "Two dimensions", shortcut: "B", group: "Measure", calibrated: true },
  { id: "angle", tool: AngleTool, label: "Angle", shortcut: "A", group: "Measure", calibrated: false },
  { id: "cobb-angle", tool: CobbAngleTool, label: "Cobb angle", shortcut: "K", group: "Measure", calibrated: false },
  { id: "pixel-probe", tool: ProbeTool, label: "Pixel probe", shortcut: "P", group: "Measure", calibrated: false },
  { id: "rectangle", tool: RectangleROITool, label: "Rectangle", shortcut: "R", group: "Outline", calibrated: false },
  { id: "ellipse", tool: EllipticalROITool, label: "Ellipse", shortcut: "O", group: "Outline", calibrated: false },
  { id: "circle", tool: CircleROITool, label: "Circle", shortcut: "C", group: "Outline", calibrated: false },
  { id: "freehand", tool: PlanarFreehandROITool, label: "Freehand", shortcut: "F", group: "Outline", calibrated: false },
  { id: "spline", tool: SplineROITool, label: "Spline", shortcut: "S", group: "Outline", calibrated: false },
  { id: "livewire", tool: LivewireContourTool, label: "Livewire", shortcut: "W", group: "Outline", calibrated: false },
  { id: "arrow-note", tool: ArrowAnnotateTool, label: "Arrow and note", shortcut: "N", group: "Mark", calibrated: false },
  { id: "erase", tool: EraserTool, label: "Erase annotation", shortcut: "E", group: "Mark", calibrated: false },
] as const).map(tool => ({ ...tool, availability: "single-image" as const }));
