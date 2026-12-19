import { LengthTool, HeightTool, AngleTool, CobbAngleTool, BidirectionalTool, ProbeTool,
  RectangleROITool, EllipticalROITool, CircleROITool, PlanarFreehandROITool,
  SplineROITool, LivewireContourTool, ArrowAnnotateTool, EraserTool } from "@cornerstonejs/tools";

// Tools designed for a single 2-D image. Volume and ultrasound tools need different data.
export const ANNOTATION_TOOLS = ([
  { id: "length", tool: LengthTool, label: "Length", icon: "↔", shortcut: "L", group: "Measure", calibrated: true },
  { id: "height", tool: HeightTool, label: "Height", icon: "↕", shortcut: "H", group: "Measure", calibrated: true },
  { id: "bidirectional", tool: BidirectionalTool, label: "Two dimensions", icon: "✣", shortcut: "B", group: "Measure", calibrated: true },
  { id: "angle", tool: AngleTool, label: "Angle", icon: "∠", shortcut: "A", group: "Measure", calibrated: false },
  { id: "cobb-angle", tool: CobbAngleTool, label: "Cobb angle", icon: "∠", shortcut: "K", group: "Measure", calibrated: false },
  { id: "pixel-probe", tool: ProbeTool, label: "Pixel probe", icon: "◎", shortcut: "P", group: "Measure", calibrated: false },
  { id: "rectangle", tool: RectangleROITool, label: "Rectangle", icon: "□", shortcut: "R", group: "Outline", calibrated: false },
  { id: "ellipse", tool: EllipticalROITool, label: "Ellipse", icon: "◯", shortcut: "O", group: "Outline", calibrated: false },
  { id: "circle", tool: CircleROITool, label: "Circle", icon: "○", shortcut: "C", group: "Outline", calibrated: false },
  { id: "freehand", tool: PlanarFreehandROITool, label: "Freehand", icon: "〰", shortcut: "F", group: "Outline", calibrated: false },
  { id: "spline", tool: SplineROITool, label: "Spline", icon: "⌁", shortcut: "S", group: "Outline", calibrated: false },
  { id: "livewire", tool: LivewireContourTool, label: "Livewire", icon: "⤳", shortcut: "W", group: "Outline", calibrated: false },
  { id: "arrow-note", tool: ArrowAnnotateTool, label: "Arrow and note", icon: "↗", shortcut: "N", group: "Mark", calibrated: false },
  { id: "erase", tool: EraserTool, label: "Erase annotation", icon: "⌫", shortcut: "E", group: "Mark", calibrated: false },
] as const).map(tool => ({ ...tool, availability: "single-image" as const }));

export const ANNOTATION_TOOL_GROUPS = ["Measure", "Outline", "Mark"] as const;
