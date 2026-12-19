import { LengthTool, HeightTool, AngleTool, CobbAngleTool, BidirectionalTool, ProbeTool,
  RectangleROITool, EllipticalROITool, CircleROITool, PlanarFreehandROITool,
  SplineROITool, LivewireContourTool, ArrowAnnotateTool, EraserTool } from "@cornerstonejs/tools";

// Tools designed for a single 2-D image. Volume and ultrasound tools need different data.
export const ANNOTATION_TOOLS = [
  { tool: LengthTool, label: "Length", group: "Measure", calibrated: true },
  { tool: HeightTool, label: "Height", group: "Measure", calibrated: true },
  { tool: BidirectionalTool, label: "Two dimensions", group: "Measure", calibrated: true },
  { tool: AngleTool, label: "Angle", group: "Measure", calibrated: false },
  { tool: CobbAngleTool, label: "Cobb angle", group: "Measure", calibrated: false },
  { tool: ProbeTool, label: "Pixel probe", group: "Measure", calibrated: false },
  { tool: RectangleROITool, label: "Rectangle", group: "Outline", calibrated: false },
  { tool: EllipticalROITool, label: "Ellipse", group: "Outline", calibrated: false },
  { tool: CircleROITool, label: "Circle", group: "Outline", calibrated: false },
  { tool: PlanarFreehandROITool, label: "Freehand", group: "Outline", calibrated: false },
  { tool: SplineROITool, label: "Spline", group: "Outline", calibrated: false },
  { tool: LivewireContourTool, label: "Livewire", group: "Outline", calibrated: false },
  { tool: ArrowAnnotateTool, label: "Arrow and note", group: "Mark", calibrated: false },
  { tool: EraserTool, label: "Erase annotation", group: "Mark", calibrated: false },
] as const;
