from pathlib import Path
import cv2
import numpy as np
import pydicom

ROOT = Path(__file__).parent
OUT = ROOT / "annotation_walkthrough.mp4"
W, H, FPS = 1280, 720, 24
BG = (18, 25, 33)
TEAL = (99, 220, 190)
WHITE = (238, 242, 246)
MUTED = (172, 185, 197)
ORANGE = (76, 158, 242)

ds = pydicom.dcmread(str(ROOT / "dicom.dcm"))
raw = ds.pixel_array.astype(np.float32)
lo, hi = np.percentile(raw, (1, 99.5))
xray = np.clip((raw - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
xray = cv2.cvtColor(xray, cv2.COLOR_GRAY2BGR)
vh, vw = 470, 754
xray = cv2.resize(xray, (vw, vh), interpolation=cv2.INTER_AREA)

def text(im, value, xy, size=0.7, color=WHITE, thick=1):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)

def slide(title, subtitle, step, draw=None):
    im = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(im, (0, 0), (W, 78), (27, 38, 48), -1)
    cv2.circle(im, (37, 38), 9, TEAL, -1)
    text(im, "ENDO CANAL  |  DICOM ANNOTATION WALKTHROUGH", (58, 45), .55, WHITE, 2)
    text(im, title, (54, 135), .92, WHITE, 2)
    text(im, subtitle, (56, 178), .55, MUTED)
    cv2.rectangle(im, (56, 206), (56 + vw, 206 + vh), (7, 12, 18), -1)
    im[206:206+vh, 56:56+vw] = xray.copy()
    cv2.rectangle(im, (842, 206), (1222, 754), (27, 38, 48), -1)
    text(im, step, (867, 245), .62, TEAL, 2)
    if draw:
        draw(im)
    cv2.rectangle(im, (56, 690), (1222, 693), (58, 73, 85), -1)
    return im

def callout(lines):
    def draw(im):
        for i, line in enumerate(lines):
            text(im, line, (867, 300 + 38*i), .49, WHITE)
    return draw

frames = [
    slide("Annotate a periapical DICOM", "A practical case workflow using the supplied demo image", "CASE WORKFLOW", callout(["Open the DICOM", "Choose annotation mode", "Trace and label roots", "Save clinician annotations"])),
    slide("1  Open the DICOM case", "Use the app's Open X-ray control and select dicom.dcm", "OPEN IMAGE", callout(["Open X-ray", "Choose dicom.dcm", "Wait for the image", "to load in the viewer"])),
    slide("2  Choose Annotation mode", "Select Annotation mode on the start page", "ANNOTATION MODE", callout(["Pick the clinician", "annotation workspace", "Analysis mode remains", "available from Switch mode"])),
    slide("3  Select the tooth", "Click the tooth to focus your annotation", "TOOTH SELECTION", callout(["Choose the target tooth", "from the image", "Pan with middle-drag", "Zoom with wheel/right-drag"])),
]

def draw_root(im):
    x0, y0 = 867, 300
    for label, val in [("Root name", "Mesial"), ("Root morphology", "Curved"), ("Canal configuration", "Vertucci IV")]:
        text(im, label, (x0,y0), .45, MUTED)
        cv2.rectangle(im, (x0,y0+12), (1190,y0+49), (39,54,66), -1)
        text(im, val, (x0+12,y0+38), .5, WHITE)
        y0 += 83

def draw_trace(im):
    ox, oy = 56, 206
    points = np.array([[ox+380,oy+110],[ox+398,oy+220],[ox+410,oy+330],[ox+430,oy+445]],np.int32)
    cv2.polylines(im,[points],False,(245,71,153),3,cv2.LINE_AA)
    for p in points:
        cv2.circle(im,tuple(p),5,(245,71,153),-1,cv2.LINE_AA)
    text(im,"Canal trace: orifice to apex",(867,300),.46,WHITE)
    text(im,"Draw canal, place points,",(867,340),.46,MUTED)
    text(im,"then press Finish.",(867,374),.46,MUTED)

frames.extend([
    slide("4  Mark and measure", "Choose a grouped Cornerstone tool for the task", "IMAGE ANNOTATIONS", callout(["Measure: length, angle,", "probe and dimensions", "Outline: freehand, spline,", "ellipse or rectangle", "Mark: arrow or erase"])),
    slide("5  Trace each canal", "Trace along the visible canal from orifice toward apex", "CANAL TRACING", draw_trace),
    slide("6  Record root and canal type", "Add a root record and document your clinical interpretation", "ROOT RECORD", draw_root),
    slide("7  Save the case", "Use Save corrections, tracing and diagnosis", "SAVE", callout(["Save to the case record", "Review the image marks", "and root descriptions", "before finishing"])),
    slide("Review before clinical use", "Image annotations are clinician-entered records", "CLINICAL REVIEW", callout(["Verify every trace", "and root classification", "Measurements need", "clinical verification", "Demo walkthrough only"])),
])

writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W,H))
for idx, frame in enumerate(frames):
    for _ in range(FPS * 4):
        writer.write(frame)
writer.release()
print(OUT)
