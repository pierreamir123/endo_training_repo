---
name: trace-lab
description: Write your own image processing to find hidden root canals - scikit-image, OpenCV and SimpleITK filters, stacking several filters, and k-means or GMM clustering on the stack. Read when filter_stack or the standard maps do not settle a canal.
---

# trace-lab

There is no preset filter tool: you write the code (your filters, parameters, combination). But ALL the filters are one call away:
`import sys; sys.path.insert(0, "/skills/cv-engineer"); import cvout; cvout.insights([x0, y0, x1, y1])` runs every filter of the lab
(sato, frangi, meijering, tophat, lcr, gabor, dog, objectness) on a box, prints each one's strength and strongest point, the places where
at least half of them agree, and saves a contact sheet of all of them (clickable chips on the X-ray). `cvout.filters()` returns all the
maps for your own combination. The tracer's own methods (ridge, minpath, gmm, kmeans ...) are the pictures in /case/maps/. It runs in the sandbox (numpy, scipy, scikit-image, cv2, SimpleITK, skan, scikit-learn; no network).

1. Write `/tmp/try.py`, 2. run it with `execute` (`python /tmp/try.py`), 3. call `lab_candidates()`, 4. `accept_candidate("L1", ...)` or not.

```python
import sys; sys.path.insert(0, "/skills/trace-lab"); import lab
import cv2, numpy as np, SimpleITK as sitk
from skimage import filters

ctx = lab.load("/case")          # ctx.g = smoothed CLAHE crop (float32), ctx.inner = root interior, ctx.x0/y0 = crop origin

# your own filters: f(g) -> float image, LARGE on thin dark lines
lab.FILTERS["hessian"] = lambda g: filters.hessian(g, sigmas=(2, 3), black_ridges=True)
lab.FILTERS["blackhat_line"] = lambda g: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
lab.FILTERS["curvature"] = lambda g: np.maximum(sitk.GetArrayFromImage(sitk.LaplacianRecursiveGaussian(sitk.GetImageFromArray(g), 2.0)), 0)

maps = lab.maps(ctx, ["hessian", "blackhat_line", "curvature", "sato", "objectness"])   # each scaled 0..1
st = lab.stack(ctx, maps, "gmm", k=3)        # or "kmeans" (k=2..5), "mean", "min"
lines = lab.lines(ctx, st, top_pct=92)       # long lines along the root, canals already traced are skipped
print(lines.keys(), lab.save(ctx, st, lines, "gmm of 5 filters"))
```

Built-in filters: sato, frangi, meijering, tophat, lcr, gabor, negative, dog, objectness.
`negative` is the inverted film (darkness, not a line shape): use it with a line filter, not alone.

Judging the result: a line that appears with 2+ different stacks or modes is more likely a canal; a line that appears
with one filter only, or hugs the root wall, is not. Every `execute` and tool call costs time: at most 2-3 scripts.
