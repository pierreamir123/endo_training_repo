---
name: medsam-outline
description: Review a MedSAM tooth-outline proposal without changing pulp segmentation.
---

# MedSAM outline review

MedSAM provides a box-prompted candidate for a root with an estimated missing tip. Compare its green extension against both visible margins in the original X-ray and the existing flood proposal. Select refine only when the image supports the boundary. A candidate can leak into adjacent anatomy or miss the tip. Use uncertain when the image does not resolve the boundary.

The host checks candidate size, connectivity, contrast, tip coverage and protected labels. It stages accepted changes and runs the existing retrace. Tooth corrections must preserve pulp pixels. A failed retrace leaves the original result in place. Never infer a canal or treatment plan from the model mask alone.
