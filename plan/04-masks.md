# Masks: DenPAR teeth, PRNet pulp

| What | From |
|---|---|
| Tooth outline, one per tooth | DenPAR `tooth_seg.onnx` (YOLOv8s-seg, 768 px) |
| Pulp, root filling | PRNet, always kept |
| Bone, crown, filling, implant, ortho, apical periodontitis | PRNet |

DenPAR's apex/CEJ model (`surf_pose.onnx`) is **not** used.

```mermaid
flowchart LR
  I[image.png] --> P[PRNet + refine] --> PM[10-class mask]
  I --> D[DenPAR] --> DI[tooth instances]
  PM & DI --> F{fuse}
  F --> MK[mask.npy]
  F --> TH[teeth.npy]
  F --> IN[meta: source per tooth, agreement]
```

## Rules: `fuse(prnet, instances) -> (mask, teeth, info)`

1. `teeth` = DenPAR instances; where two overlap the higher score wins; drop pieces under 1% of the image.
2. PRNet pulp or root filling connected to a tooth is added to that tooth, so a clipped outline does not cut it.
3. PRNet tooth pixels outside every tooth become background (this removes spill into bone).
4. Pixels inside a tooth that PRNet called background, bone or periapical become dentin (class 1).
5. A PRNet tooth piece DenPAR barely covers (under 30%) is kept as its own tooth **only if it holds pulp or root
   filling**, so a missed tooth survives and a bone blob does not. It is marked `source: prnet`.
6. No DenPAR tooth at all: use PRNet as today, marked `source: prnet`.

`TOOTH_MODEL=prnet` in `.env` skips the fusion and keeps PRNet teeth.

`info`: per tooth `source`, `agreement` (Dice against PRNet) and `check` when agreement is under 0.8. The UI shows
`check`; the engineer is told about it.

`mask_model.npy` stays the raw PRNet output. `teeth.npy` comes from the fusion, not from `tooth_instances`; after
a painted correction the existing `tooth_instances` path still applies.

## What was measured before deciding

| Test | PRNet | DenPAR |
|---|---|---|
| Tooth Dice, 501 PRAD test images, mean | 0.907 | 0.757 |
| Same, median | 0.933 | 0.852 |

PRAD favours PRNet, which was trained on it. On the live test films DenPAR separated teeth more cleanly and
spilled less into bone, **judged by eye only**. It also **cuts off some root tips**, which shortens measured
lengths, and has patches and holes on some films. Trimming PRNet with DenPAR scored worse (0.881).

## Licence

The ONNX files say **AGPL-3.0** and the model repository states no licence. Local research use only until this is
settled; do not ship or host the app with them.
