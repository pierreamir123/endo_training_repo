---
date: 2026-11-22
updated: 2026-11-22
type: plan
status: draft
tags: [plan, endo-agent]
project: "[[ENDO X-ray AI]]"
confidence: medium
ai-first: true
---

## For future agent
Stage-by-stage design of the analysis in the Endo agent, with the measured limits of the canal-evidence method and the benchmark that decided which classical filters were kept or rejected. Numbers come from synthetic roots plus a few real roots, so they are engineering checks, not accuracy. Written 2026-11-22.

# Analysis Pipeline

Principle: **PRNet says where; classical computer vision says what the pixels show; a finding needs both.**

| Stage | Input | Method | Output | When it fails |
|---|---|---|---|---|
| De-identify | DICOM | Whitelist tags, spacing check | `image16`, `view8`, meta | No spacing: length refused |
| Quality gate | image | Cone cut or metal fraction, contrast | Warning text | Warnings only; never blocks |
| Segmentation | `view8` | PRNet, overlap 0.5 | Class mask | Warn on implants or cone cut |
| Clean masks | mask | Open/close, drop tiny parts, pulp inside tooth | Clean mask | Empty mask: indeterminate |
| Dentist points | image + mask | Click tooth, orifice, apex | Axis of the root | Rejected if apex too close |
| Canal strip | native image | Straighten the root, 0.02 mm steps | Strip image | Out of image: rejected |
| Canal evidence | strip | Average 1 mm along the root, fit background, find dark valleys, link them into tracks | Sequence such as [2, 1] | `indeterminate` |
| Grade | raw and median-filtered result + pulp mask | Both must agree and touch pulp | supported, weak, none | Weak or none shows no count |
| Length | tracks + spacing | Path length in mm | Estimate range | No spacing: null |
| Risk and suggestion | grade + signs | Table | `visible_multiple`, `raised`, `cant_tell` | Defaults to `cant_tell` |

## Measured limits of the canal method (synthetic roots, 8 seeds; do not tune)
- Contrast 180, noise 40: one canal and 2-1, 1-2-1, 2, 1-2, 2-1-2 all 8 of 8.
- Contrast 90: two-canal patterns starting or ending in 2 fell to 5 of 8.
- Second canal at 50% depth: 3 of 8 for pattern 2. At 30% depth: **0 of 8, read as one canal**.
- Contrast 60, noise 80: everything fails. Three canals: 0 of 8, so the tool reports at most 2.
- Real case_14 premolars: one track each, stable under 10 pixel click jitter. Counts are unvalidated.
- A "1" never lowers hidden-canal risk.

## Classical filter benchmark (6 seeds; patterns 1, 2-1, 2, 1-2)
| Case | raw | median 5x5 | CLAHE | ridge filter |
|---|---|---|---|---|
| Low contrast 60 / noise 80 | 0,0,0,0 | **6,6,6,6** | 0,0,0,0 | 1,0,0,0 |
| Second canal at 50% depth | 6,6,1,1 | **6,6,6,6** | 6,6,1,1 | 6,0,0,0 |
| Second canal at 30% depth | 6,0,0,0 | 6,0,0,0 | 6,0,0,0 | 6,0,0,0 |
| Texture, no canal: false canal | 1 of 6 | **6 of 6** | 6 of 6 | 0 of 6 |

The median filter raises sensitivity **and** false alarms. Bilateral, non-local means, black top-hat and Gabor were not better and are rejected. CLAHE is kept only for the dentist's display toggle (TV-CLAHE literature: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12347500/ , from source snippet). On 87 random strips through bone (no canal possible), raw+median agreement alone still fooled the check on 16 strips (18%), which is why the **pulp gate** exists; with the gate 0 of 87 reached "supported" (as of 2026-11-22, local test `cv_negative_control_bone_strips_local`). Closest prior work on canal tracking (sliding-window Viterbi, link not opened): https://mdpi.com/2076-3417/15/24/13142 .

```mermaid
flowchart TD
  IMG["Native image"] --> RAW["Canal evidence on raw pixels"]
  IMG --> MED["Canal evidence after 5x5 median"]
  SEG["PRNet pulp mask"] --> GATE["Pulp gate: track must lie in pulp"]
  RAW --> AGREE{"Both visible and same shape?"}
  MED --> AGREE
  AGREE -->|yes| GATE
  AGREE -->|no| WEAK["Weak or none"]
  GATE -->|pass| OK["Supported"]
  GATE -->|fail| WEAK
```

Related: [[04 Segmentation Plan]], [[06 Agent Design]].

## As built (2026-11-22)
Code: `endo_agent/canals.py` (verbatim from the plan), `cv.py`, `risk.py`, `measure.py`, `segment.py`. Passing checks: 43 assert-based tests in `endo_agent/test_agent.py`, including the six synthetic patterns, rotation invariance, the faint-second-canal rule and the bone-strip control.

**Known limits found while building (not tuned away):**
- **A canal that vanishes completely is not flagged.** `fast_break` needs a visible single track whose depth falls but continues. If the valley disappears (depth 20 against 180 in the test), the view is `indeterminate`, graded weak, and the risk shows `cant_tell`. Pinned by test `risk_vanishing_canal_known_limit`.
- **The image-quality warnings never fired on the 46 local X-rays.** Highest saturated-pixel fraction was 6.2% (threshold 10%); the bright region in case_30 is only 0.15% saturated, so saturation cannot see it. All 46 have a 1st-99th percentile spread above 1800 counts (threshold 819). The thresholds are unvalidated first guesses and the gate is effectively inert on this set.
- Mean tooth-region overlap of the app's segmentation with the earlier prediction run was 0.957 (minimum 0.81) over the 46 images; the settings differ (overlap 0.5 with Gaussian blending), so this is a consistency check, not accuracy.
- case_14, both premolars: grade `supported`, one canal `[1]`, 92-94% of the track inside PRNet's pulp, no warning sign, risk `cant_tell`. Lengths are orifice to apex only (no crown point exists): 12.0 mm straight / 12.4 mm along the canal, and 15.0 / 15.6 mm. No reference measurement exists, so these are not validated.
