---
name: canal-trace
description: Trace visible and hidden root canals of one premolar or molar (selected by a box) on a periapical X-ray + PRNet mask; gives roots, canals per root, configuration and Vertucci type per root, canal/working lengths, Schneider curvature, clinical findings, and warns when fewer canals are found than that tooth usually has. Start every canal analysis here.
---

# canal-trace (premolars, molars)

Inputs in `/case`: `image.png` (gray X-ray), `mask.npy` (0 bg, 1 Tooth, 2 Alveolar bone, 3 Root canal filling,
4 Crown, 5 Implant, 6 Filling, 7 Pulp, 8 Ortho, 9 Apical periodontitis), `roi.json`:
- `box` `[x0, y0, x1, y1]` - the dentist's box around the tooth (what the app sends). Tooth = segmented tooth
  inside it (component at the box centre, else the largest); axis by PCA; apex = end with more bone; the
  outline is cut where the root narrows to its tip (the model often labels bone below the apex as tooth).
- `crown_xy` + `apex_xy` (optional, overrides `box`) - exact crown tip and radiographic apex.
- `tooth_xy` - single click, last fallback (watershed split).
- `fdi` (14-17, 24-27, 34-37, 44-47), `mm_per_px` or null, `projection` straight|mesial|distal.

## Run
```
python /skills/canal-trace/trace.py /case [--methods all | profile,ridge,frangi,tophat,gabor,lcr,gmm,kmeans,minpath]
                                          [--min-agree 2] [--enhance none|tvclahe] [--prom 0.06] [--hidden-len 0.25]
```
Writes `/case/result.json` (schema below), `/case/overlay.png`, and small previews to LOOK at: `/case/view/overlay.jpg`
(tooth crop) and `/case/view/probability.jpg` (canal probability on the X-ray). In `overlay.png`: green = visible canal, orange = accepted
hidden canal, thin yellow = rejected single-method candidate, magenta X = fast break. Each run overwrites both.
It also writes `/case/maps/<name>.png` (cleared every run): the straightened root (`strip`, crown at top), each
method's map, and `overlay` (tracks on the strip), listed in `result.images` with a caption - look at them (or
their statistics) to judge a candidate. Your own scripts may add PNGs to `/case/maps/` the same way.

## Hidden-canal techniques (the segmentation only sees canals it was trained on; these look past it)
| method | what it finds | evidence / origin |
|---|---|---|
| `profile` | dark valleys across the root after averaging along it | radiographic canal = radiolucent line |
| `ridge` | multi-scale Hessian dark ridges (Sato) at canal-width scales | vesselness filters for tubular structures |
| `frangi` | Frangi vesselness: dark tube-shaped structures (Hessian eigenvalue ratios) | Frangi 1998, vessel/tube enhancement |
| `tophat` | horizontal black top-hat: dark gaps narrower than ~3 canal widths | morphological dark-feature extraction |
| `gabor` | even Gabor filter tuned to a canal-width dark band running along the root | oriented texture / line filters |
| `lcr` | local contrast ratio: darker than BOTH sides 1.2 canal widths away, over local noise | contrast-to-noise detection |
| `gmm` | Gaussian mixture (own EM, 2 vs 3 classes by BIC; `--gmm-k N` forces N clusters) of radiolucency outside the visible canal; posterior of the darkest class | statistical intensity clustering |
| `kmeans` | k-means of [radiolucency, local residual, ridge, lcr] outside the visible canal; soft membership of the canal cluster | feature clustering |
| `minpath` | cheapest orifice->apex path through the ridge map, each side of the visible canal | minimal-path / geodesic centreline tracing |

`gmm`/`kmeans` only report when the canal class is a small minority (<20% / <25%) clearly apart from dentin
(GMM: >3 SD; real canal-free roots measure 2.1-2.6 SD, a faint synthetic canal 7.6) - otherwise they'd split
plain dentin noise. `gabor` is tuned to `CANAL_MM` (0.3 mm); canals much thinner than that it misses.
| `--enhance tvclahe` | TV denoise + CLAHE before searching | 93-98% canal detection vs CBCT (JCM 2025, PMC12347500) |
| fast break (always on) | visible canal fading abruptly / ending before the apex, mid or apical third | clinical sign of a canal split |

A hidden canal is accepted only when tracks from `--min-agree` distinct technique FAMILIES (filters: ridge, frangi,
tophat, gabor, lcr / clustering: gmm, kmeans / profile: profile, minpath) run in the same place over >= half their
length. Several methods of one family count once (they read the same pixels the same way), and if fewer families
were run than `--min-agree`, nothing is accepted. Everything else is listed in `hidden_search.rejected` (with
position) and drawn thin yellow - evidence, not findings.

## Search protocol (iterate - one run proves nothing)
1. Baseline: `--methods profile` (one family: it confirms nothing, it only lists candidates). 2. All methods: `--methods all`.
3. Same + `--enhance tvclahe`. 4. Sensitive: `--methods all --prom 0.04 --hidden-len 0.18`.
   A family run alone (filters `ridge,frangi,gabor`) can confirm nothing at `--min-agree 2`; pair one method from
   each of two families (e.g. `ridge,gmm`) to see which candidates survive across DIFFERENT families.
5. Targeted (when the prior expects more canals, or a fast break / root without canal is reported): copy to
   /case/trace.py and focus - e.g. restrict the search to below the fast break, change `CANAL_MM` (0.2-0.5),
   `MARGIN`, `ALONG`, or add another technique (Gabor/oriented filter, Frangi, local-contrast ratio).
6. A canal is real only if it is accepted in >= 2 different runs at the same place. Keep a table of every run in
   /case/search_log.md (args, accepted, rejected, fast breaks), then re-run the best setting last so
   result.json / overlay.png match the conclusion.

## Anatomy to check the result against (approximate; the script warns from these, never adds canals)
| FDI | tooth | expect | usual anatomy |
|---|---|---|---|
| 14, 24 | maxillary 1st premolar | 2+ canals ~90% | IV ~62%, II ~18%; 2 roots (buccal + palatal) in ~54% - warns if 1 root found |
| 15, 25 | maxillary 2nd premolar | 2+ ~52% | I ~48%, II ~22%, V ~11% |
| 34, 44 | mandibular 1st premolar | 2+ ~30% | I ~70%, V ~24% (canal splits low - look apically); IX (1 -> 3 canals) in grooved roots |
| 35, 45 | mandibular 2nd premolar | 2+ ~3% | I ~97% |
| 16, 26 | maxillary 1st molar | 3+ ~95% | 3 roots (MB, DB, P); MB2 ~60% |
| 17, 27 | maxillary 2nd molar | 3+ ~90% | 3 roots, often fused; MB2 ~35% |
| 36, 46 | mandibular 1st molar | 3+ ~95% | 2 roots (M, D); 3 canals ~65%, 4 ~30% |
| 37, 47 | mandibular 2nd molar | 3+ ~85% | 2 roots; C-shaped ~10% |

On one 2-D view, buccal and lingual canals of the same root overlap: a molar mesial root usually shows as ONE
canal although it has two. Fewer canals than expected -> re-run a copy with lower `PROM` / `HIDDEN_LEN` and look
for a "fast break" (canal suddenly narrowing/vanishing = split) - report its position. Never invent a canal.

## How it works / what to tune
- Tooth = Tooth/RCF/Filling/Pulp pixels (Crown class left out - it misfires on soft tissue).
- Cross-sections every `STEP` px. Visible canal = Pulp/RCF mask run. Hidden candidate = dark valley in the
  intensity profile inside the root (ignoring `MARGIN` of each wall: PDL space is dark too), not near a visible
  canal, after averaging profiles over `ALONG` px of root length (kills bone texture); depth >= `PROM` of the
  tooth intensity range. A hidden track must span `HIDDEN_LEN` of the tooth at 1.5x depth.
- Detections link into tracks (`JUMP`, `GAP`); visible pieces of one canal are rejoined; short tracks dropped.
- Roots = separate pieces of the tooth outline at 45-85% of the length; each canal belongs to the root it runs
  through there. Per root: count per level compressed (runs < 8% ignored) -> configuration like `1-2-1` ->
  Vertucci (I 1, II 2-1, III 1-2-1, IV 2, V 1-2, VI 2-1-2, VII 1-2-1-2, VIII 3, IX 1-3); others: report the code.
  A root with no canal is flagged (missed canal, or a neighbour inside the box).
- Working length estimate = crown tip -> orifice + canal length - 0.5 mm.
- Mesial/distal-shifted view with 2 canals: SLOB - the canal that moves with the tube shift is lingual/palatal.

## Every root has a canal (root completion + full-length tracing)
Anatomy rule: every root contains at least one canal. The script enforces it: a root left with no canal is
traced ON ITS OWN ("root-completion" in the canal's methods) - an anchored minimal path from the pulp-chamber
floor to that root's apex through the combined canal probability (pulp mask = certain, walls excluded), then a
second path kept out of the first one's corridor (two-canal roots). Main path: >= 2 methods support it and mean
probability >= 0.3; second path: >= 1 method and >= 50% of the main path's probability. These canals carry low
confidence on purpose - confirm them on the overlay / an angled view.
Your job when the result shows:
- a root with no canal (notes say so): read the per-method maps for that root (/case/maps, layers), try
  `--methods all --enhance tvclahe`, and if still empty write a per-root search in /case/trace.py (local CLAHE on
  that root, CANAL_MM 0.2-0.4, MARGIN 0.12) - a canal-free root is almost always a missed canal, not anatomy.
- a canal shorter than its root (length_ratio < 0.6, or it starts below the orifice / stops above the apex):
  extend it. In a copy of the script run a minimal path (skimage.graph.route_through_array on the ridge or
  probability map) from the canal's coronal end to the pulp-chamber floor and from its apical end to the
  apex, limited to that root, and keep the extension only where the probability stays >= 0.5. Report the
  extended length separately from the traced one.
- two canals in one root (e.g. mesial root of a lower molar): check whether they join (Vertucci II / V) by
  following both to the apex; report the level where they merge or split.

## When to adapt (copy to /case/trace.py and edit, never edit /skills)
- Wrong tooth / neighbour inside the box: check `tooth_length_mm` and the overlay; shrink the box in a copy.
- Apex picked at the crown end: check `axis` against the overlay; flip `d`.
- Root count off (fused molar roots, furcation high): change the 45-85% band or the 0.12 width threshold.
- Too many hidden candidates: raise `PROM` or `MARGIN`; prior says more canals: lower `PROM`/`HIDDEN_LEN`.
- Root canal filling present: the RCF class is the canal; hidden search matters most on untreated teeth.

## Overlays and probability
Every run writes `layers/<name>.png`: RGBA overlays in ORIGINAL X-ray pixels (inferno colour, alpha = value,
transparent outside the tooth), placed at `bbox`. Per method p = sigmoid(4 x (M / thr - 1)) with the method's own
detection threshold (p = 0.5 where it starts detecting; gmm/kmeans: posterior / membership, 0 when gated);
`probability` = mean of the map methods run, root interior only. Each canal and rejected candidate gets
`prob_trace` (~40 [x, y, p]) and its mean `probability`. High P along a tooth wall or interproximal contact is
real darkness, not a canal - consensus, not P alone, decides what is a canal.

## Result schema
Per root: `roots[{root, name (mesial/distal/MB/DB/P by FDI side, standard mounting assumed), configuration,
vertucci_type, form (single / separate / bifurcated in coronal|middle|apical third), curvature (slight <10 deg,
moderate 10-30, high >30), max_schneider_deg, shape (conical / tapered / blunt from width at 90% vs 50% of the root),
taper_ratio, dilaceration {deg, at_mm} | null, canals[]}]`. Per canal: `confidence_pct` (0-100) and
`confidence_basis` - a confidence score, NOT validated accuracy: visible = 95 x (0.7 segmentation support + 0.3
continuity); hidden = 0.4 family agreement (of 3) + 0.4 probability + 0.2 continuity, max 85. A hidden track whose
median gap to a visible canal is < 1.5 canal widths is that canal's edge and is rejected.
Per canal also: `length_ratio` (canal / root length, orifice->apex), `width_ratio` and `width_ratio_apical`
(canal mask width / root width; None for hidden canals), `narrow` (< 0.08: possible calcification).
Tooth: `canal_count_probability {distribution {n: %}, most_likely, prior {n: %}, basis}` = literature prevalence
for the tooth type (COUNT_PRIORS) x evidence (visible near-certain, hidden candidates Poisson-binomial on their
confidence, each undetected extra canal x MISS 0.35). An estimate, not a measured accuracy.

`fdi, tooth, prior_multi_canal, prior_min_canals, root_count, canal_count, configuration, vertucci_type (single
root only), roots[{root, configuration, vertucci_type, canals[ids]}], projection, mm_per_px, tooth_length_px/mm,
axis{crown_xy, apex_xy}, canals[{id, root, kind visible|hidden, confidence, length_px, length_mm,
working_length_est_mm, schneider_deg, methods[], centreline[[x,y]...], prob_trace[[x,y,p]...], probability}],
fast_breaks[{kind, xy, from_orifice_mm}],
hidden_search{methods_run, min_agree, enhance, prom, hidden_len, candidates, accepted,
rejected[{methods, length_mm, from_orifice_mm, mean_strength, centreline, prob_trace, probability}]},
images[{name, file "maps/<name>.png", caption}] (straightened root),
layers[{name, file "layers/<name>.png", caption, bbox [x0,y0,x1,y1]}] (RGBA, original X-ray coords, probability first),
findings{root_canal_filling, filling, crown, apical_periodontitis, apical_lesion_mm2}, notes[]`
