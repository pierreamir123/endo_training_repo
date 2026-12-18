---
date: 2026-11-22
updated: 2026-11-22
type: concept
tags: [concept, dataset, dental]
related-projects: ["[[ENDO X-ray AI]]"]
confidence: high
ai-first: true
---

## For future agent
Reference for the PRAD dataset (Periapical Radiograph Analysis Dataset) as stored locally for [[ENDO X-ray AI]]. Counts were computed 2026-11-22 from `label_counts.csv` and `splits.txt`. Source named by the project: https://github.com/nkicsl/PRAD

<!-- @generated:start -->
# PRAD dataset

5000 periapical X-rays (close-ups of 2-4 teeth, not panoramic) with palette-indexed PNG masks. Read masks with PIL and `np.array`, never as RGB. Names pair 1:1 by stem `A-B-C`, where A is the patient id; there are 2572 patients. About 64% are 1200x1600 and 36% are 1600x1200 (from `CLAUDE.md`).

| Id | Class | Images | Train / val / test | Pixel % | Trained by default |
|---|---|---|---|---|---|
| 1 | Tooth | 4996 | 3996 / 500 / 500 | 43.977 | yes |
| 2 | Alveolar Bone | 4997 | 3997 / 500 / 500 | 33.372 | yes |
| 3 | Root Canal Filling | 1943 | 1553 / 195 / 195 | 1.025 | yes |
| 4 | Denture Crown | 577 | 461 / 58 / 58 | 1.311 | no |
| 5 | Implant | 20 | 15 / 3 / 2 | 0.042 | no |
| 6 | Dental Fillings | 1748 | 1399 / 174 / 175 | 1.040 | yes |
| 7 | Pulp | 4640 | 3718 / 461 / 461 | 2.466 | yes |
| 8 | Orthodontic Devices | 39 | 31 / 4 / 4 | 0.033 | no |
| 9 | Apical Periodontitis | 670 | 536 / 67 / 67 | 0.322 | no |

Background (0) is 16.4% of pixels. By default the kept classes are renumbered 1-5 in the order Tooth, Alveolar Bone, Root Canal Filling, Dental Fillings, Pulp.

## Current split (as of 2026-11-22)
| Split | Images | Patients |
|---|---|---|
| train | 3998 | 2321 |
| val | 501 | 124 |
| test | 501 | 127 |

No patient appears in more than one split (checked). How it was made: [[Architecture - Key decisions]]. Model trained on it: [[PRNet]].
<!-- @generated:end -->
