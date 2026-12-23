---
date: 2026-11-22
updated: 2026-11-22
type: plan
status: draft
tags: [plan, endo-agent]
project: "[[ENDO X-ray AI]]"
confidence: high
ai-first: true
---

## For future agent
What the 46 unique X-rays and 44 annotation records in the received zip actually contain, checked 2026-11-22, and what must be fixed before any label is trusted. Counts only: no patient identifiers are written here.

# Data Audit (checked in repo, 2026-11-22)

## Contents of the zip
- 132 image files extracted: 44 DICOM plus 88 NumPy arrays. After removing exact pixel duplicates there are **46 unique images**, all 12-bit, 1200x1600 or 1200x1650 (one 1650x1200), from one sensor type.
- 44 annotation records (pickle files) refer to 35 unique images from 28 patient ids.
- Two annotator programs (.exe) are in the zip. They were **not opened or run**.
- DICOM pixel spacing is 0.02 mm. Tube angle, kVp and distance are not recorded.

## Findings
| Finding | Effect |
|---|---|
| The X-rays are not unlabeled: records hold canal number, canal type, ROI and shift | Use them only after the checks below |
| 34 of 44 records use the same image as scan 1 and scan 2 | Only 10 records (5 distinct pairs, counts 3 or 4) are real mesial + distal pairs |
| All 26 records with canal_number = 1 are among those 34 | Probably defaults, since lower molars normally have 3-4 canals (unverified) |
| 2 of 35 images have conflicting labels; only 7 records carry a canal type | Dentist re-reads all labels |
| The annotator saved 0.1 mm/pixel but DICOM says 0.02 | Its lengths are 5x too long (median ROI 23.6 mm at 0.02 versus 117.8 mm at 0.1) |
| "Type 3" is ambiguous between classification systems | Store the shape sequence ([[02 Dental Background]]) |
| DICOM tags, pickles and folder names contain patient names | De-identify before anything else; refer to cases as case_NN |
| All labelled teeth are lower first or second molars | **Zero labelled premolars** |

## Fix list
1. De-identify and store only whitelisted fields ([[06 Agent Design]], WP3).
2. Import annotations with a blocking unpickler into JSON, correct spacing, mark every record `verified: false` and add flags.
3. Dentist re-reads every label; the re-read list uses annotation record ids from `endo_data/annotations.json` (mapping to case_NN needs pixel matching and is deferred).
4. Premolar labels must come from extracted teeth or outcome logs ([[08 Validation and Bench Study]]).

```mermaid
flowchart LR
  Z["Zip (private)"] --> I["Safe import tool"]
  I --> J["annotations.json: no names, spacing 0.02"]
  Z --> X["DICOM reader with whitelist"]
  X --> C["Case folder: image16, view8, meta.json"]
  J --> RL["Dentist re-read list"]
  C --> S["Segmentation and analysis"]
```

Related: [[Known issues and doc drift]], [[Training runs]].
