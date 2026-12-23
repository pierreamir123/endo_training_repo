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
Dental facts the code and wording depend on: canal classification systems, what is visible on a periapical X-ray, angle rules, premolar anatomy, and dose. Each claim is marked as checked in a source abstract, assumption, or textbook knowledge not verified in this session. Written 2026-11-22.

# Dental Background

## Canal classification (store the shape, not only a type number)
The shape is the number of canals at orifice, middle and apex, written coronal to apical. Source: classification reviews at https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7910041/ and https://pubmed.ncbi.nlm.nih.gov/27578418/ (from source snippets, as of 2026-11).

| Shape | Vertucci | Weine (common use) | Meaning |
|---|---|---|---|
| 1 | I | I | One canal, orifice to apex |
| 2-1 | II | II | Two canals join before the apex |
| 1-2-1 | III | n/a | One, splits, rejoins |
| 2 | IV | III | Two separate canals throughout |
| 1-2 | V | IV | One canal splits near the apex |
| 2-1-2 | VI | n/a | Two, join, split again |
| 1-2-1-2 | VII | n/a | Complex |
| 3 | VIII | n/a | Three separate canals |

**"Type 3" is ambiguous** (Vertucci: 1-2-1; Weine: two separate canals). The annotation files do not say which system was used, so their type labels stay unverified. Ahmed et al. (2017) replaced type numbers with a canal-count notation for exactly this reason.

## What can be seen on a periapical X-ray
- The pulp space appears as a dark band inside the root. Two overlapping canals can look like one.
- **Warning signs** (textbook endodontic teaching, not verified in this session): the canal space seems to vanish or narrow suddenly mid-root ("fast break", suggesting a split); the canal sits off-centre in the root; an extra outline line parallel to the root edge.
- Canals separated in the buccal-lingual direction are the hard case. A horizontal tube shift changes how they overlap.

## Angle and shift rule
- Parallax (SLOB: same lingual, opposite buccal) uses two angled views to order structures buccolingually (from a search result; the page was not opened).
- Mesial shifts of about 20 to 40 degrees separated superimposed canals in upper premolars in published work; a 2025 CBCT study on maxillary first premolars suggested near 40 degrees ( https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12025657/ , from source snippet). The 20-30 degree figures came from a Heliyon study whose URL was not retrieved.
- A head-to-head sensitivity for a 20 degree shift versus CBCT was **not found**.

## Premolar anatomy (Egyptian populations, CBCT; figures differ between studies)
- Mandibular first premolars: one canal in 84.6% and Vertucci I 62.4% / V 27.1% in one study; second premolars 97.9% one canal and Vertucci I 96.2% (https://journals.ekb.eg/article_253222.html).
- A southern Egyptian study: 85.7% single-rooted first premolars, 14.7% two-rooted (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11415450/).
- Upper first premolars usually have two canals (textbook knowledge, not verified here), so they are useful bench-study teeth.
- Lower second molars: 12.8% C-shaped in one Egyptian study (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10105946/); another reported 28.83%, so treat any single figure with caution.

## Dose (as of 2026-11, from source snippets)
- Intraoral X-ray: typically 1-8 microSv (https://iaea.org/resources/rpop/health-professionals/dentistry/radiation-doses).
- A pooled review put mean intraoral dose near 1.32 microSv and CBCT near 121 microSv (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8767401/); small-field CBCT ranged widely.
- AAE/AAOMR: CBCT should be selective, small field preferred (https://newsroom.aae.org/press-releases/aae-and-aaomr-release-joint-position-statement-on-the-use-of-cbct-in-endodontics/). The full 2025 text was not read.

```mermaid
flowchart TD
  R["Root"] --> S1["1: one canal"]
  R --> S2["2: two separate canals"]
  R --> S3["3: three canals"]
  R --> S21["2-1: two join before apex"]
  R --> S121["1-2-1: split and rejoin"]
  R --> S12["1-2: one splits near apex"]
  R --> S212["2-1-2: two, join, split"]
```
