# Literature and skills

Scoping review, not systematic. **Abstracts only**, one paper read in part. Not checked by a dentist.

| Question | Finding | Source |
|---|---|---|
| Working length from films | acceptable 74-83% vs 87-92% with apex locators | [PMC12590451](https://pmc.ncbi.nlm.nih.gov/articles/PMC12590451/) |
| Reading error | a short file is closer to the foramen than it looks, a long one further past (26 canals) | [PMID 16793467](https://pubmed.ncbi.nlm.nih.gov/16793467/) |
| Apex vs foramen | 0.1-1.2 mm | [Dent J 2025;13:581](https://www.mdpi.com/2304-6767/13/12/581) |
| Curvature | clinical view matched CBCT in that plane only | [PMC7822666](https://pmc.ncbi.nlm.nih.gov/articles/PMC7822666/) |
| Complex canal signs | visible split: sensitivity 74%, specificity 93% (lower first premolars) | [PMC6395179](https://pmc.ncbi.nlm.nih.gov/articles/PMC6395179/) |
| Angled views | 20-40° separated canals in two-rooted upper premolars | [PMC7334235](https://pmc.ncbi.nlm.nih.gov/articles/PMC7334235/) |
| Film vs micro-CT | film canal counts differed, CBCT did not | [PMC3904227](https://pmc.ncbi.nlm.nih.gov/articles/PMC3904227/) |
| MB2 | 64% upper first molar, 23% second | [PMC12826017](https://pmc.ncbi.nlm.nih.gov/articles/PMC12826017/) |
| Middle mesial | 4.2% lower first molar, 1.2% second | [PMC11093850](https://pmc.ncbi.nlm.nih.gov/articles/PMC11093850/) |
| Lower premolars | first bifurcates 28.5%, second 98% one canal | [PMC8444426](https://pmc.ncbi.nlm.nih.gov/articles/PMC8444426/) |

```mermaid
flowchart LR
  A[films less accurate than apex locator] --> R1[working length = estimate]
  B[one plane only] --> R2[curvature = in this view]
  C[split sign misses cases] --> R3[one seen is not one present]
  D[prevalence] --> R4[search harder, never add a canal]
```

## Skill text

### root-measurement
```markdown
---
name: root-measurement
description: What the measured length, working length, curvature and width of a canal on one periapical film can and cannot mean.
---
- Numbers come from the measurement tool. Never estimate or adjust one; if one looks wrong, say where the trace or mask is wrong.
- One film cannot show foreshortening or elongation.
- Working length is an estimate and must be confirmed with an apex locator.
- Curvature is only what this view shows. Under 10 slight, 10-30 moderate, over 30 high.
- Width under about 2 px or on a faint line: leave empty. No pixel size: pixels only.
```

### root-anatomy
```markdown
---
name: root-anatomy
description: Anatomical check of one root's outline, canals and numbers. Not clinically validated.
---
Check: the outline reaches the visible root tip (the tooth model often cuts tips short) and no further; each trace
stays inside its root; canal count and position fit the root.
MB2: about 64% upper first molar, 23% second. Middle mesial: about 4% lower first molar, 1% second.
Lower first premolar divides in roughly 13-29%; lower second premolar has one canal in 97-98%.
A frequency is a reason to look again, never to draw a line.
```

### endo-critique
```markdown
---
name: endo-critique
description: How to critique a traced canal and how to ask for a redo.
---
Read the plain film first. Line stops, fades or changes density: search for a division. Canal off centre: search
the empty side. A visible split is good evidence of two canals; none does not rule them out. On a mesial or distal
shifted film look for a second line, but never draw one because it is expected. Never name buccal or lingual.
A redo names the canal, the place (x, y), what is wrong and what would settle it.
```

### periapical-reading additions
An angled view may separate superimposed canals. The visible-split sign misses about a quarter of complex lower
first premolars. Add the sources above to `references/sources.md`, marked "abstract only".
