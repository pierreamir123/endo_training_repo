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
Risks, unverified items and questions for the dentist about the Endo agent, as of 2026-11-22. Licences and Egyptian regulation were not verified and need an expert.

# Risks and Open Questions

## Risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Canal method over-reads texture (raw+median agreed on 18% of bone-only strips without the pulp gate) | High | High | Pulp gate, median agreement, never say "no hidden canal" |
| No labelled premolars | Certain | High | Bench study; start on molars |
| Foreshortening and magnification make lengths wrong | Medium | Medium | Report as estimate with range; apex locator |
| PRNet below published quality (0.525 vs about 0.84 reported) | High | Medium | Training plan, cleaning, classical CV |
| PRAD and PRNet licences unverified | Unknown | High | Read repository licence before clinic use |
| Egyptian device and health-data rules (EDA covers software; Law 151/2020) | Medium | High | Local regulatory advice (https://www.trade.gov/market-intelligence/egypt-registration-medical-devices) |
| Gemini used with patient data | Low | High | Code guard, no key in clinic image |
| Patient names in files | High | High | De-identify first, git-ignore, no names in notes |
| Container only tested with Caddy's local CA and a throwaway login | Medium | Medium | Real certificate, strong password and volume backup before any clinic use |

## Questions for the dentist
1. Which classification system do your annotation types use (Vertucci or Weine)?
2. What does canal_number = 1 mean in the annotation files?
3. How many extracted premolars can be collected, and who approves ethics?
4. What X-ray angles are used today, and is the angle recorded?
5. Is a paralleling holder with an angle dial acceptable?

```mermaid
quadrantChart
  title Risk map
  x-axis Low likelihood --> High likelihood
  y-axis Low impact --> High impact
  quadrant-1 Act now
  quadrant-2 Watch
  quadrant-3 Accept
  quadrant-4 Fix soon
  Canal over-reading: [0.85, 0.85]
  No premolar labels: [0.95, 0.8]
  Length error: [0.5, 0.5]
  Segmentation quality: [0.8, 0.55]
  Licences: [0.4, 0.8]
  Regulation: [0.5, 0.85]
  Gemini misuse: [0.15, 0.85]
  Patient names: [0.8, 0.9]
```

Related: [[Known issues and doc drift]].
