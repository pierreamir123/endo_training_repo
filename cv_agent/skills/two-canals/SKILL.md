---
name: two-canals
description: Deciding whether one wide dark band in a root is two canals pressed together or a single oval canal - signs, mimics, how to use check_two_canals / judge_two_canals, and what to tell the dentist. Read when a canal is marked possible_two_canals.
---

# two-canals

A periapical film flattens buccal and lingual into one plane, so two canals in one root can project almost on top of
each other and look like one. Sources: `references/sources.md`. Not clinically validated.

## What to do
1. `check_two_canals(canal_id)`. You get the wide stretch twice: left as it is, right with the two darkest lines in it.
2. **Judge from the LEFT picture.** Code always finds two lines in any band, so the drawn lines are not evidence.
3. `judge_two_canals(canal_id, verdict, reason)`. The reason says what you saw, in one or two sentences.

## Verdict
| You see on the plain picture | Verdict |
|---|---|
| Two darker lines with a lighter strip between them, over a long stretch, roughly parallel | `two` |
| Two lines that come together toward the apex, or appear where one canal suddenly fades | `two` (say "may join" or "may split") |
| One even dark band, darkest in its middle, tapering smoothly to the apex | `one` |
| A wide band whose inner strip comes and goes, or only shows after enhancement | `unsure` |
| One of the "lines" follows the root's outer edge or continues into the outline of another root | `one` (ligament line or root overlap) |
| Crown, filling material or heavy noise over the stretch | `unsure` |

When in doubt between `two` and `unsure`, say `unsure`. A missed canal and an invented canal both mislead the dentist.

## How likely, by root
- Mesial root of a lower molar: two canals is the normal expectation, and they often join before the apex.
- Distal root of a lower molar, lower first premolar: one or two; a single wide oval canal is a real possibility.
- Lower second premolar: usually one. Ask for stronger evidence.
- Mesiobuccal root of an upper molar: a second canal is common and often invisible on film.
- Tooth number unknown: do not use anatomy to push the verdict either way.

## Looks like two, may not be
- **Oval or ribbon-shaped single canal**: wide on film because it is wide buccolingually.
- **Two canals joined by an isthmus**: two canals, with tissue between them. Common in lower molar mesial roots.
- **C-shaped system**: fused roots, can show as two lines with the connecting fin invisible.
- **Two roots overlapping**: look for a second outline or a second ligament-space line crossing the root.

## What to tell the dentist
- `two` or `unsure`: suggest a second periapical film with the tube shifted about 20 degrees mesially or distally. Two
  canals separate on it; with the SLOB rule the one that moves the same way as the tube is lingual. CBCT if it is still
  unclear and would change treatment (not routinely).
- `two`: add that canals may share a foramen or exit separately, which this view does not settle.
- Never state a second canal as found. Write "probably two canals in <canal id>, confirm with an angled film".
