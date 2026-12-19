---
name: dental-radiology
description: Interpret a periapical dental radiograph systematically, describe visible findings and distinguish uncertain radiographic observations from clinical diagnoses.
---

# Dental radiology

Use this skill when reviewing a dental radiograph or explaining an image finding to the clinician. The goal is to identify all visible or plausible canal paths, trace supported paths accurately, and assess the selected tooth mask. The agent works with a single two-dimensional periapical view and model-generated overlays. Treat both as evidence with limitations.

1. Review image coverage and quality. Note a cropped apex, overlap, distortion, artifacts from restorations, poor contrast, or other limitations that affect the particular finding.
2. Inspect the selected tooth and adjacent visible structures. Describe restorations and previous treatment, crown and root outlines, pulp space, periodontal ligament space, lamina dura, and surrounding bone where visible. Use the original film alongside the overlay.
   Compare the tooth boundary to the film at each root and crown. Look for omitted tooth, leakage into adjacent anatomy, and cropped apices. Tooth-mask changes must preserve existing pulp labels and pass the staged retrace checks.
3. Describe a suspected radiolucency or other abnormality by location, extent, border, appearance and relationship to the root and adjacent anatomy. If its boundary or relationship is unclear, say so. A segmentation label is a proposal, not a confirmed finding.
4. Consider overlap, normal anatomy, artifacts and non-endodontic causes when appropriate. An intact visible periodontal ligament or lamina dura can inform the differential but does not independently establish a diagnosis. An apparently normal radiograph cannot exclude disease.
5. Separate image observations from clinical interpretation. Pulp status and the cause of an apical radiolucency require clinical history, examination and appropriate pulp testing. Do not infer a cyst, abscess, fracture or pulp vitality from this image alone.
6. When a clinically significant question remains unresolved, describe what a further view or clinician-selected imaging might clarify. The clinician must justify any additional exposure and decide whether limited-field CBCT is appropriate.

Use `periapical-reading` for tooth and canal anatomy and `apical-radiograph` for root-tip and periapical assessment. Do not turn a probability, confidence score or automated marker into a diagnosis.

## References

- [AAE, describing pathology and radiographic findings](https://www.aae.org/specialty/a-concise-guide-to-pathology-within-endodontics/)
- [AAE, differential diagnosis of periapical radiolucencies](https://www.aae.org/specialty/save-a-tooth-maybe-save-a-life/)
- [ESE position statement on use of CBCT in endodontics](https://endospe-paris.fr/wp-content/uploads/2024/10/ESE-2019-CBCT-en-Endodontie.pdf)
