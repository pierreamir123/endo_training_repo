# Iterative review of dental root masks

## What happened in the one-minute run

The local event log for the run ending in cb744e8e39e2 records a standard trace at 8.7 seconds and the first model request at 12.0 seconds. Flood fill stopped 23.3 pixels short on one root and reached the estimated tip on the other. At 23.0 seconds the first program returned SyntaxError. Its saved text began with an unclosed Markdown fence and ended mid-function. The log does not establish which upstream limit truncated it.

At 29.9 seconds a second program produced a candidate for only the second root. The reviewer later selected that 26-pixel proposal. Review of the first root included a close-up, a rejected extension and a new comparison. At 45.3 seconds the unresolved mask sent the agent to read-only canal inspection. At 60.2 seconds it saved a verification checklist. The run ended at 60.7 seconds. The old two-program ceiling and the absence of a return path from review to code explain the early finish. A five-minute limit is a ceiling, not a target.

## Evidence and design choices

| Research | What transfers to this workflow | Limits |
| --- | --- | --- |
| [MedRAX, ICML 2025](https://proceedings.mlr.press/v267/fallahpour25a.html) | Let a coordinating agent inspect the outputs of specialized imaging tools. Keep the original film, flood proposal and generated proposal distinguishable. | Chest X-ray tools and benchmarks provide no estimate of dental performance. |
| [MedSAM-Agent, preprint](https://arxiv.org/abs/2602.03320) | Treat segmentation as successive actions with observable intermediate results. Record what each action contributed. | Its training procedure and evaluation do not validate our inference loop. |
| [Critical survey of self-correction](https://arxiv.org/abs/2406.01297) | Supply reliable external feedback. Syntax diagnostics, residual distance, contrast and connectedness are available without another model opinion. | These checks can identify some failures. Passing them does not establish an anatomical boundary. |
| [ScribblePrompt, ECCV 2024](https://arxiv.org/abs/2312.07381) | An explicit positive or negative mark can guide the next correction when image evidence is ambiguous. The Doctor interface is a natural place for this interaction. | This is a future experiment. The reported study involved human annotators. No ScribblePrompt weights were installed. |
| [Periapical tooth segmentation using local singularity analysis](https://pubmed.ncbi.nlm.nih.gov/24252317/) | The study combined contrast enhancement, connected regions and active contours. A boundary search driven by local gradients is a reasonable alternative after intensity growth stalls. | The study used 28 radiographs. Whole-tooth performance cannot establish small apex corrections. |
| [Root canal detection using Viterbi paths](https://www.mdpi.com/2076-3417/15/24/13142) | Evaluate path continuity as a separate task from the outside tooth boundary. A path can be reviewed while a tip remains disputed. | Canal detection does not establish the root surface. Do not use the last canal point as reference truth. |
| [Root filling length on periapical radiographs](https://pubmed.ncbi.nlm.nih.gov/39465425/) | Keep the segmented target explicit in evaluation. | The reported segmentation is of filling material. Its overlap scores do not predict untreated canal or outline accuracy. |
| [DenPAR, Scientific Data](https://www.nature.com/articles/s41597-025-05906-9) | Tooth masks and apex keypoints make this a candidate for external evaluation of outlines and localization. | First audit root matching, landmark conventions, reuse terms and overlap with training data. It is not a substitute for clinician-adjudicated canal paths. |
| [Boundary overlap metrics for medical segmentation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5817231/) | Score the local boundary separately from whole-mask overlap so a small missing tip is visible in the evaluation. | Select boundary tolerance with readers at the relevant pixel spacing. |

## Runtime behavior

For an estimated tip more than six pixels outside the mask, the programmer receives the crop and any flood proposal. Each revision receives execution or geometry feedback and, when available, an overlay of the failed addition. Only pending roots are processed. Image review can trigger a new round with the reviewer comments. A repeated proposal does not count as improvement.

Agent runs have no fixed total deadline. Code revision continues while roots gain usable candidates or their measured gaps shrink. Three consecutive attempts without progress end that round. Individual model requests and container executions still have stall protection. The optional canvas question resumes automatically after 30 seconds. Quick trace retains its own timeout.

Supported edits are retraced before publication. When other roots remain uncertain, the run records provisional findings. A proposed extension that wraps around a gap is rejected even if it touches the estimated tip.

## How to determine whether the extra cycles help

1. Freeze a patient-separated evaluation set. Include weak contrast, overlapping roots, existing restorations, short masks and correctly segmented controls. Obtain independent annotations of root margins and apex locations, and adjudicate disagreements. Record cases where the tip is genuinely unreadable.
2. Compare the original trace, flood only, the old two-program loop and the new feedback loop on identical cases under the same wall-clock cap. Keep model version and preprocessing fixed. Repeat stochastic runs. Pair results by tooth and group uncertainty estimates by patient.
3. Measure apex error against independent references, local boundary precision and recall, false extensions, added and removed area, wrong-root edits and change in canal endpoint error. Report millimeters only with calibrated spacing. Count unresolved and failed cases in the denominator.
4. Record elapsed time, model calls, code executions, parse failures, rejected edits and successful retraces. Review false acceptances separately. A smaller gap to the model's own estimate is a debugging signal, never the primary accuracy outcome.
5. Compare the saved mask and displayed layer after reload. Manually inspect changes on both difficult and already-correct controls. Only judge improvement after blinded review of the paired outputs.

## Verification so far

The local build and 15 offline tests passed. A separate Docker exercise used synthetic image data, scripted model responses and a simulated retracer. It produced an initial candidate, a failing revision and a different accepted revision. This verifies control flow only. No patient images were submitted to an outside model for this investigation. No clinical improvement or live model completion rate has been measured.
