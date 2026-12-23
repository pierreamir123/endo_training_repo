---
name: trace-edit
description: How to correct a canal trace with the review tools (look, evidence, accept_candidate, move_point, extend_trace, trim_trace, set_trace, delete_trace). Read before the first edit.
---

# trace-edit

Pick the smallest tool that fixes the problem; code refuses anything the image does not support.

| Problem | Tool |
|---|---|
| Hidden canal suspected but no candidate shows it | write code (skill `trace-lab`): filters sato / frangi / meijering / tophat / lcr / gabor, stack with mean or min (all must agree); `lab.save`, `lab_candidates()`, then `accept_candidate("L1")`. Try 2-3 stacks and say which agreed |
| A yellow candidate (R1, R2 ...) is a real canal | `accept_candidate` (first choice: its coordinates come from the tracer) |
| One waypoint of a good trace is off | `move_point` (index from the list in the last answer, 0 = orifice) |
| Trace stops short of the apex / orifice | `extend_trace` to the point it should reach |
| Trace runs past the apex or into bone | `trim_trace` (px to cut) |
| Trace follows the wrong line or is missing | `set_trace`: 4-8 waypoints on ONE canal, close together |
| Trace sits on the root wall or copies another | `delete_trace` (only your own lines or provable mistakes) |
| Tooth outline is wrong | The host checked the outline before you started: say so in your report for the dentist |

## Rules
- Read coordinates from the grid on `look`, not from memory. Zoom with `box=[x0,y0,x1,y1]` before editing a small root.
- A refusal says why and where (red turn points on a zigzag). Change the points or the tool. NEVER resend the same call:
  it is refused as a repeat, and 3 refusals in a row close that canal for the round.
- After an edit, `look` again before the next one on that canal. One edit per problem.
- Calls in one reply run in parallel: look at several roots at once (4 at most), edit different canals together, never
  send two edits to the same canal in one reply.
- A redraw may move up to 60 px from the current line when it shows clearly more dark line, otherwise 30 px. Further away
  is a different canal: use a new id.
- Anything you cannot fix: leave the tracer's trace and say so in your report for the dentist.
- Refused edits use up your turns too. Plan one look per root (together), fix, look again, then submit; the answers tell you how many are left.
