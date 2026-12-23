"""Offline completeness checks shared by exploration and final planning."""
import re

EXHAUSTED = "Exploration limit reached without a final report."
VERDICT = re.compile(r"\b(kept|changed|uncertain|rejected|extended|retained|unchanged|adjusted)\b", re.I)
EVIDENCE = re.compile(r"\b(support|outline|gap|pixels?|px|contrast|evidence|ridge|margin|boundary)\b", re.I)


def findings(text, canals):
    """Keep the evidence line for each current canal. A mention alone is insufficient."""
    if len(text.strip()) < 45 or EXHAUSTED in text or "model call limits exceeded" in text.lower():
        return {}
    current = {c["id"] for c in canals}
    result = {}
    for line in text.splitlines():
        line = line.strip()[:1000]
        match = re.match(r"^[\s*#>_\-•|]*(C\d+)\b", line)
        if match and match[1] in current and VERDICT.search(line) and EVIDENCE.search(line):
            result[match[1]] = line
    return result


def plan_blocker(review, reports):
    """Reports are keyed by tool call ID so replay cannot inflate the job count."""
    canals = review.result["canals"]
    if review.pending_mask or review.mask_open or not canals:
        return "Outline review or tracing incomplete. Verify the measurements before planning."
    if review.need_delegate:
        coverage = [findings(text, canals) for text in reports.values()]
        missing = [c["id"] for c in canals if not any(c["id"] in job for job in coverage)]
        if missing:
            return "Required engineering checks incomplete for " + ", ".join(missing) + "."
        needed = min(2, len(review.result["roots"]))
        if min(sum(bool(job) for job in coverage), review.delegated) < needed:
            return "Required engineering checks incomplete. Review these traces manually."
    if any(c.get("paired") and not c["paired"].get("verdict") for c in canals):
        return "Paired-canal check still open. A reviewed plan cannot be submitted."
    return None
