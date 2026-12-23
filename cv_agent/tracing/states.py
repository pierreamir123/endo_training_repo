"""Where each root stands and who may hand in next (plan/02-workflow.md). Code, not the model, enforces the order."""

MAX_ROUNDS = 3
MASK_STATES = ("mask", "mask_check")


class Board:
    def __init__(self, roots, outline=True):
        """outline=False: the tooth outline is taken as it is and every root starts at the trace phase"""
        self.roots, self.outline = list(roots), outline
        self.state = {r: "mask" if outline else "engineer" for r in self.roots}
        self.rounds = {(r, phase): 0 for r in self.roots for phase in ("mask", "trace")}
        self.canals = {}  # canal id -> {root, status, why}
        self.redo = {r: set() for r in self.roots}
        self.stuck = set()  # canals whose redo was refused until editing closed: flagged, never sent back again
        self.notes = {r: "" for r in self.roots}  # last mask problem

    def _turn(self, root, want, who):
        if root not in self.state:
            return f"Rejected: no root {root}."
        if self.state[root] != want:
            return f"Rejected: {who} is out of turn, root {root} is at '{self.state[root]}'."
        return None

    def record_mask(self, root):
        bad = self._turn(root, "mask", "record_mask")
        if bad:
            return bad
        self.state[root] = "mask_check"
        return "Mask handed in."

    def record_mask_review(self, root, action, problem=""):
        bad = self._turn(root, "mask_check", "record_mask_review")
        if bad:
            return bad
        self.rounds[root, "mask"] += 1
        redo = action == "redo" and self.rounds[root, "mask"] < MAX_ROUNDS
        self.notes[root] = problem if action == "redo" else ""
        self.state[root] = "mask" if redo else "engineer"
        return f"Root {root}: {'redo the outline' if redo else 'outline done, trace now'}."

    def record_report(self, root, reports, closed=()):
        """reports [(canal id, verdict, evidence)]; closed = canals no edit could change in this round"""
        bad = self._turn(root, "engineer", "record_report")
        if bad:
            return bad
        for cid, _, evidence in reports:
            self.canals.setdefault(cid, {"root": root, "status": "unreviewed", "why": evidence})
        if self.rounds[root, "trace"]:
            self.stuck |= self.redo[root] & set(closed)
            if self.redo[root] and self.redo[root] <= self.stuck:  # nothing changed, so there is nothing new to critique
                self.redo[root] = set()
                self.state[root] = "anatomy"
                return "Report handed in. No redo was possible, so the canals stay flagged for the dentist."
        self.state[root] = "endo"
        return "Report handed in."

    def _judge(self, root, judgements, passed):
        """judgements [(canal id, accept | redo, problem)]; one round counts both reviewers' redos"""
        redo = {cid: problem for cid, action, problem in judgements if action == "redo"}
        for cid, action, problem in judgements:
            c = self.canals.setdefault(cid, {"root": root, "status": "unreviewed", "why": ""})
            if action == "redo":
                c.update(status="flagged", why=problem)
            elif passed == "done" and c["status"] != "flagged":
                c.update(status="reviewed", why="")
        redo = {cid: problem for cid, problem in redo.items() if cid not in self.stuck}
        if redo:
            self.rounds[root, "trace"] += 1
        again = redo and self.rounds[root, "trace"] < MAX_ROUNDS
        if again:
            self.redo[root] = set(redo)
            self.state[root] = "engineer"
            return f"Root {root}: redo {', '.join(sorted(redo))}."
        self.redo[root] = set()
        self.state[root] = passed
        return f"Root {root}: {passed}."

    def record_review(self, root, judgements):
        return self._turn(root, "endo", "record_review") or self._judge(root, judgements, "anatomy")

    def record_anatomy(self, root, judgements):
        bad = self._turn(root, "anatomy", "record_anatomy")
        if bad:
            return bad
        for cid, action, _ in judgements:  # an anatomy accept clears an earlier redo that was since redrawn
            if action == "accept" and cid not in self.stuck and self.canals.get(cid, {}).get("status") == "flagged" \
                    and self.rounds[root, "trace"] < MAX_ROUNDS:
                self.canals[cid]["status"] = "unreviewed"
        return self._judge(root, judgements, "done")

    def refuse(self, tool, cid=None, root=None, acting=None):
        """why this edit may not happen now, or None. tool: mask | extend_root | set | acc | del | move | ext | trim"""
        mask_tool = tool in ("mask", "extend_root")
        masking = [r for r in self.roots if self.state[r] in MASK_STATES]
        if mask_tool:
            return None if any(self.state[r] == "mask" for r in self.roots) else "Rejected: the outline phase is over."
        if masking:
            return f"Rejected: root {masking[0]} outline is not settled; canals are traced after that."
        root = self.canals.get(cid, {}).get("root", root)
        if acting is not None and root is not None and root != acting:
            return f"Rejected: {cid} belongs to root {root}, you work on root {acting}."
        if root in self.state:
            if self.state[root] != "engineer":
                return f"Rejected: root {root} is at '{self.state[root]}', not with the engineer."
            if self.rounds[root, "trace"] and cid in self.canals and cid not in self.redo[root]:  # a new canal may be added
                return f"Rejected: only {', '.join(sorted(self.redo[root]))} may be redrawn in this round."
        return None

    def is_redo(self, cid):
        return any(cid in s for s in self.redo.values())

    def done_blocker(self):
        open_ = [f"root {r} at '{self.state[r]}'" for r in self.roots if self.state[r] != "done"]
        return "; ".join(open_) or None

    def status(self):
        """{canal id: (reviewed | flagged | unreviewed, why)} for export.write"""
        return {cid: (c["status"], "" if c["status"] == "reviewed" else c["why"]) for cid, c in self.canals.items()}
