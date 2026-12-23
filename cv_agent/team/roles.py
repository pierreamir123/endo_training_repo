"""Which skills each role of the agent team reads (plan/01-architecture.md, plan/07-literature-and-skills.md)."""
import os
import re

from paths import SKILLS

INLINE = 6000  # characters
ROLE_SKILLS = {
    "engineer": ["cv-engineer", "canal-trace", "trace-lab", "trace-edit", "root-measurement"],
    "endodontist": ["endo-critique", "two-canals", "apical-radiograph", "periapical-reading"],
    "anatomy": ["root-anatomy", "root-measurement", "dental-radiology", "periapical-reading"],
}


def skill_block(role):
    """a role's skills as prompt text: each file read costs a model turn, so only the long ones stay files"""
    full, files = [], []
    for name in ROLE_SKILLS[role]:
        with open(os.path.join(SKILLS, name, "SKILL.md"), encoding="utf-8") as f:
            text = f.read()
        path = f"/skills/{name}/SKILL.md"
        if len(text) <= INLINE:
            full.append(f"## Skill {name} ({path})\n\n" + re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S).strip())
        else:
            found = re.search(r"^description:\s*(.+)$", text, re.M)
            files.append(f"- {path}: {found[1] if found else name}")
    if files:
        full.append("Longer skills, read the file only when you need it:\n" + "\n".join(files))
    return "Your skills. The text below is complete: do not open these files again.\n\n" + "\n\n".join(full)
