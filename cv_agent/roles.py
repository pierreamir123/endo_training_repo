"""Which skills each role of the agent team reads (plan/01-architecture.md, plan/07-literature-and-skills.md)."""
import os
import re

SKILLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")

ROLE_SKILLS = {
    "engineer": ["cv-engineer", "canal-trace", "trace-lab", "trace-edit", "root-measurement"],
    "endodontist": ["endo-critique", "two-canals", "apical-radiograph", "periapical-reading"],
    "anatomy": ["root-anatomy", "root-measurement", "dental-radiology", "periapical-reading"],
}


def skill_block(role):
    """the prompt part that lists a role's skills; the agent reads the file when it needs it"""
    lines = ["Your skills (read the file before you do that kind of work):"]
    for name in ROLE_SKILLS[role]:
        with open(os.path.join(SKILLS, name, "SKILL.md"), encoding="utf-8") as f:
            found = re.search(r"^description:\s*(.+)$", f.read(), re.M)
        lines.append(f"- /skills/{name}/SKILL.md: {found[1] if found else name}")
    return "\n".join(lines)
