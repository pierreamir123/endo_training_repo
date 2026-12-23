"""Try the reviewer with NVIDIA's free Nemotron vision model on PUBLIC dataset X-rays only.

NVIDIA's trial terms forbid personal / health data, so patient uploads never go there: this script takes dataset
stems, not file paths, and the app itself cannot select NVIDIA. Needs NVIDIA_API_KEY in the repo-root .env.

    python cv_agent/scripts/try_nvidia.py 1-1-2 1031-1087-5213
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team import agent
from team.llm import REPO

os.environ["REVIEW_MODEL"] = "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b"

for stem in [os.path.basename(a) for a in sys.argv[1:]] or ["1-1-2"]:
    image = os.path.join(REPO, "dataset", "image", stem + ".jpg")
    mask = np.array(Image.open(os.path.join(REPO, "dataset", "label", stem + ".png")))
    d = agent.new_case(image, mask, {"tooth_mask": "tooth.npy", "fdi": None, "projection": "straight",
                                     "mm_per_px": None, "public": True})
    lab, n = ndimage.label(np.isin(mask, [1, 4, 6, 7]))  # the largest tooth
    np.save(os.path.join(d, "tooth.npy"), lab == 1 + np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1))))
    print(stem, "->", d)
    for e in agent.run_case(d):
        if e.get("title") == "warning":
            print("  warning:", e["body"])
    r = json.load(open(os.path.join(d, "result.json")))
    print("  canals:", [(c["id"], c["root"], c["confidence_pct"]) for c in r["canals"]])
    print(open(os.path.join(d, "decision.md"), encoding="utf-8").read().split("# Edits the AI made")[-1][:900])
