"""Folders of cv_agent, one place."""
import os

CV = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(CV)
SKILLS, MEMORY, CASES, TRAINING, MODELS = (os.path.join(CV, d) for d in ("skills", "memory", "cases", "training_data", "models"))
WEB_DIST = os.path.join(CV, "web", "dist")
