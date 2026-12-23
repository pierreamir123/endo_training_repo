"""Where the code lives (plan/03-folder-structure.md): every module imports from its package."""
import importlib
import os
import sys
import unittest

CV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CV)

PACKAGES = {
    "app": "sessions report feedback",
    "team": "agent team roles workspace run_budget orchestrator agent_tools llm model_output classify sandbox",
    "tracing": "review review_checks states",
    "masks": "segment refine denpar fuse sam medsam mask_review mask_code mask_evidence mask_flood mask_search",
    "metrics": "measure export plan",
}


class LayoutTest(unittest.TestCase):
    def test_every_module_imports_from_its_package(self):
        for package, names in PACKAGES.items():
            for name in names.split():
                importlib.import_module(f"{package}.{name}")

    def test_only_entry_points_at_the_top(self):
        self.assertEqual(sorted(f for f in os.listdir(CV) if f.endswith(".py")), ["paths.py", "server.py"])

    def test_paths_exist(self):
        import paths
        for p in (paths.SKILLS, paths.MEMORY, paths.REPO, os.path.join(paths.CV, "team", "Dockerfile.sandbox")):
            self.assertTrue(os.path.exists(p), p)


if __name__ == "__main__":
    unittest.main()
