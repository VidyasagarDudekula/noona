"""On PYTHONPATH only for jobs started with noona run --eyetest, --insights or --receipts (NOONA_LOOK says which). Hands over to the user's
own sitecustomize, if any, and sets up at the moment the program itself imports the library. Other programs are left alone."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def torch_is_there(torch):
    import noona_budget
    noona_budget.remember_limits(torch)
    if "eyetest" in WANTED:
        import noona_eyetest
        noona_eyetest.install(torch)


def insights(generation):
    import torch
    import noona_insights
    noona_insights.install(torch, generation)


def receipts(runner):
    import noona_receipts
    noona_receipts.install(runner)


class After:
    """Finds the watched modules the ordinary way and adds one step after their import."""
    def __init__(self, steps):
        self.steps, self.searching = steps, False

    def find_spec(self, name, path=None, target=None):
        if self.searching or name not in self.steps:
            return None
        self.searching = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.searching = False
        if spec is None or spec.loader is None:
            return spec
        run, step = spec.loader.exec_module, self.steps.pop(name)

        def exec_module(module):
            run(module)
            try:
                step(module)
            except Exception as exc:  # never the reason why a job fails
                print(f"[noona] {step.__name__} not possible here: {type(exc).__name__}: {exc}", file=sys.stderr)
        spec.loader.exec_module = exec_module
        return spec


WANTED = os.environ.get("NOONA_LOOK", "eyetest").split(",")
steps = {}
if "eyetest" in WANTED or "insights" in WANTED:
    steps["torch"] = torch_is_there
if "insights" in WANTED:
    steps["transformers.generation.utils"] = insights
if "receipts" in WANTED:
    steps["vllm.v1.worker.gpu_model_runner"] = receipts
sys.meta_path.insert(0, After(steps))
for folder in [p for p in sys.path if os.path.abspath(p or ".") != HERE]:
    if os.path.isfile(os.path.join(folder, "sitecustomize.py")):
        spec = importlib.util.spec_from_file_location("sitecustomize", os.path.join(folder, "sitecustomize.py"))
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        break
