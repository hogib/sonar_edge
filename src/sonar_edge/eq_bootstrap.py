"""BCa scene bootstrap (review2.cmd_bootstrap) with the EQUAL-COST nested Det-S (m11_report.EQ_PER_FOLD) and
the refined Det-W added; differences of every reference against Det-S(eq). JOE reviewer, 2026-12-04.

  uv run python -m sonar_edge.eq_bootstrap   -> bench/m11/eq_bootstrap.json, merged into report.json["eq"]
"""
import json

from . import m11_report as mr
from . import review2 as r2
from .data import class_names, load_frames

mr.SEL["selected_per_fold"] = list(mr.EQ_PER_FOLD)  # pats("nested") now gives the equal-cost runs
r2.REFS["Det-W refined"] = ([f"m12_detw_ref_s{s}_cv_f{{k}}" for s in range(3)], None, None, "pred_test.json")
out = {}
r2.save = lambda name, obj: out.update(obj)
frames = load_frames()
classes = class_names(frames)
split = json.loads((mr.ROOT / "splits" / "scene_folds_v1.json").read_text())
r2.cmd_bootstrap(frames, classes, split)
out["note"] = "Det-S = equal-cost nested estimate " + " ".join(mr.EQ_PER_FOLD) + "; otherwise as review2 bootstrap (BCa)"
(mr.OUT / "eq_bootstrap.json").write_text(json.dumps(out, indent=1))
rep = json.loads((mr.OUT / "report.json").read_text())
rep["eq"]["bootstrap_bca"] = {"models": {k: v["bca"] for k, v in out["models"].items()},
                              "diffs": {k: v["bca"] for k, v in out["diffs"].items()}}
(mr.OUT / "report.json").write_text(json.dumps(rep, indent=1))
