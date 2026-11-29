"""YOLOv8-pico (YOLOv8 scaled to Det-S's compute, src/sonar_edge/baselines/yolov8pico.yaml; trained from
scratch, no pretrained weights exist) against the refined Det-S (nested estimate), on the same basis as the
other reference detectors (review_b b2/b3 and B1, m11_report). Existing predictions only.
  uv run python bench/baselines/yolopico_report.py      # -> bench/m11/yolopico.json
Needs runs/yolopico_scratch_s<seed>_f<k>/pred_test.json and, for B1, pred_val.json of the same runs
(bench/review_b/yolo_val.py yolopico_scratch, inference only).
"""
import json
from pathlib import Path

from sonar_edge import m11_report as mr
from sonar_edge import review_b as rb
from sonar_edge.data import class_names, load_frames

ROOT = Path(__file__).resolve().parents[2]
frames = load_frames()
classes = class_names(frames)
split = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())
pico = [f"yolopico_scratch_s{s}_f{{k}}" for s in range(3)]
models = {"Det-S": (mr.pats("nested"), None, None, "pred_test.json"),
          "YOLOv8-pico": (pico, "pred_test.json", "pred_val.json", "pred_test.json")}
saved = rb.MODELS
rb.MODELS = models
try:
    b2, b3 = rb.b2_b3(frames, classes, split)
    rb.MODELS = {"YOLOv8-pico": models["YOLOv8-pico"]}
    b1_thr = rb.b1(frames, classes)
    saved_t = rb.best_threshold
    rb.best_threshold = lambda *a, **k: -1e9  # upper bound: every detection counts
    try:
        b1_up = rb.b1(frames, classes)
    finally:
        rb.best_threshold = saved_t
finally:
    rb.MODELS = saved
out = {"basis": "Det-S = refined recipe, nested estimate (bench/m11/report.json); paired deltas on per-fold mAP over 15 "
                "fold-seed pairs; bootstrap over 191 scenes, 2000 resamples (review_b b2)",
       "bootstrap": b2, "pooled_vs_perfold": b3, "b1_threshold": b1_thr, "b1_upper_bound": b1_up}
(ROOT / "bench" / "m11" / "yolopico.json").write_text(json.dumps(out, indent=1))
print("wrote bench/m11/yolopico.json")
