"""Metrics of the refined Det-S after the M11 selection (docs/M11-accuracy-plan.md), from existing
predictions only (no training). The paper's Det-S accuracy is the NESTED estimate: for test fold k
the predictions of the candidate selected for k (bench/m11/selection.json), per seed. Also reported:
C7 (the deployed model's own runs) and C0 (the old Det-S, as a check that the pipeline reproduces the
published numbers).

  uv run python -m sonar_edge.m11_report            # -> bench/m11/report.json
  uv run python -m sonar_edge.m11_report --random   # adds the C7 recipe on the random split (rand_m11_c7_*)

Sections of report.json:
  map          pooled mAP@0.5 fp32/int8, per-fold mean, mAP@0.75, mAP@[0.5:0.95], per-class AP, debris-only
  paired       per-fold paired differences (15 fold-seed pairs) of Det-W and the reference detectors
               against nested Det-S and against C7 (Table 2's Delta)
  bootstrap    scene-bootstrap 95% CIs (2,000 resamples of the 191 scenes), as bench/review_b/b2_bootstrap.json
  cls          object classification and microplastic task (review_b B1): at a validation-chosen threshold,
               and the any-score upper bound; int8-simulation predictions (no Pi 4 predictions exist for
               the M11 runs); C0 also on its Pi 4 predictions (reproduces bench/review_b/b1)
  recall       per-class recall at the upper bound (Table III)
  random       C7 recipe on the random image-level folds, when the runs exist
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from . import review_b as rb
from .cv import fold_gt, load_pred
from .data import class_names, load_frames
from .gt_cls import classify_boxes
from .metrics import evaluate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench" / "m11"
THR = [round(0.5 + 0.05 * i, 2) for i in range(10)]
SEL = json.loads((OUT / "selection.json").read_text())
PREFIX = {"C0": ["small_360_cv", "small_360_s1_cv", "small_360_s2_cv"],
          "C4": [f"m11_c4_box_s{s}_cv" for s in range(3)],
          "C6": ["small48_360_cv", "small48_360_s1_cv", "small48_360_s2_cv"],
          "C7": [f"m11_c7_all_s{s}_cv" for s in range(3)],
          "C2": [f"m11_c2_cp_s{s}_cv" for s in range(3)]}
# Equal-cost nested estimate (JOE reviewer, 2026-12-04): the selection rule of docs/M11-accuracy-plan.md
# restricted to the candidates with Det-S's computation (78.4 M MACs: C0-C4, C7); ties broken as in the plan.
EQ_PER_FOLD = ["C7", "C2", "C7", "C4", "C7"]


class FoldRuns(str):
    """Stands in for review_b's run-name pattern: .format(k=k) gives the run used for test fold k."""

    def __new__(cls, names):
        o = super().__new__(cls, names[0])
        o.names = names
        return o

    def format(self, k):  # noqa: A003 - mimics str.format(k=...)
        return self.names[k]


def runs_of(model, seed):
    if model == "nested":
        return [f"{PREFIX[SEL['selected_per_fold'][k]][seed]}_f{k}" for k in range(5)]
    if model == "nested_eq":
        return [f"{PREFIX[EQ_PER_FOLD[k]][seed]}_f{k}" for k in range(5)]
    return [f"{PREFIX[model][seed]}_f{k}" for k in range(5)]


def pats(model):
    return [FoldRuns(runs_of(model, s)) for s in range(3)]


def native(p, sc):
    return {i: [(d[0], d[1], *(v * sc for v in d[2:])) for d in ds] for i, ds in p.items()}


def map_block(frames, classes, model):
    n, wall = len(classes), classes.index("Wall")
    gtk = [fold_gt(frames, classes, k, 1.0) for k in range(5)]
    gt = {i: g for d in gtk for i, g in d.items()}
    seeds = []
    for s in range(3):
        runs = runs_of(model, s)
        p32, p8, pf = {}, {}, []
        for k, r in enumerate(runs):
            sc = rb.run_scale(r)
            a = native(load_pred(ROOT / "runs" / r / "pred_test.json"), sc)
            p32.update(a)
            p8.update(native(load_pred(ROOT / "runs" / r / "pred_test_int8.json"), sc))
            pf.append(evaluate(a, gtk[k], n)[1])
        maps = [evaluate(p32, gt, n, t) for t in THR]
        seeds.append({"map50": maps[0][1], "map50_int8": evaluate(p8, gt, n)[1], "map75": maps[5][1],
                      "map50_95": float(np.mean([m[1] for m in maps])), "perfold": pf,
                      "per_class": maps[0][0].tolist(), "debris": float(np.nanmean(np.delete(maps[0][0], wall)))})
    agg = lambda k: [float(np.mean([x[k] for x in seeds])), float(np.std([x[k] for x in seeds], ddof=1))]
    pc = np.array([x["per_class"] for x in seeds]).mean(0)
    pfm = np.array([x["perfold"] for x in seeds])
    return {"runs": [runs_of(model, s) for s in range(3)], "per_seed": seeds,
            **{k: agg(k) for k in ("map50", "map50_int8", "map75", "map50_95", "debris")},
            "perfold_mean": float(pfm.mean()), "perfold_seedmean": pfm.mean(0).tolist(),
            "per_class": dict(zip(classes, pc.tolist()))}


def paired(blocks, b3):
    """Delta of Table 2: per-fold mAP differences over the 15 fold-seed pairs."""
    out = {}
    others = {"Det-W": np.array(b3["Det-W"]["perfold"]), "YOLOv8n": np.array(b3["YOLOv8n"]["perfold"]),
              "SSDLite": np.array(b3["SSDLite"]["perfold"]), "NanoDet-Plus-m": np.array(b3["NanoDet-Plus-m"]["perfold"])}
    for base in [b for b in ("nested", "nested_eq", "C7") if b in blocks]:
        b = np.array([x["perfold"] for x in blocks[base]["per_seed"]])
        out[base] = {}
        for nm, o in others.items():
            d = (o - b) * 100
            out[base][nm] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "wins": int((d > 0).sum())}
    return out


def bootstrap(frames, classes, split, base):
    models = {"Det-S": (pats(base), None, None, "pred_test.json")}
    for nm in ("Det-W", "YOLOv8n", "SSDLite", "NanoDet-Plus-m"):
        models[nm] = rb.MODELS[nm]
    saved = rb.MODELS
    rb.MODELS = models
    try:
        b2, _ = rb.b2_b3(frames, classes, split)
    finally:
        rb.MODELS = saved
    return b2


def cls_block(frames, classes, upper):
    models = {"nested": (pats("nested"), "pred_test_int8.json", "pred_val_int8.json", None),
              "nested_eq": (pats("nested_eq"), "pred_test_int8.json", "pred_val_int8.json", None),
              "C7": (pats("C7"), "pred_test_int8.json", "pred_val_int8.json", None),
              "C0": (pats("C0"), "pred_test_int8.json", "pred_val_int8.json", None),
              "C0_pi4": (pats("C0"), "pred_test_pi4.json", "pred_val_int8.json", None)}
    saved_m, saved_t = rb.MODELS, rb.best_threshold
    rb.MODELS = models
    if upper:
        rb.best_threshold = lambda *a, **k: -1e9
    try:
        return rb.b1(frames, classes)
    finally:
        rb.MODELS, rb.best_threshold = saved_m, saved_t


def recall_block(frames, classes, model, ftest):
    wall = classes.index("Wall")
    obj = [c for c in classes if c != "Wall"]
    per = []
    for s in range(3):
        yt_a, yp_a = [], []
        for k, r in enumerate(runs_of(model, s)):
            g = fold_gt(frames, classes, k, rb.run_scale(r))
            yt, yp = classify_boxes(load_pred(ROOT / "runs" / r / ftest), g, wall)
            yt_a.append(yt)
            yp_a.append(yp)
        yt, yp = np.concatenate(yt_a), np.concatenate(yp_a)
        per.append([float(np.mean(yp[yt == classes.index(c)] == classes.index(c))) for c in obj])
    return dict(zip(obj, np.array(per).mean(0).tolist()))


def random_block(frames, classes):
    """C7 recipe on the random image-level folds (pooled mAP, per-fold range, any-score classification)."""
    os.environ["SONAR_EDGE_SPLIT"] = str(ROOT / "splits" / "random_folds_v1.json")
    from importlib import reload

    from . import cv as cvmod
    from . import split as splitmod
    reload(splitmod)
    reload(cvmod)
    n, wall = len(classes), classes.index("Wall")
    obj = [c for c in classes if c != "Wall"]
    remap = np.array([obj.index(c) if c != "Wall" else len(obj) for c in classes] + [-1])
    seeds = []
    for s in range(3):
        runs = [f"rand_m11_c7_s{s}_cv_f{k}" for k in range(5)]
        p, gt, pf, yt_a, yp_a = {}, {}, [], [], []
        for k, r in enumerate(runs):
            sc = rb.run_scale(r)
            g = cvmod.fold_gt(frames, classes, k, sc, split_file=splitmod.SPLIT_FILE)
            pr = load_pred(ROOT / "runs" / r / "pred_test.json")
            pf.append(evaluate(pr, g, n)[1])
            p.update(native(pr, sc))
            gt.update({i: [(b[0], *(v * sc for v in b[1:])) for b in bs] for i, bs in g.items()})
            yt, yp = classify_boxes(load_pred(ROOT / "runs" / r / "pred_test_int8.json"), g, wall)
            yt_a.append(remap[yt])
            yp_a.append(remap[yp])
        yt, yp = np.concatenate(yt_a), np.concatenate(yp_a)
        seeds.append({"map50": evaluate(p, gt, n)[1], "perfold": pf, "cls_acc_upper": float(np.mean(yt == yp)),
                      "missed_upper": float(np.mean(yp == -1))})
    pfm = np.array([x["perfold"] for x in seeds]).mean(0)
    agg = lambda k: [float(np.mean([x[k] for x in seeds])), float(np.std([x[k] for x in seeds], ddof=1))]
    os.environ.pop("SONAR_EDGE_SPLIT")
    reload(splitmod)
    reload(cvmod)
    return {"per_seed": seeds, "map50": agg("map50"), "perfold_seedmean": pfm.tolist(),
            "perfold_range": [float(pfm.min()), float(pfm.max())],
            "cls_acc_upper": agg("cls_acc_upper"), "missed_upper": agg("missed_upper")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="also the C7 recipe on the random split (needs rand_m11_c7_*)")
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--only", choices=["bootstrap", "random", "eq"], help="recompute one section, keep the rest of report.json")
    args = ap.parse_args()
    frames = load_frames()
    classes = class_names(frames)
    split = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())
    dest = OUT / "report.json"
    rep = json.loads(dest.read_text()) if dest.exists() else {}
    if args.only == "bootstrap":
        rep["bootstrap"] = {"nested": bootstrap(frames, classes, split, "nested"),
                            "C7": bootstrap(frames, classes, split, "C7")}
        dest.write_text(json.dumps(rep, indent=1))
        return
    if args.only == "eq":
        # equal-cost nested estimate: every block of the report for nested_eq, stored under rep["eq"]
        eq = {"per_fold": EQ_PER_FOLD, "map": map_block(frames, classes, "nested_eq")}
        b = eq["map"]
        print(f"nested_eq mAP50 {100*b['map50'][0]:.1f}±{100*b['map50'][1]:.1f} int8 {100*b['map50_int8'][0]:.1f} "
              f"perfold {100*b['perfold_mean']:.1f} 50:95 {100*b['map50_95'][0]:.1f} debris {100*b['debris'][0]:.1f}", flush=True)
        b3 = json.loads((ROOT / "bench" / "review_b" / "b3_pooled_vs_perfold.json").read_text())
        eq["paired"] = paired({"nested_eq": eq["map"]}, b3)["nested_eq"]
        thr, up = cls_block(frames, classes, False), cls_block(frames, classes, True)
        eq["cls"] = {"threshold": thr.get("nested_eq", thr), "upper": up.get("nested_eq", up)}
        eq["recall"] = recall_block(frames, classes, "nested_eq", "pred_test_int8.json")
        rep["eq"] = eq
        dest.write_text(json.dumps(rep, indent=1))
        eq["bootstrap"] = bootstrap(frames, classes, split, "nested_eq")
        rep["eq"] = eq
        dest.write_text(json.dumps(rep, indent=1))
        return
    if args.only == "random":
        rep["random"] = random_block(frames, classes)
        print("random", json.dumps({k: v for k, v in rep["random"].items() if k != "per_seed"}), flush=True)
        dest.write_text(json.dumps(rep, indent=1))
        return
    rep["note"] = ("nested = per test fold k the candidate selected for k (" + " ".join(SEL["selected_per_fold"]) +
                   "); classification/microplastic on int8-simulation predictions (no Pi 4 predictions for M11 runs);"
                   " C0_pi4 reproduces bench/review_b/b1")
    rep["map"] = {m: map_block(frames, classes, m) for m in ("nested", "C7", "C0")}
    for m, b in rep["map"].items():
        print(f"{m:7s} mAP50 {100*b['map50'][0]:.1f}±{100*b['map50'][1]:.1f} int8 {100*b['map50_int8'][0]:.1f} "
              f"perfold {100*b['perfold_mean']:.1f} mAP75 {100*b['map75'][0]:.1f} 50:95 {100*b['map50_95'][0]:.1f}"
              f"±{100*b['map50_95'][1]:.1f} debris {100*b['debris'][0]:.1f}", flush=True)
    b3 = json.loads((ROOT / "bench" / "review_b" / "b3_pooled_vs_perfold.json").read_text())
    rep["paired"] = paired(rep["map"], b3)
    print(json.dumps(rep["paired"], indent=0)[:1200], flush=True)
    dest.write_text(json.dumps(rep, indent=1))
    rep["cls"] = {"threshold": cls_block(frames, classes, False), "upper": cls_block(frames, classes, True)}
    rep["recall"] = {"nested": recall_block(frames, classes, "nested", "pred_test_int8.json"),
                     "C7": recall_block(frames, classes, "C7", "pred_test_int8.json"),
                     "C0_pi4": recall_block(frames, classes, "C0", "pred_test_pi4.json")}
    dest.write_text(json.dumps(rep, indent=1))
    if not args.skip_bootstrap:
        rep["bootstrap"] = {"nested": bootstrap(frames, classes, split, "nested"),
                            "C7": bootstrap(frames, classes, split, "C7")}
        dest.write_text(json.dumps(rep, indent=1))
    if args.random:
        rep["random"] = random_block(frames, classes)
        print("random", json.dumps({k: v for k, v in rep["random"].items() if k != "per_seed"}), flush=True)
        dest.write_text(json.dumps(rep, indent=1))
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
