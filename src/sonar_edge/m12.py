"""M12 (review 2): grouping sensitivity and refined Det-W. See docs/M12-review2-checks.md.

  uv run python -m sonar_edge.m12 loose          # build splits/scene_folds_loose_v1.json + grouping stats
  SONAR_EDGE_SPLIT=splits/scene_folds_loose_v1.json uv run python -m sonar_edge.m12 loose_report
                                                 # loose-fold models -> bench/m12/loose.json
  uv run python -m sonar_edge.m12 refined        # refined Det-W on the scene folds -> bench/m12/refined.json
  uv run python -m sonar_edge.m12 dryrun         # pipeline check: original models on the scene folds reproduce the paper
"""
import json
import sys
from pathlib import Path

import numpy as np

from .data import class_names, load_frames
from .split import make_folds, scene_groups

ROOT = Path(__file__).resolve().parents[2]
LOOSE = ROOT / "splits/scene_folds_loose_v1.json"
STRICT = ROOT / "splits/scene_folds_v1.json"


def grouping_stats(frames, split):
    from .review2 import thumbs
    fold = np.array([split["fold"][str(f.index)] for f in frames])
    group = np.array([split["group"][str(f.index)] for f in frames])
    sizes = np.bincount(group)
    T = thumbs(frames)
    S = T @ T.T
    train_sim = np.empty(len(frames))
    for i in range(len(frames)):
        k = fold[i]
        tr = (fold != k) & (fold != (k + 1) % 5)
        train_sim[i] = S[i, tr].max()
    return {"n_scenes": int(len(sizes)), "single_frame_scenes": int((sizes == 1).sum()),
            "largest_scene": int(sizes.max()), "fold_sizes": np.bincount(fold, minlength=5).tolist(),
            "median_train_sim": float(np.median(train_sim)),
            "share_train_sim_gt_0.95": float(np.mean(train_sim > 0.95))}


def cmd_loose():
    frames = load_frames()
    classes = class_names(frames)
    groups = scene_groups(frames, thr=0.6)
    folds = make_folds(frames, groups, classes)
    LOOSE.write_text(json.dumps({
        "method": "scene groups: box-layout match thr 0.6 in both directions (IoU 0.5), Wall ignored; balanced greedy K=5 folds (thr 0.5 chains 996 of 1,868 frames into one scene, see bench/m12/grouping.json)",
        "n_groups": int(groups.max() + 1), "k": 5,
        "group": {int(f.index): int(g) for f, g in zip(frames, groups)},
        "fold": {int(f.index): int(fo) for f, fo in zip(frames, folds)},
    }, indent=0))
    out = {name: grouping_stats(frames, json.loads(p.read_text())) for name, p in (("strict", STRICT), ("loose", LOOSE))}
    out["threshold_scan"] = {}
    for thr in (1.0, 0.75, 0.6, 0.5):
        g = scene_groups(frames, thr=thr); sz = np.bincount(g); fo = make_folds(frames, g, classes)
        out["threshold_scan"][str(thr)] = {"scenes": int(len(sz)), "single": int((sz == 1).sum()), "largest": int(sz.max()),
                                          "fold_sizes": np.bincount(fo, minlength=5).tolist()}
    (ROOT / "bench/m12").mkdir(parents=True, exist_ok=True)
    (ROOT / "bench/m12/grouping.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _b3(models, split):
    """Pooled / per-fold mAP and paired per-fold differences against the first model (review_b.b2_b3)."""
    from . import review_b as rb
    frames = load_frames()
    classes = class_names(frames)
    saved = rb.MODELS
    rb.MODELS = models
    try:
        _, b3 = rb.b2_b3(frames, classes, split, n_boot=1)
    finally:
        rb.MODELS = saved
    out = {}
    for nm, v in b3.items():
        ps = np.array(v["pooled_per_seed"])
        out[nm] = {"pooled_mean": float(ps.mean()), "pooled_sd": float(ps.std(ddof=1)), "pooled_per_seed": ps.tolist(),
                   "perfold_mean": v["perfold_mean"], "perfold_seedmean": np.array(v["perfold"]).mean(0).tolist(),
                   "debris_pooled_mean": v["debris_pooled_mean"]}
        if "diff_vs_DetS_perfold_pairs" in v:
            out[nm]["paired_vs_first"] = v["diff_vs_DetS_perfold_pairs"]
            out[nm]["pooled_diff_vs_first"] = v["diff_vs_DetS_pooled"]
    return out


def _models(prefixes):
    pat = lambda pre, s: f"{pre}_f{{k}}" if "{s}" not in pre else pre.format(s=s) + "_f{k}"
    return {nm: ([pat(pre, s) for s in range(3)] if isinstance(pre, str) else pre, None, None, "pred_test.json")
            for nm, pre in prefixes.items()}


ORIGINAL = {"Det-S": ["small_360_cv_f{k}", "small_360_s1_cv_f{k}", "small_360_s2_cv_f{k}"],
            "Det-W": ["small_wide_360_cv_f{k}", "small_wide_360_s1_cv_f{k}", "small_wide_360_s2_cv_f{k}"],
            "YOLOv8n": [f"yolo_pretrained_s{s}_f{{k}}" for s in range(3)]}
LOOSE_RUNS = {"Det-S": [f"loose_small_360_s{s}_cv_f{{k}}" for s in range(3)],
              "Det-W": [f"loose_small_wide_360_s{s}_cv_f{{k}}" for s in range(3)],
              "YOLOv8n": [f"loose_yolo_pretrained_s{s}_f{{k}}" for s in range(3)]}


def _avail(models):
    return {nm: p for nm, p in models.items()
            if all((ROOT / "runs" / pt.format(k=k) / "pred_test.json").exists() for pt in p for k in range(5))}


def cmd_dryrun():
    split = json.loads(STRICT.read_text())
    r = _b3(_models(ORIGINAL), split)
    print(json.dumps({k: {kk: (round(100 * vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()
                          if kk in ("pooled_mean", "pooled_sd", "paired_vs_first")} for k, v in r.items()}, indent=1))


def cmd_loose_report():
    from .split import SPLIT_FILE
    assert SPLIT_FILE.name == LOOSE.name, "set SONAR_EDGE_SPLIT=splits/scene_folds_loose_v1.json"
    have = _avail(LOOSE_RUNS)
    loose = _b3(_models(have), json.loads(LOOSE.read_text()))
    strict = json.loads((ROOT / "bench/review_b/b3_pooled_vs_perfold.json").read_text())
    out = {"loose": loose, "strict_reference": {nm: strict[nm] for nm in have if nm in strict},
           "missing": [nm for nm in LOOSE_RUNS if nm not in have]}
    (ROOT / "bench/m12/loose.json").write_text(json.dumps(out, indent=1))
    for nm, v in loose.items():
        st = strict.get(nm, {})
        print(f"{nm:8s} loose {100*v['pooled_mean']:.1f}+-{100*v['pooled_sd']:.1f}  strict {100*st.get('pooled_mean', float('nan')):.1f}"
              + (f"  paired vs Det-S loose {100*v['paired_vs_first']['mean']:+.1f}+-{100*v['paired_vs_first']['sd']:.1f} "
                 f"({v['paired_vs_first']['wins']})" if "paired_vs_first" in v else ""))


def cmd_refined():
    from . import m11_report as mr
    from . import review2 as r2
    from . import review_b as rb
    frames = load_frames()
    classes = class_names(frames)
    split = json.loads(STRICT.read_text())
    mr.PREFIX["DWref"] = [f"m12_detw_ref_s{s}_cv" for s in range(3)]
    mp = mr.map_block(frames, classes, "DWref")
    pf = np.array([x["perfold"] for x in mp["per_seed"]])
    b3 = json.loads((ROOT / "bench/review_b/b3_pooled_vs_perfold.json").read_text())
    rep = json.loads((ROOT / "bench/m11/report.json").read_text())
    def pfo(block):
        return np.array([x["perfold"] for x in block["per_seed"]])
    bases = {"Det-W original": np.array(b3["Det-W"]["perfold"]),
             "Det-S nested": pfo(rep["map"]["nested"]), "C7": pfo(rep["map"]["C7"])}
    paired = {nm: {"mean": float(((pf - b) * 100).mean()), "sd": float(((pf - b) * 100).std(ddof=1)),
                   "wins": int(((pf - b) > 0).sum())} for nm, b in bases.items()}
    pat = [f"m12_detw_ref_s{s}_cv_f{{k}}" for s in range(3)]
    saved = rb.MODELS
    rb.MODELS = {"Det-W refined": (pat, "pred_test_int8.json", "pred_val_int8.json", None)}
    try:
        cls = rb.b1(frames, classes)["Det-W refined"]
    finally:
        rb.MODELS = saved
    boot = {}
    saved_refs, saved_save = r2.REFS, r2.save
    r2.REFS = {"Det-W refined": (pat, None, None, "pred_test.json")}
    r2.save = lambda name, obj: boot.update(obj)
    try:
        r2.cmd_bootstrap(frames, classes, split)
    finally:
        r2.REFS, r2.save = saved_refs, saved_save
    out = {"map": mp, "paired": paired, "cls_threshold": cls,
           "bootstrap_vs_DetS_nested": boot.get("diffs", {}).get("Det-W refined - Det-S"),
           "bootstrap_models": boot.get("models")}
    (ROOT / "bench/m12/refined.json").write_text(json.dumps(out, indent=1))
    print(f"refined Det-W: mAP {100*mp['map50'][0]:.1f}+-{100*mp['map50'][1]:.1f}  int8 {100*mp['map50_int8'][0]:.1f}  "
          f"50:95 {100*mp['map50_95'][0]:.1f}  paired {paired}")


if __name__ == "__main__":
    {"loose": cmd_loose, "dryrun": cmd_dryrun, "loose_report": cmd_loose_report, "refined": cmd_refined}[sys.argv[1]]()
