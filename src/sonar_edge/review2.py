"""Analyses for the second internal review of the JOE manuscript, from existing predictions only.

  uv run python -m sonar_edge.review2 fixed      # nested estimate restricted to the 78.4 M-MAC candidates
  uv run python -m sonar_edge.review2 twoclass   # two-class (microplastic vs other) accuracy, baselines, balanced acc.
  uv run python -m sonar_edge.review2 leakage    # accuracy binned by similarity to the nearest training frame
  uv run python -m sonar_edge.review2 bootstrap  # bias of the scene-bootstrap intervals; basic and BCa intervals
  uv run python -m sonar_edge.review2 bootclass  # per-class bootstrap bias (cause of the interval shift)
  uv run python -m sonar_edge.review2 supp       # YOLO11n rows for Supplement S3, S5, S7

Results -> bench/review2/<section>.json.

Fixed-cost rule: docs/M11-accuracy-plan.md section 4 restricted to C0-C4 and C7 (78.4 M MACs); ties within 0.5
points -> fewer MACs, then lower ID, so a tie among equal-cost candidates goes to the lowest ID.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from . import m11_report as mr
from . import review_b as rb
from .cv import fold_gt, load_pred
from .data import class_names, load_frames
from .gt_cls import classify_boxes
from .material import binary_scores, group_of
from .metrics import evaluate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench" / "review2"
SEL = mr.SEL
FIXED_IDS = ["C0", "C1", "C2", "C3", "C4", "C7"]
mr.PREFIX.update({"C1": [f"m11_c1_ema_s{s}_cv" for s in range(3)],
                  "C2": [f"m11_c2_cp_s{s}_cv" for s in range(3)],
                  "C3": [f"m11_c3_kd_s{s}_cv" for s in range(3)]})


def fixed_picks():
    picks, ties = [], []
    for k in range(5):
        sc = {c: SEL["candidates"][c]["val_score_per_fold"][k] for c in FIXED_IDS}
        best = max(sc.values())
        tied = [c for c in FIXED_IDS if best - sc[c] <= SEL["tie_points"] / 100]
        tied.sort(key=lambda c: (SEL["candidates"][c]["macs"], int(c[1:])))
        picks.append(tied[0])
        ties.append(tied)
    return picks, ties


PICKS, TIES = fixed_picks()
_runs_of = mr.runs_of


def runs_of(model, seed):
    if model == "fixed":
        return [f"{mr.PREFIX[PICKS[k]][seed]}_f{k}" for k in range(5)]
    return _runs_of(model, seed)


mr.runs_of = runs_of

# reference detectors in the review_b format (run pattern, B1 test file, val file, mAP file)
REFS = {
    "Det-W": rb.MODELS["Det-W"],
    "YOLOv8n": rb.MODELS["YOLOv8n"],
    "YOLO11n": ([f"yolo11_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json", "pred_test.json"),
    "YOLO11n scratch": ([f"yolo11_scratch_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json",
                        "pred_test.json"),
    "SSDLite": rb.MODELS["SSDLite"],
    "NanoDet-Plus-m": rb.MODELS["NanoDet-Plus-m"],
}


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print("wrote", (OUT / f"{name}.json").relative_to(ROOT), flush=True)


def with_models(models, fn, *a):
    saved = rb.MODELS
    rb.MODELS = models
    try:
        return fn(*a)
    finally:
        rb.MODELS = saved


def cmd_fixed(frames, classes, split):
    m = mr.map_block(frames, classes, "fixed")
    c0 = mr.map_block(frames, classes, "C0")
    b0 = np.array([x["perfold"] for x in c0["per_seed"]])
    bf = np.array([x["perfold"] for x in m["per_seed"]])
    d = (bf - b0) * 100
    models = {"Det-S": (mr.pats("fixed"), None, None, "pred_test.json"), **REFS}
    b2, b3 = with_models(models, rb.b2_b3, frames, classes, split)
    paired = {nm: b3[nm]["diff_vs_DetS_perfold_pairs"] for nm in REFS}
    thr = with_models({"fixed": (mr.pats("fixed"), "pred_test_int8.json", "pred_val_int8.json", None)}, rb.b1, frames, classes)
    saved = rb.best_threshold
    rb.best_threshold = lambda *a, **k: -1e9
    try:
        up = with_models({"fixed": (mr.pats("fixed"), "pred_test_int8.json", "pred_val_int8.json", None)}, rb.b1,
                         frames, classes)
    finally:
        rb.best_threshold = saved
    out = {"rule": "M11 plan section 4 restricted to 78.4 M-MAC candidates " + " ".join(FIXED_IDS),
           "picks": PICKS, "ties": TIES, "map": m,
           "paired_vs_C0": {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "wins": int((d > 0).sum())},
           "bootstrap": b2, "b3": {k: {kk: vv for kk, vv in v.items() if kk != "perfold"} for k, v in b3.items()},
           "paired_refs_vs_fixed": paired, "cls_threshold": thr["fixed"], "cls_upper": up["fixed"]}
    save("fixed", out)
    print(f"picks {PICKS} ties {TIES}")
    print(f"fixed mAP {100*m['map50'][0]:.1f}±{100*m['map50'][1]:.1f} int8 {100*m['map50_int8'][0]:.1f} "
          f"50:95 {100*m['map50_95'][0]:.1f} debris {100*m['debris'][0]:.1f} vs C0 {d.mean():+.1f}±{d.std(ddof=1):.1f} "
          f"({int((d > 0).sum())})")


def cmd_twoclass(frames, classes, split):
    models = {"Det-S nested": (mr.pats("nested"), "pred_test_int8.json", "pred_val_int8.json", None),
              "Det-S fixed-cost": (mr.pats("fixed"), "pred_test_int8.json", "pred_val_int8.json", None),
              "C7": (mr.pats("C7"), "pred_test_int8.json", "pred_val_int8.json", None),
              "Det-S original": rb.MODELS["Det-S"],
              **{k: v for k, v in REFS.items() if k != "YOLO11n scratch"}}  # no validation predictions for scratch YOLO11n
    res = {}
    saved = rb.best_threshold
    for basis in ("threshold", "upper"):
        if basis == "upper":
            rb.best_threshold = lambda *a, **k: -1e9
        try:
            r = with_models(models, rb.b1, frames, classes)
        finally:
            rb.best_threshold = saved
        res[basis] = {}
        for nm, v in r.items():
            ba = [(s["micro_recall"] + s["other_recall"]) / 2 for s in v["per_seed"]]
            res[basis][nm] = {"two_class_acc": v["micro_acc"], "micro_recall": v["micro_recall"],
                              "other_recall": v["other_recall"], "micro_f1": v["micro_f1"],
                              "balanced_acc": {"mean": float(np.mean(ba)), "sd": float(np.std(ba, ddof=1))},
                              "missed_10class": v["missed"]}
    grp = [group_of(b.cls) for f in frames for b in f.boxes]
    n_m, n_o = sum(g == 1 for g in grp), sum(g == 0 for g in grp)
    res["baseline_always_other"] = {"two_class_acc": n_o / (n_m + n_o), "balanced_acc": 0.5, "n_micro": n_m, "n_other": n_o}
    save("twoclass", res)
    for basis in ("threshold", "upper"):
        for nm, v in res[basis].items():
            print(f"{basis:9s} {nm:18s} 2-class acc {100*v['two_class_acc']['mean']:.1f}  balanced "
                  f"{100*v['balanced_acc']['mean']:.1f}  MP R {100*v['micro_recall']['mean']:.1f} other R "
                  f"{100*v['other_recall']['mean']:.1f}  F1 {100*v['micro_f1']['mean']:.1f}")
    print("always-other:", res["baseline_always_other"])


def thumbs(frames):
    """32x48 mean-centred, L2-normalised thumbnails, bilinear (reproduces Supplement S1: 0.966, 62.3%)."""
    from PIL import Image
    t = np.stack([np.asarray(Image.open(f.image_path).convert("L").resize((32, 48), Image.BILINEAR), np.float32).ravel() for f in frames])
    t -= t.mean(1, keepdims=True)
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-8)


def cmd_leakage(frames, classes, split):
    n, wall = len(classes), classes.index("Wall")
    fold = np.array([split["fold"][str(f.index)] for f in frames])
    T = thumbs(frames)
    S = T @ T.T
    np.fill_diagonal(S, -1)
    other = np.where(fold[:, None] != fold[None, :], S, -1).max(1)          # S1 definition: any other fold
    train_sim = np.empty(len(frames))
    for k in range(5):
        te, tr = fold == k, (fold != k) & (fold != (k + 1) % 5)
        train_sim[te] = S[np.ix_(te, tr)].max(1)
    pos = {f.index: i for i, f in enumerate(frames)}
    check = {"median_other_fold": float(np.median(other)), "share_other_fold_gt_0.95": float(np.mean(other > 0.95)),
             "median_train": float(np.median(train_sim)), "share_train_gt_0.95": float(np.mean(train_sim > 0.95))}
    print("check vs Supplement S1 (0.966, 62.3%):", check, flush=True)
    q = np.quantile(train_sim, [0.25, 0.5, 0.75])
    edges = [-1.0, q[0], q[1], q[2], 1.01]
    bins = [(f"Q{i + 1} ({edges[i]:.3f}-{edges[i + 1]:.3f})", (train_sim > edges[i]) & (train_sim <= edges[i + 1]))
            for i in range(4)]
    bins.append(("> 0.95", train_sim > 0.95))
    bins.append(("<= 0.95", train_sim <= 0.95))
    models = {"Det-S nested": (mr.pats("nested"), "pred_test_int8.json", "pred_val_int8.json", "pred_test.json"),
              "C7": (mr.pats("C7"), "pred_test_int8.json", "pred_val_int8.json", "pred_test.json"),
              "YOLOv8n": rb.MODELS["YOLOv8n"]}
    res = {"check": check, "edges": [float(e) for e in edges], "bins": {}}
    for nm, (patl, ftest, fval, fmap) in models.items():
        per = {b: {"map": [], "acc_upper": [], "acc_thr": []} for b, _ in bins}
        for pat in patl:
            P, G, rows = {}, {}, []
            for k in range(5):
                run = pat.format(k=k)
                sc = rb.run_scale(run)
                g = fold_gt(frames, classes, k, sc)
                pm = load_pred(ROOT / "runs" / run / fmap)
                P.update({i: [(d[0], d[1], *(v * sc for v in d[2:])) for d in ds] for i, ds in pm.items()})
                G.update({i: [(b[0], *(v * sc for v in b[1:])) for b in bs] for i, bs in g.items()})
                pt = load_pred(ROOT / "runs" / run / ftest)
                thr = rb.best_threshold(load_pred(ROOT / "runs" / run / fval), fold_gt(frames, classes, (k + 1) % 5, sc), n)
                ptt = rb.above(pt, thr)
                for idx in g:
                    yt, yp = classify_boxes({idx: pt.get(idx, [])}, {idx: g[idx]}, wall)
                    _, ypt = classify_boxes({idx: ptt.get(idx, [])}, {idx: g[idx]}, wall)
                    rows.append((pos[idx], int((yp == yt).sum()), int((ypt == yt).sum()), len(yt)))
            rows = np.array(rows)
            for b, mask in bins:
                sel = {frames[i].index for i in np.where(mask)[0]}
                per[b]["map"].append(evaluate({i: v for i, v in P.items() if i in sel},
                                              {i: v for i, v in G.items() if i in sel}, n)[1])
                rm = mask[rows[:, 0]]
                per[b]["acc_upper"].append(rows[rm, 1].sum() / max(rows[rm, 3].sum(), 1))
                per[b]["acc_thr"].append(rows[rm, 2].sum() / max(rows[rm, 3].sum(), 1))
        res["bins"][nm] = {b: {k: float(np.mean(v)) for k, v in d.items()} for b, d in per.items()}
    res["frames_per_bin"] = {b: int(m.sum()) for b, m in bins}
    res["objects_per_bin"] = {b: int(sum(sum(1 for x in frames[i].boxes if x.cls != "Wall") for i in np.where(m)[0]))
                              for b, m in bins}
    save("leakage", res)
    for nm, d in res["bins"].items():
        for b, v in d.items():
            print(f"{nm:13s} {b:22s} mAP {100*v['map']:.1f}  acc upper {100*v['acc_upper']:.1f}  thr {100*v['acc_thr']:.1f}")
    print(res["frames_per_bin"], res["objects_per_bin"])


def cmd_bootstrap(frames, classes, split):
    from statistics import NormalDist
    nd = NormalDist()

    class norm:  # stdlib replacement for scipy.stats.norm
        ppf = staticmethod(nd.inv_cdf)
        cdf = staticmethod(nd.cdf)

    models = {"Det-S": (mr.pats("nested"), None, None, "pred_test.json"), **REFS}
    b2, b3 = with_models(models, rb.b2_b3, frames, classes, split)
    boot, prep = rb.LAST_BOOT, rb.LAST_PREP
    scene, scenes = rb.LAST_SCENES
    names = list(models)
    theta = {nm: b3[nm]["pooled_mean"] for nm in names}
    # diagnosis: classes absent from a resample give NaN AP and drop out of the mean
    rng = np.random.default_rng(0)
    nb = len(boot["Det-S"])
    cls_scene = {c: {int(split["group"][str(f.index)]) for f in frames for b in f.boxes if b.cls == c} for c in classes}
    absent = {c: 0 for c in classes}
    draws = []
    for _ in range(nb):
        d = set(rng.integers(0, len(scenes), len(scenes)).tolist())
        present = {int(scenes[i]) for i in d}
        draws.append(present)
        for c in classes:
            absent[c] += not (cls_scene[c] & present)
    sb = "Standing-bottle"
    sb_absent = np.array([not (cls_scene[sb] & p) for p in draws])
    diag = {"bootstrap_mean_minus_point": {nm: float(boot[nm].mean() - theta[nm]) for nm in names},
            "share_resamples_class_absent": {c: absent[c] / nb for c in classes},
            "scenes_with_class": {c: len(v) for c, v in cls_scene.items()},
            "boot_mean_SB_absent_vs_present": {nm: [float(boot[nm][sb_absent].mean()) if sb_absent.any() else None,
                                                    float(boot[nm][~sb_absent].mean())] for nm in names}}
    # same resample draws as review_b (default_rng(0) inside b2_b3), so sb_absent above matches them

    def jackknife(nm):
        w0 = np.ones(len(frames))
        vals = []
        for s in scenes:
            w = w0.copy()
            w[scene == s] = 0
            vals.append(np.mean([np.nanmean([rb.ap_weighted(None, t, im, ng, w) for t, im, ng in arr]) for arr in prep[nm]]))
        return np.array(vals)

    jk = {nm: jackknife(nm) for nm in names}

    def intervals(b, th, j):
        pct = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        basic = [2 * th - pct[1], 2 * th - pct[0]]
        z0 = norm.ppf(np.clip(np.mean(b < th), 1e-6, 1 - 1e-6))
        jm = j.mean()
        a = np.sum((jm - j) ** 3) / (6 * np.sum((jm - j) ** 2) ** 1.5 + 1e-12)
        al = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (norm.ppf(0.025), norm.ppf(0.975))]
        bca = [float(np.percentile(b, 100 * al[0])), float(np.percentile(b, 100 * al[1]))]
        return {"point": th, "percentile": pct, "basic": basic, "bca": bca, "z0": float(z0), "accel": float(a),
                "share_boot_below_point": float(np.mean(b < th))}

    res = {"models": {nm: intervals(boot[nm], theta[nm], jk[nm]) for nm in names}, "diffs": {}}
    for nm in names[1:]:
        res["diffs"][f"{nm} - Det-S"] = intervals(boot[nm] - boot["Det-S"], theta[nm] - theta["Det-S"], jk[nm] - jk["Det-S"])
    res["diagnosis"] = diag
    res["note"] = ("Det-S = nested estimate; statistic = pooled mAP@0.5 averaged over 3 seeds; 2,000 scene resamples "
                   "(review_b.b2_b3, default_rng(0)); BCa acceleration from the scene jackknife (191 deletions)")
    save("bootstrap", res)
    for nm, v in res["models"].items():
        print(f"{nm:16s} point {100*v['point']:.1f}  pct {100*v['percentile'][0]:.1f}-{100*v['percentile'][1]:.1f}  "
              f"basic {100*v['basic'][0]:.1f}-{100*v['basic'][1]:.1f}  BCa {100*v['bca'][0]:.1f}-{100*v['bca'][1]:.1f}  "
              f"below {100*v['share_boot_below_point']:.0f}%")
    for nm, v in res["diffs"].items():
        print(f"{nm:24s} {100*v['point']:+.1f}  pct {100*v['percentile'][0]:+.1f}..{100*v['percentile'][1]:+.1f}  "
              f"basic {100*v['basic'][0]:+.1f}..{100*v['basic'][1]:+.1f}  BCa {100*v['bca'][0]:+.1f}..{100*v['bca'][1]:+.1f}")
    print(json.dumps(diag, indent=0)[:1500])


def cmd_bootclass(frames, classes, split):
    """Per-class bootstrap bias of nested Det-S (400 scene resamples, default_rng(1)): which classes drive the
    upward shift of the bootstrap distribution relative to the point estimate."""
    models = {"Det-S": (mr.pats("nested"), None, None, "pred_test.json")}
    with_models(models, rb.b2_b3, frames, classes, split, 400)
    prep = rb.LAST_PREP["Det-S"]
    scene, scenes = rb.LAST_SCENES
    rng = np.random.default_rng(1)
    sf = [np.where(scene == s)[0] for s in scenes]
    one = np.ones(len(frames))
    pt = np.array([[rb.ap_weighted(None, t, im, ng, one) for t, im, ng in arr] for arr in prep]).mean(0)
    bs = []
    for _ in range(400):
        w = np.zeros(len(frames))
        for d in rng.integers(0, len(scenes), len(scenes)):
            w[sf[d]] += 1
        bs.append(np.array([[rb.ap_weighted(None, t, im, ng, w) for t, im, ng in arr] for arr in prep]).mean(0))
    m = np.nanmean(np.array(bs), 0)
    res = {c: {"point": float(p), "boot_mean": float(b), "bias": float(b - p)} for c, p, b in zip(classes, pt, m)}
    save("bootstrap_per_class", res)
    for c, v in res.items():
        print(f"{c:16s} point {100*v['point']:5.1f}  boot mean {100*v['boot_mean']:5.1f}  bias {100*v['bias']:+5.1f}")


def cmd_supp(frames, classes, split):
    """YOLO11n rows: S3 per-fold mAP (seed means), S5 ncnn accuracy, S7 mAP at IoU 0.5..0.9 and 0.5:0.95."""
    n = len(classes)
    thr = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    res = {}
    for fam in ("yolo11_pretrained", "yolo11_scratch"):
        perfold, iou = [], []
        for s in range(3):
            P, G, pf = {}, {}, []
            for k in range(5):
                r = f"{fam}_s{s}_f{k}"
                g = fold_gt(frames, classes, k, 1.0)
                p = load_pred(ROOT / "runs" / r / "pred_test.json")
                pf.append(evaluate(p, g, n)[1])
                P.update(p)
                G.update(g)
            perfold.append(pf)
            iou.append([evaluate(P, G, n, t)[1] for t in thr])
        iou = np.array(iou)
        res[fam] = {"perfold_seedmean": np.array(perfold).mean(0).tolist(),
                    "map_at_iou": dict(zip([str(t) for t in thr[:9]], iou.mean(0)[:9].tolist())),
                    "map50_95": float(iou.mean(1).mean())}
    i8 = json.loads((ROOT / "bench" / "baselines" / "int8_ncnn.json").read_text())["accuracy_seed0"].get("yolo11n")
    res["ncnn_seed0"] = i8
    save("supp_yolo11", res)
    print(json.dumps(res, indent=0)[:1500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fixed", "twoclass", "leakage", "bootstrap", "bootclass", "supp"])
    a = ap.parse_args()
    frames = load_frames()
    classes = class_names(frames)
    split = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())
    {"fixed": cmd_fixed, "twoclass": cmd_twoclass, "leakage": cmd_leakage, "bootstrap": cmd_bootstrap,
     "bootclass": cmd_bootclass, "supp": cmd_supp}[a.what](frames, classes, split)


if __name__ == "__main__":
    main()
