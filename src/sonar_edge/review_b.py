"""Analyses of existing predictions requested by the internal review (no retraining).

B1  Object classification and the microplastic-source task WITH false positives. For every run
    (model, seed, test fold k) one score threshold is chosen on the run's validation fold
    (k+1) mod 5 only: the threshold that maximizes detection F1 = 2TP / (2TP + FP + FN) at
    IoU 0.5 over all 11 classes, detections matched to ground truth as in the VOC evaluator
    (metrics.average_precision: per class, in descending score order, to the GT box of highest
    IoU if >= 0.5 and not yet taken). The test fold is then re-scored with only the detections
    at or above that threshold: classification of the annotated objects (gt_cls), the
    microplastic-source task (material, task a), and detection precision, recall and false
    positives per frame (class-aware FP = unmatched detection; background FP = detection with
    IoU < 0.5 to every GT box of any class). Counts pooled over the five test folds per seed;
    mean +- sd over seeds.
B2  95% bootstrap intervals of pooled mAP@0.5 and of paired differences, resampling SCENES
    (splits/scene_folds_v1.json "group") with replacement, 2,000 resamples. In each resample
    the mAP of each seed is computed and averaged over the three seeds (the paper's reported
    quantity), and differences are taken between these seed means. Plus debris-only mAP
    (10 classes, Wall excluded), pooled and per fold.
B3  Pooled mAP against the mean of per-fold mAPs, and paired differences on both bases.
B4  River recordings (bench/dans/summary.json, Det-S at p >= 0.3): frames, frames with a
    detection, detections per frame by class, control recordings separately.

  uv run python -m sonar_edge.review_b          # writes bench/review_b/*.json
"""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from .cv import fold_gt, load_pred
from .data import class_names, load_frames
from .gt_cls import classify_boxes
from .material import binary_scores, group_of
from .mcnn_cv import scores
from .metrics import evaluate, iou

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench" / "review_b"

# model -> (per-seed run name pattern, test file for B1, val file, test file for mAP (paper's fp32 basis))
MODELS = {
    "Det-S": (["small_360_cv_f{k}", "small_360_s1_cv_f{k}", "small_360_s2_cv_f{k}"],
              "pred_test_pi4.json", "pred_val_int8.json", "pred_test.json"),
    "Det-W": (["small_wide_360_cv_f{k}", "small_wide_360_s1_cv_f{k}", "small_wide_360_s2_cv_f{k}"],
              "pred_test_pi4.json", "pred_val_int8.json", "pred_test.json"),
    "YOLOv8n": ([f"yolo_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json", "pred_test.json"),
    "SSDLite": ([f"ssdlite_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json", "pred_test.json"),
    "NanoDet-Plus-m": ([f"nanodet_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json",
                       "pred_test.json"),
}


def run_scale(run):
    """Working scale of a run's prediction files: Det-S/Det-W predict at their input scale (4/3);
    the reference detectors' files are in native pixels (adapters format) whatever best.pt stores."""
    if run.removeprefix("loose_").startswith(("yolo", "ssdlite", "nanodet")):
        return 1.0
    return float(torch.load(ROOT / "runs" / run / "best.pt", map_location="cpu", weights_only=False)["scale"])


def match(pred, gt, n_classes):
    """VOC matching as metrics.average_precision. -> list of (score, cls, tp, img, bg_fp) and GT count."""
    out = []
    for c in range(n_classes):
        dets = [(img, d[1], d[2:]) for img, ds in pred.items() for d in ds if d[0] == c]
        order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
        used = {}
        for i in order:
            img, s, box = dets[i]
            g = [b[1:] for b in gt.get(img, []) if b[0] == c]
            best, bj = 0.0, -1
            for j, gb in enumerate(g):
                o = iou(box, gb)
                if o > best:
                    best, bj = o, j
            u = used.setdefault(img, set())
            tp = best >= 0.5 and bj not in u
            if tp:
                u.add(bj)
            bg = max((iou(box, b[1:]) for b in gt.get(img, [])), default=0.0) < 0.5
            out.append((s, c, int(tp), img, int(bg)))
    return out, sum(len(v) for v in gt.values())


def best_threshold(pred, gt, n_classes):
    m, n_gt = match(pred, gt, n_classes)
    if not m:
        return 1.0
    s = np.array([x[0] for x in m])
    tp = np.array([x[2] for x in m])
    o = np.argsort(-s, kind="stable")
    s, tp = s[o], tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    f1 = 2 * ctp / (2 * ctp + cfp + (n_gt - ctp))
    last = np.r_[s[1:] != s[:-1], True]               # only cut between distinct scores
    i = int(np.argmax(np.where(last, f1, -1)))
    return float(s[i])


def above(pred, thr):
    return {img: [d for d in ds if d[1] >= thr] for img, ds in pred.items()}


def b1(frames, classes):
    n = len(classes)
    wall = classes.index("Wall")
    obj = [c for c in classes if c != "Wall"]
    remap = np.array([obj.index(c) if c != "Wall" else len(obj) for c in classes] + [-1])
    grp = np.array([-2 if group_of(c) is None else group_of(c) for c in classes])
    res = {}
    for name, (pats, ftest, fval, _) in MODELS.items():
        seeds = []
        for pat in pats:
            yt_a, yp_a, tg_a, pg_a, thr_a = [], [], [], [], []
            tp = fp = bg = ngt = nfr = 0
            for k in range(5):
                run = pat.format(k=k)
                sc = run_scale(run)
                gv = fold_gt(frames, classes, (k + 1) % 5, sc)
                gtst = fold_gt(frames, classes, k, sc)
                thr = best_threshold(load_pred(ROOT / "runs" / run / fval), gv, n)
                pt = above(load_pred(ROOT / "runs" / run / ftest), thr)
                thr_a.append(thr)
                yt, yp = classify_boxes(pt, gtst, wall)
                yt_a.append(remap[yt])
                yp_a.append(remap[yp])
                keep = grp[yt] >= 0
                tg_a.append(grp[yt[keep]])
                p = np.where(yp[keep] < 0, -1, grp[np.maximum(yp[keep], 0)])
                pg_a.append(np.where(p < 0, -1, p))
                m, g = match(pt, gtst, n)
                tp += sum(x[2] for x in m)
                fp += sum(1 - x[2] for x in m)
                bg += sum(x[4] for x in m)
                ngt += g
                nfr += len(gtst)
            yt, yp = np.concatenate(yt_a), np.concatenate(yp_a)
            acc, mf1, _ = scores(yt, yp, len(obj))
            mp = binary_scores(np.concatenate(tg_a), np.concatenate(pg_a))
            seeds.append({"thresholds": thr_a, "acc": acc, "macro_f1": mf1, "missed": float(np.mean(yp == -1)),
                          "micro_recall": mp["micro_recall"], "micro_precision": mp["micro_precision"],
                          "micro_f1": mp["micro_f1"], "micro_acc": mp["acc"], "other_recall": mp["other_recall"],
                          "det_precision": tp / max(tp + fp, 1), "det_recall": tp / ngt,
                          "fp_per_frame": fp / nfr, "bg_fp_per_frame": bg / nfr, "frames": nfr})
        keys = [k for k in seeds[0] if k not in ("thresholds", "frames")]
        res[name] = {"per_seed": seeds,
                     **{k: {"mean": float(np.mean([s[k] for s in seeds])), "sd": float(np.std([s[k] for s in seeds], ddof=1))}
                        for k in keys},
                     "threshold_range": [float(min(min(s["thresholds"]) for s in seeds)),
                                         float(max(max(s["thresholds"]) for s in seeds))]}
        r = res[name]
        print(f"B1 {name:15s} thr {r['threshold_range'][0]:.3f}-{r['threshold_range'][1]:.3f}  acc {100*r['acc']['mean']:.1f}  "
              f"mF1 {100*r['macro_f1']['mean']:.1f}  missed {100*r['missed']['mean']:.1f}  microF1 {100*r['micro_f1']['mean']:.1f} "
              f"(R {100*r['micro_recall']['mean']:.1f} P {100*r['micro_precision']['mean']:.1f})  det P {100*r['det_precision']['mean']:.1f} "
              f"R {100*r['det_recall']['mean']:.1f}  FP/frame {r['fp_per_frame']['mean']:.2f} (bg {r['bg_fp_per_frame']['mean']:.2f})",
              flush=True)
    return res


def ap_weighted(score, tp, img, ngt_img, w):
    """All-point AP with image multiplicities w (detections given in global score order)."""
    npos = float(np.sum(w * ngt_img))
    if npos == 0:
        return np.nan
    ww = w[img]
    ctp, cfp = np.cumsum(ww * tp), np.cumsum(ww * (1 - tp))
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.r_[0, rec, 1]
    mpre = np.maximum.accumulate(np.r_[0, prec, 0][::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def b2_b3(frames, classes, split, n_boot=2000, seed=0):
    n = len(classes)
    wall = classes.index("Wall")
    idx_of = {f.index: i for i, f in enumerate(frames)}
    scene = np.array([int(split["group"][str(f.index)]) for f in frames])
    scenes = np.unique(scene)
    prep, b3 = {}, {}
    for name, (pats, _, _, fmap) in MODELS.items():
        per_seed, pooled, perfold, deb_pooled, deb_perfold = [], [], [], [], []
        for pat in pats:
            pred, gt, fold_maps, fold_deb = {}, {}, [], []
            for k in range(5):
                run = pat.format(k=k)
                sc = run_scale(run)
                p, g = load_pred(ROOT / "runs" / run / fmap), fold_gt(frames, classes, k, sc)
                p = {i: [(d[0], d[1], *(v * sc for v in d[2:])) for d in ds] for i, ds in p.items()}  # native px
                g = {i: [(b[0], *(v * sc for v in b[1:])) for b in bs] for i, bs in g.items()}
                aps, m = evaluate(p, g, n)
                fold_maps.append(m)
                fold_deb.append(float(np.nanmean(np.delete(aps, wall))))
                pred.update(p)
                gt.update(g)
            aps, m = evaluate(pred, gt, n)
            pooled.append(m)
            deb_pooled.append(float(np.nanmean(np.delete(aps, wall))))
            perfold.append(fold_maps)
            deb_perfold.append(fold_deb)
            mt, _ = match(pred, gt, n)
            cls_arrays = []
            for c in range(n):
                sel = [x for x in mt if x[1] == c]
                o = np.argsort(-np.array([x[0] for x in sel]), kind="stable")
                ng = np.zeros(len(frames))
                for img, bs in gt.items():
                    ng[idx_of[img]] = sum(1 for b in bs if b[0] == c)
                cls_arrays.append((np.array([sel[i][2] for i in o], float), np.array([idx_of[sel[i][3]] for i in o], int), ng))
            chk = float(np.nanmean([ap_weighted(None, t, im, ng, np.ones(len(frames))) for t, im, ng in cls_arrays]))
            assert abs(chk - m) < 1e-9, (name, chk, m)
            per_seed.append(cls_arrays)
        prep[name] = per_seed
        pf = np.array(perfold)
        b3[name] = {"pooled_mean": float(np.mean(pooled)), "pooled_per_seed": pooled,
                    "perfold_mean": float(pf.mean()), "perfold": pf.tolist(),
                    "debris_pooled_mean": float(np.mean(deb_pooled)), "debris_pooled_sd": float(np.std(deb_pooled, ddof=1)),
                    "debris_perfold_mean": float(np.mean(deb_perfold)), "debris_perfold": np.array(deb_perfold).mean(0).tolist()}
    names = list(MODELS)
    for name in names[1:]:
        d_pool = np.array(b3[name]["pooled_per_seed"]) - np.array(b3["Det-S"]["pooled_per_seed"])
        d_fold = np.array(b3[name]["perfold"]) - np.array(b3["Det-S"]["perfold"])
        b3[name]["diff_vs_DetS_pooled"] = float(d_pool.mean())
        b3[name]["diff_vs_DetS_perfold_pairs"] = {"mean": float(d_fold.mean()), "sd": float(d_fold.std(ddof=1)),
                                                 "wins": int((d_fold > 0).sum())}
    # bootstrap over scenes
    rng = np.random.default_rng(seed)
    scene_frames = [np.where(scene == s)[0] for s in scenes]
    boot = {nm: [] for nm in names}
    for _ in range(n_boot):
        draw = rng.integers(0, len(scenes), len(scenes))
        w = np.zeros(len(frames))
        for d in draw:
            w[scene_frames[d]] += 1
        for nm in names:
            boot[nm].append(np.mean([np.nanmean([ap_weighted(None, t, im, ng, w) for t, im, ng in arr])
                                     for arr in prep[nm]]))
    boot = {k: np.array(v) for k, v in boot.items()}
    global LAST_BOOT, LAST_PREP, LAST_SCENES  # kept for later analyses (review2); outputs unchanged
    LAST_BOOT, LAST_PREP, LAST_SCENES = boot, prep, (scene, scenes)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    b2 = {"n_boot": n_boot, "unit": f"scenes ({len(scenes)})", "statistic": "pooled mAP@0.5 averaged over 3 seeds",
          "models": {nm: {"map": b3[nm]["pooled_mean"], "ci95": ci(boot[nm])} for nm in names},
          "diffs": {f"{nm} - Det-S": {"diff": b3[nm]["pooled_mean"] - b3["Det-S"]["pooled_mean"],
                                      "ci95": ci(boot[nm] - boot["Det-S"])} for nm in names[1:]}}
    for nm in names:
        print(f"B2 {nm:15s} mAP {100*b2['models'][nm]['map']:.1f} CI {100*b2['models'][nm]['ci95'][0]:.1f}-"
              f"{100*b2['models'][nm]['ci95'][1]:.1f}  debris-only pooled {100*b3[nm]['debris_pooled_mean']:.1f}  "
              f"per-fold mean {100*b3[nm]['perfold_mean']:.1f}", flush=True)
    for k, v in b2["diffs"].items():
        print(f"B2 {k:25s} {100*v['diff']:+.1f} CI {100*v['ci95'][0]:+.1f} to {100*v['ci95'][1]:+.1f}", flush=True)
    return b2, b3


def b4():
    s = json.loads((ROOT / "bench" / "dans" / "summary.json").read_text())
    tot = {"frames": 0, "frames_with_det": 0, "dets": 0.0}
    by_cls, ctrl, rec = {}, {}, []
    for name, v in s.items():
        m = v["small360"]
        d = sum(m["dets_per_frame"].values()) * m["frames"]
        rec.append({"recording": name, "frames": m["frames"], "frames_with_det": m["frames_with_det"],
                    "dets_per_frame": sum(m["dets_per_frame"].values())})
        tgt = ctrl if "control" in name.lower() else tot
        if tgt is ctrl and not ctrl:
            ctrl.update(frames=0, frames_with_det=0, dets=0.0)
        tgt["frames"] += m["frames"]
        tgt["frames_with_det"] += m["frames_with_det"]
        tgt["dets"] += d
        if tgt is tot:
            for c, x in m["dets_per_frame"].items():
                by_cls[c] = by_cls.get(c, 0.0) + x * m["frames"]
    out = {"model": "Det-S (small360), C pipeline, p >= 0.3", "recordings": len(s),
           "non_control": {**tot, "frac_frames_with_det": tot["frames_with_det"] / tot["frames"],
                           "dets_per_frame": tot["dets"] / tot["frames"],
                           "dets_per_frame_by_class": {c: x / tot["frames"] for c, x in sorted(by_cls.items(), key=lambda t: -t[1])}},
           "control": {**ctrl, "frac_frames_with_det": ctrl["frames_with_det"] / ctrl["frames"],
                       "dets_per_frame": ctrl["dets"] / ctrl["frames"],
                       "recordings": [r["recording"] for r in rec if "control" in r["recording"].lower()]},
           "per_recording": rec,
           "recordings_with_det_in_over_half_of_frames": sum(r["frames_with_det"] > r["frames"] / 2 for r in rec),
           "recordings_without_any_det": sum(r["frames_with_det"] == 0 for r in rec),
           "note": "aggregates at p >= 0.3 only; per-detection scores were not saved, so score bands need a rerun"}
    print("B4", json.dumps({k: v for k, v in out.items() if k not in ("per_recording",)}, indent=1)[:1500], flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    classes = class_names(frames)
    split = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())
    (OUT / "b4_river.json").write_text(json.dumps(b4(), indent=1))
    (OUT / "b1_threshold_rescore.json").write_text(json.dumps(b1(frames, classes), indent=1))
    b2, b3 = b2_b3(frames, classes, split)
    (OUT / "b2_bootstrap.json").write_text(json.dumps(b2, indent=1))
    (OUT / "b3_pooled_vs_perfold.json").write_text(json.dumps(b3, indent=1))


if __name__ == "__main__":
    main()
