"""M11 selection, section 4 of docs/M11-accuracy-plan.md. Run only after every run of C0-C7 exists.

  uv run python select_m11.py               # selection + full report -> bench/m11/selection.json
  uv run python select_m11.py --self-test   # plumbing check: every candidate = C0, prints C0 only

1. Score of candidate c for outer fold k = mean over seeds 0 1 2 of the best-epoch validation mAP
   (results.json["val"]["map"], fold (k+1) mod 5).
2. Per fold k: highest score; candidates within 0.5 points of the best are tied; among tied, fewer
   MACs, then lower ID.
3. Nested estimate: pooled test mAP over the five test folds, fold k from the candidate selected
   for k, per seed; mean +- sd over seeds; paired difference from C0 over the 15 fold-seed pairs.
4. Model to deploy: highest mean score over the five folds, same tie rule; quoted with the nested
   estimate of 3, not its own test score.
5. Test results of every candidate in full.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sonar_edge.cv import fold_gt, load_pred, pool
from sonar_edge.data import class_names, load_frames
from sonar_edge.metrics import evaluate
from sonar_edge.model import Detector, macs

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
K = 5
TIE = 0.005  # 0.5 points of mAP (maps are stored as fractions)

CANDIDATES = [  # ID, description, run prefix per seed 0 1 2
    ("C0", "Det-S baseline", ["small_360_cv", "small_360_s1_cv", "small_360_s2_cv"]),
    ("C1", "EMA of weights", [f"m11_c1_ema_s{s}_cv" for s in SEEDS]),
    ("C2", "copy-paste + repeat-factor sampling", [f"m11_c2_cp_s{s}_cv" for s in SEEDS]),
    ("C3", "distillation from Det-W", [f"m11_c3_kd_s{s}_cv" for s in SEEDS]),
    ("C4", "TTF box loss", [f"m11_c4_box_s{s}_cv" for s in SEEDS]),
    ("C5", "small @ 480x320", ["small_480_cv", "small_480_s1_cv", "small_480_s2_cv"]),
    ("C6", "small48 @ 360x240", ["small48_360_cv", "small48_360_s1_cv", "small48_360_s2_cv"]),
    ("C7", "C1 + C2 + C3 + C4", [f"m11_c7_all_s{s}_cv" for s in SEEDS]),
]


def run_dir(prefix, k):
    return ROOT / "runs" / f"{prefix}_f{k}"


def results(prefix, k):
    return json.loads((run_dir(prefix, k) / "results.json").read_text())


def cost(prefix):
    ck = torch.load(run_dir(prefix, 0) / "best.pt", map_location="cpu", weights_only=False)
    m = Detector(config=ck["config"], seg=ck.get("seg", False), seg_up=ck.get("seg_up", 1))
    h, w = int(round(480 / ck["scale"])), int(round(320 / ck["scale"]))
    return macs(m, h, w), ck["scale"]


def pick(scores, mac, order):
    """Highest score; within TIE of the best -> fewer MACs, then lower ID (list order)."""
    best = max(scores.values())
    tied = [c for c in order if best - scores[c] <= TIE]
    return min(tied, key=lambda c: (mac[c], order.index(c))), tied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    cands = [(i, d, list(CANDIDATES[0][2]) if args.self_test else p) for i, d, p in CANDIDATES]
    order = [c[0] for c in cands]
    prefixes = {c: p for c, _, p in cands}
    missing = [f"{p}_f{k}" for c in order for p in prefixes[c] for k in range(K)
               if not (run_dir(p, k) / "results.json").exists() or not (run_dir(p, k) / "pred_test.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} runs missing, selection not run: " + ", ".join(missing[:10]))

    frames = load_frames()
    classes = class_names(frames)
    mac, scale = {}, {}
    for c in order:
        cs = {cost(p) for p in prefixes[c]}
        assert len(cs) == 1, f"{c}: seeds differ in cost/scale {cs}"
        mac[c], scale[c] = cs.pop()
    gts = {(c, k): fold_gt(frames, classes, k, scale[c]) for c in order for k in range(K)}

    # 1-2. validation scores and per-fold selection
    score = {c: [float(np.mean([results(p, k)["val"]["map"] for p in prefixes[c]])) for k in range(K)] for c in order}
    sel, ties = [], []
    for k in range(K):
        s, t = pick({c: score[c][k] for c in order}, mac, order)
        sel.append(s)
        ties.append(t)
    # 4. model to deploy
    mean_score = {c: float(np.mean(score[c])) for c in order}
    deploy, deploy_tied = pick(mean_score, mac, order)

    # test side (computed only now, after the choices above are fixed)
    def pooled(cs_per_fold, seed_i):
        preds = [load_pred(run_dir(prefixes[c][seed_i], k) / "pred_test.json") for k, c in enumerate(cs_per_fold)]
        g = [gts[(c, k)] for k, c in enumerate(cs_per_fold)]
        aps, m = pool(preds, g, len(classes))
        return aps, m

    fold_map = {c: np.array([[results(p, k)["test"]["map"] for k in range(K)] for p in prefixes[c]]) for c in order}
    # 3. nested estimate
    nested_seed = [pooled(sel, i)[1] for i in range(len(SEEDS))]
    nested_fold = np.array([[fold_map[sel[k]][i, k] for k in range(K)] for i in range(len(SEEDS))])
    d = (nested_fold - fold_map["C0"]).ravel()
    nested = {"selected_per_fold": sel, "tied_per_fold": ties, "map_pooled_per_seed": nested_seed,
              "map_pooled_mean": float(np.mean(nested_seed)), "map_pooled_sd": float(np.std(nested_seed, ddof=1)),
              "paired_vs_C0": {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "better": int((d > 0).sum()),
                               "pairs": int(d.size)}}

    if args.self_test:
        c0 = [pooled(["C0"] * K, i)[1] for i in range(len(SEEDS))]
        assert np.allclose(nested_seed, c0) and np.allclose(d, 0)
        print("self-test ok: nested estimate with every candidate = C0 reproduces C0, pooled mAP per seed "
              + " ".join(f"{100 * m:.1f}" for m in c0) + f", mean {100 * np.mean(c0):.1f}")
        return

    # 5. every candidate
    table = {}
    for c, desc, _ in cands:
        per_seed = [pooled([c] * K, i) for i in range(len(SEEDS))]
        m = [x[1] for x in per_seed]
        ap_c = np.nanmean(np.array([x[0] for x in per_seed]), 0)
        dd = (fold_map[c] - fold_map["C0"]).ravel()
        table[c] = {"description": desc, "macs": mac[c], "val_score_per_fold": score[c], "val_score_mean": mean_score[c],
                    "map_pooled_per_seed": m, "map_pooled_mean": float(np.mean(m)), "map_pooled_sd": float(np.std(m, ddof=1)),
                    "ap_pooled_mean": dict(zip(classes, map(float, ap_c))),
                    "paired_vs_C0": {"mean": float(dd.mean()), "sd": float(dd.std(ddof=1)) if c != "C0" else 0.0,
                                     "better": int((dd > 0).sum()), "pairs": int(dd.size)}}

    print("Validation scores (mean over seeds, mAP@0.5 %), per outer fold k (validation fold k+1):")
    print(f"{'':4s}{'MACs':>8s}" + "".join(f"{'k=' + str(k):>8s}" for k in range(K)) + f"{'mean':>8s}")
    for c in order:
        print(f"{c:4s}{mac[c] / 1e6:7.1f}M" + "".join(f"{100 * x:8.1f}" for x in score[c]) + f"{100 * mean_score[c]:8.1f}")
    print("selected per fold: " + " ".join(f"k{k}:{s}" + (f"(tied {','.join(t)})" if len(t) > 1 else "")
                                           for k, (s, t) in enumerate(zip(sel, ties))))
    print(f"model to deploy: {deploy}" + (f" (tied {','.join(deploy_tied)})" if len(deploy_tied) > 1 else ""))
    p = nested["paired_vs_C0"]
    print(f"\nNESTED ESTIMATE (accuracy of the procedure): pooled test mAP {100 * nested['map_pooled_mean']:.1f} "
          f"+- {100 * nested['map_pooled_sd']:.1f}; vs C0 {100 * p['mean']:+.1f} +- {100 * p['sd']:.1f} "
          f"({p['better']}/{p['pairs']} pairs better)")
    print("\nTest results of every candidate (pooled mAP@0.5 %, mean +- sd over seeds; paired vs C0 over 15 pairs):")
    for c in order:
        t, q = table[c], table[c]["paired_vs_C0"]
        print(f"{c:4s}{t['description']:38s}{100 * t['map_pooled_mean']:6.1f} +- {100 * t['map_pooled_sd']:3.1f}"
              f"   {100 * q['mean']:+5.1f} +- {100 * q['sd']:3.1f} ({q['better']:2d}/15)")
    print(f"\n{'class (pooled AP)':18s}" + "".join(f"{c:>7s}" for c in order))
    for cl in classes:
        print(f"{cl:18s}" + "".join(f"{100 * table[c]['ap_pooled_mean'][cl]:7.1f}" for c in order))
    out = ROOT / "bench" / "m11"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"plan": "docs/M11-accuracy-plan.md", "tie_points": 100 * TIE,
                                                    "selected_per_fold": sel, "deploy": deploy, "deploy_tied": deploy_tied,
                                                    "nested": nested, "candidates": table}, indent=1))
    print(f"wrote {(out / 'selection.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
