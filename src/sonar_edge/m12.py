"""M12 (review 2): grouping sensitivity and refined Det-W. See docs/M12-review2-checks.md.

  uv run python -m sonar_edge.m12 loose          # build splits/scene_folds_loose_v1.json + grouping stats
  uv run python -m sonar_edge.m12 report         # score all M12 runs -> bench/m12/report.json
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


if __name__ == "__main__":
    {"loose": cmd_loose}[sys.argv[1]]()
