"""Object-level detection at the operating point (JOE, Sibel Hoca's review, 2026-12-21).

Question: a vehicle sees each debris object in several consecutive frames. At the operating point
(one score threshold per run, chosen on the run's validation fold to maximize detection F1, as in
Table IV / review_b B1), what share of the physical objects is found in at least one frame of its scene?

Object instances: within each reconstructed scene (splits/scene_folds_v1.json "group"; frames of a scene
have matching box layouts by construction), annotated non-Wall boxes of different frames are linked when
they have the same class and IoU >= 0.5 and are each other's best match; connected chains are one object
instance. A box of a test frame counts as
  detected: some detection above the threshold overlaps it with IoU >= 0.5 (any class), and
  correct:  the highest-scoring such detection has the box's class (the Table IV rule).
Per object: found in >= 1 of its frames, and in >= half of its frames. Per frame: share of boxes.
Three seeds, pooled over the five test folds per seed; mean +- sd over seeds. Single-frame scenes
(one chance only) reported separately.

  uv run python bench/object_level/object_level.py      # -> bench/object_level/object_level.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sonar_edge import m11_report as mr  # noqa: E402
from sonar_edge import review_b as rb  # noqa: E402
from sonar_edge.cv import fold_gt, load_pred  # noqa: E402
from sonar_edge.data import class_names, load_frames  # noqa: E402
from sonar_edge.metrics import iou  # noqa: E402

SPLIT = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())


def models():
    return {
        "Det-S (refined, equal-cost nested)": ([mr.FoldRuns(mr.runs_of("nested_eq", s)) for s in range(3)],
                                               "pred_test_int8.json", "pred_val_int8.json"),
        "Det-W (refined)": ([f"m12_detw_ref_s{s}_cv_f{{k}}" for s in range(3)],
                            "pred_test_int8.json", "pred_val_int8.json"),
        "YOLOv8n": ([f"yolo_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json"),
        "YOLO11n": ([f"yolo11_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json"),
        "SSDLite": ([f"ssdlite_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json"),
        "NanoDet-Plus-m": ([f"nanodet_pretrained_s{s}_f{{k}}" for s in range(3)], "pred_test.json", "pred_val.json"),
    }


def object_instances(frames, classes):
    """-> dict (frame index, box position) -> object id, and object id -> scene size (frames)."""
    wall = classes.index("Wall")
    by_scene = defaultdict(list)
    for f in frames:
        by_scene[int(SPLIT["group"][str(f.index)])].append(f)
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    boxes = {}
    for f in frames:
        for j, b in enumerate(f.boxes):
            if b.cls == "Wall":
                continue
            key = (f.index, j)
            parent[key] = key
            boxes[key] = (b.cls, (b.x, b.y, b.x + b.w, b.y + b.h))
    for fs in by_scene.values():
        for i in range(len(fs)):
            for k in range(i + 1, len(fs)):
                a = [(j, boxes[(fs[i].index, j)]) for j in range(len(fs[i].boxes)) if (fs[i].index, j) in boxes]
                b = [(j, boxes[(fs[k].index, j)]) for j in range(len(fs[k].boxes)) if (fs[k].index, j) in boxes]
                best_ab = {ja: max(((iou(ba[1], bb[1]), jb) for jb, bb in b if bb[0] == ba[0]), default=(0, None))
                           for ja, ba in a}
                best_ba = {jb: max(((iou(bb[1], ba[1]), ja) for ja, ba in a if ba[0] == bb[0]), default=(0, None))
                           for jb, bb in b}
                for ja, (v, jb) in best_ab.items():
                    if jb is not None and v >= 0.5 and best_ba[jb][1] == ja:
                        ra, rb_ = find((fs[i].index, ja)), find((fs[k].index, jb))
                        if ra != rb_:
                            parent[ra] = rb_
    obj = {key: find(key) for key in boxes}
    size = {int(SPLIT["group"][str(f.index)]): len(fs) for fs in by_scene.values() for f in fs}
    scene_of = {f.index: int(SPLIT["group"][str(f.index)]) for f in frames}
    _ = wall
    return obj, size, scene_of


def score_seed(frames, classes, pat, ftest, fval, obj, size, scene_of):
    n = len(classes)
    cidx = {c: i for i, c in enumerate(classes)}
    det, cor = defaultdict(list), defaultdict(list)   # object id -> per-frame flags
    for k in range(5):
        run = pat.format(k=k)
        sc = rb.run_scale(run)
        gv = fold_gt(frames, classes, (k + 1) % 5, sc)
        thr = rb.best_threshold(load_pred(ROOT / "runs" / run / fval), gv, n)
        pt = rb.above(load_pred(ROOT / "runs" / run / ftest), thr)
        test_frames = [f for f in frames if SPLIT["fold"][str(f.index)] == k]
        for f in test_frames:
            dets = pt.get(f.index, [])
            for j, b in enumerate(f.boxes):
                key = (f.index, j)
                if key not in obj:
                    continue
                g = (b.x / sc, b.y / sc, (b.x + b.w) / sc, (b.y + b.h) / sc)
                hits = [(d[1], d[0]) for d in dets if iou(d[2:], g) >= 0.5]
                det[obj[key]].append(bool(hits))
                cor[obj[key]].append(bool(hits) and max(hits)[1] == cidx[b.cls])
    out = {}
    for name, flags in (("detected", det), ("correct", cor)):
        multi = [v for o, v in flags.items() if size[scene_of[o[0]]] > 1]
        single = [v for o, v in flags.items() if size[scene_of[o[0]]] == 1]
        allf = [x for v in flags.values() for x in v]
        out[name] = {
            "per_frame": float(np.mean(allf)),
            "objects_any": float(np.mean([any(v) for v in flags.values()])),
            "objects_half": float(np.mean([np.mean(v) >= 0.5 for v in flags.values()])),
            "multi_frame_objects_any": float(np.mean([any(v) for v in multi])),
            "multi_frame_objects_half": float(np.mean([np.mean(v) >= 0.5 for v in multi])),
            "single_frame_objects": float(np.mean([v[0] for v in single])) if single else None,
        }
    out["n_objects"] = len(det)
    out["n_multi"] = sum(1 for o in det if size[scene_of[o[0]]] > 1)
    out["n_single"] = sum(1 for o in det if size[scene_of[o[0]]] == 1)
    out["n_boxes"] = sum(len(v) for v in det.values())
    out["frames_per_multi_object_median"] = float(np.median([len(v) for o, v in det.items()
                                                             if size[scene_of[o[0]]] > 1]))
    return out


def main():
    frames = load_frames()
    classes = class_names(frames)
    obj, size, scene_of = object_instances(frames, classes)
    res = {"definition": __doc__.split("Object instances:")[1].split("  uv run")[0].strip(), "models": {}}
    for name, (pats, ftest, fval) in models().items():
        seeds = [score_seed(frames, classes, p, ftest, fval, obj, size, scene_of) for p in pats]
        agg = {"n_objects": seeds[0]["n_objects"], "n_multi": seeds[0]["n_multi"], "n_single": seeds[0]["n_single"],
               "n_boxes": seeds[0]["n_boxes"], "frames_per_multi_object_median": seeds[0]["frames_per_multi_object_median"]}
        for crit in ("detected", "correct"):
            agg[crit] = {}
            for m in seeds[0][crit]:
                v = [s[crit][m] for s in seeds if s[crit][m] is not None]
                agg[crit][m] = [100 * float(np.mean(v)), 100 * float(np.std(v, ddof=1))]
        res["models"][name] = agg
        d, c = agg["detected"], agg["correct"]
        print(f"{name:36s} frame {d['per_frame'][0]:.1f}  obj>=1 {d['objects_any'][0]:.1f}+-{d['objects_any'][1]:.1f}  "
              f"obj>=half {d['objects_half'][0]:.1f}  multi>=1 {d['multi_frame_objects_any'][0]:.1f}  "
              f"single {d['single_frame_objects'][0]:.1f} | correct frame {c['per_frame'][0]:.1f} obj>=1 "
              f"{c['objects_any'][0]:.1f}  (objects {agg['n_objects']}, multi {agg['n_multi']}, single {agg['n_single']})")
    (ROOT / "bench" / "object_level" / "object_level.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
