"""Validation-fold predictions of the trained reference detectors (inference only, no training).

The test predictions (pred_test.json) were written at training time; choosing a score threshold
on the validation fold (bench/review_b) also needs predictions on fold (k+1) mod 5 of every run.
This loads each run's best.pt and predicts its validation fold with the same decoder settings as
at test time, writing runs/<run>/pred_val.json (native pixels, adapters format).

  uv run --extra baselines python -m sonar_edge.baselines.val_preds ssdlite              # laptop
  .venv-nanodet/bin/python src/sonar_edge/baselines/val_preds.py nanodet                 # server
YOLOv8n: bench/review_b/yolo_val.py in .venv-yolo (Ultralytics).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from sonar_edge.baselines.adapters import save_pred  # noqa: E402
from sonar_edge.baselines.ssdlite import SCALE, BoxDataset  # noqa: E402
from sonar_edge.data import class_names, load_frames  # noqa: E402
from sonar_edge.split import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["ssdlite", "nanodet"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = load_frames()
    classes = class_names(frames)
    for seed in args.seeds:
        for k in args.folds:
            run = ROOT / "runs" / (f"ssdlite_s{seed}_f{k}" if args.family == "ssdlite" else f"nanodet_pretrained_s{seed}_f{k}")
            if (run / "pred_val.json").exists() and not args.force:
                print(f"skip {run.name}", flush=True)
                continue
            v = (k + 1) % 5
            split = load_split(k, v)
            ds = BoxDataset([f for f in frames if split[f.index] == "val"], classes, 8, SCALE, train=False, seed=seed,
                            aug="strong")
            ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            if args.family == "ssdlite":
                from sonar_edge.baselines.ssdlite import make_model, predict
                model = make_model(len(classes), False)
                model.load_state_dict(ck["model"])
                pred = predict(model.to(device), ds, device)
            else:
                from sonar_edge.baselines.nanodet_run import build, predict
                model = build(len(classes), False)
                model.load_state_dict(ck["model"])
                pred = predict(model.to(device), ds, device, len(classes))
            save_pred(pred, run / "pred_val.json")
            print(f"{run.name}: val fold {v}, {len(pred)} frames", flush=True)


if __name__ == "__main__":
    main()
