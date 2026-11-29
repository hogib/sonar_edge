"""Validation-fold predictions of the trained YOLOv8n runs (inference only), same decoder settings as
yolo_run.py's test predictions (imgsz 384, conf 0.001, NMS IoU 0.7, max 100), native pixels ->
runs/<prefix>_s<seed>_f<k>/pred_val.json. Runs in .venv-yolo:
  .venv-yolo/bin/python bench/review_b/yolo_val.py                     # YOLOv8n (prefix yolo_pretrained)
  .venv-yolo/bin/python bench/review_b/yolo_val.py yolo11_pretrained   # YOLO11n
  .venv-yolo/bin/python bench/review_b/yolo_val.py yolopico_scratch    # YOLOv8-pico (scratch only)
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "baselines" / "yolo"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "yolo_pretrained"
for seed in (0, 1, 2):
    for k in range(5):
        run = ROOT / "runs" / f"{PREFIX}_s{seed}_f{k}"
        if (run / "pred_val.json").exists():
            continue
        model = YOLO(str(run / "weights" / "best.pt"))
        val = [l for l in (DATA / f"fold{k}_val.txt").read_text().split("\n") if l]
        pred = {}
        for r in model.predict(source=val, imgsz=384, conf=0.001, iou=0.7, max_det=100, stream=True, verbose=False,
                               device=0):
            b = r.boxes
            pred[str(int(Path(r.path).stem))] = [[int(c), float(s), *map(float, xy)]
                                                for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]
        (run / "pred_val.json").write_text(json.dumps(pred))
        print(run.name, len(pred), flush=True)
