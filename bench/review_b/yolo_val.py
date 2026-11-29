"""Validation-fold predictions of the trained YOLOv8n runs (inference only), same decoder settings as
yolo_run.py's test predictions (imgsz 384, conf 0.001, NMS IoU 0.7, max 100), native pixels ->
runs/yolo_pretrained_s<seed>_f<k>/pred_val.json. Runs in .venv-yolo:
  .venv-yolo/bin/python bench/review_b/yolo_val.py
"""
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "baselines" / "yolo"
for seed in (0, 1, 2):
    for k in range(5):
        run = ROOT / "runs" / f"yolo_pretrained_s{seed}_f{k}"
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
