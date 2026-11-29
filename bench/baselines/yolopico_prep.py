"""YOLOv8-pico deployment inputs, run on the server in .venv-yolo (Ultralytics 8.4.216):
- ONNX export of the seed-0 scratch checkpoint of every fold at imgsz (384, 256), opset 17, no NMS
  (as pi_latency.export-yolo does for YOLOv8n) -> bench/baselines/onnx/yolopico/yolopico_f<k>.onnx
- Ultralytics LetterBox inputs of every frame (the YOLO training/inference input, 256x384, single grey
  channel) -> bench/baselines/onnx/yolopico/yolo_inputs.npz (idx, img), used by int8_ncnn for calibration
  and evaluation.
  .venv-yolo/bin/python bench/baselines/yolopico_prep.py
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench" / "baselines" / "onnx" / "yolopico"
OUT.mkdir(parents=True, exist_ok=True)
for k in range(5):
    p = YOLO(str(ROOT / "runs" / f"yolopico_scratch_s0_f{k}" / "weights" / "best.pt")).export(
        format="onnx", imgsz=(384, 256), opset=17, simplify=False, dynamic=False, nms=False)
    shutil.copy(p, OUT / f"yolopico_f{k}.onnx")
    print("exported fold", k, flush=True)
img_dir = ROOT / "data/raw/marine-debris-fls-datasets/md_fls_dataset/data/watertank-segmentation/Images"
lb = LetterBox((384, 256), auto=False, scale_fill=False, scaleup=True, stride=32)
idx, imgs = [], []
for f in sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[-1])):
    im = cv2.imread(str(f))  # BGR, as Ultralytics loads it
    out = lb(image=im)
    assert out.shape[:2] == (384, 256), out.shape
    idx.append(int(f.stem.rsplit("-", 1)[-1]))
    imgs.append(out[:, :, 0])
np.savez_compressed(OUT / "yolo_inputs.npz", idx=np.array(idx), img=np.stack(imgs))
print("inputs", len(idx), flush=True)
