"""Summary of the M17 Pi 2 ONNX Runtime run, with the derivations of paper_values.py (M15):
latency = mean of the 3 x 50 timed runs; 4-core frames/s = 1000 / four-thread latency;
memory = VmHWM of the one-thread process in decimal MB (KiB * 1024 / 1e6).
  python summarize.py          (reads raw/steps.jsonl, writes summary.json)"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
MB = lambda kib: kib * 1024 / 1e6
LAB = {"small_360_cv_f0": "Det-S", "small_wide_360_cv_f0": "Det-W", "yolov8n": "YOLOv8n", "ssdlite": "SSDLite",
       "nanodet": "NanoDet-Plus-m", "yolo11n": "YOLO11n", "yolopico": "YOLOv8-pico"}
pv = json.loads((H.parent / "rerun_fanless_2026-12" / "paper_values.json").read_text())
out = {}
for line in (H / "raw" / "steps.jsonl").read_text().splitlines():
    s = json.loads(line); r = s["result"]; m = s["model"]
    if r is None:
        out[LAB[m]] = {"error": s["stderr_tail"]}; continue
    t1, t4 = r[f"{m}_t1"], r[f"{m}_t4"]
    out[LAB[m]] = {"pi2_1t_ms": round(t1["mean_ms"], 1), "pi2_4t_ms": round(t4["mean_ms"], 1),
                   "pi2_4core_fps": round(1000 / t4["mean_ms"], 2),
                   "pi2_mem_MB": round(MB(int(t1["vmhwm"].split()[0])), 1),
                   "pi4_1t_ms": pv.get(f"ORT {LAB[m]} 1t ms"), "pi4_4t_ms": pv.get(f"ORT {LAB[m]} 4t ms"),
                   "pi4_mem_MB": pv.get(f"ORT {LAB[m]} mem MB"),
                   "max_temp_c": s["max_temp_c"], "throttled": s["throttled"], "ort": t1["ort"]}
(H / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
