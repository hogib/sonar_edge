"""M15: the values written into the JOE paper, rounded as printed, from the rerun's raw files.
Memory in decimal MB: VmHWM is in KiB, MB = KiB * 1024 / 1e6 (the paper's earlier tables mixed MiB and
kB/1000 under the label MB). Four-core ncnn and ONNX Runtime throughput = 1000 / four-thread latency.
  python3 paper_values.py   -> paper_values.json"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
src = (H / "compare.py").read_text()
exec(src[: src.index("rows = []")])  # loads S (steps per board) and the helpers wheel(), alone_mem(), crt()

MB = lambda kib: kib * 1024 / 1e6
out = {}
for name, lab in (("small_360_cv_f0", "Det-S"), ("small_wide_360_cv_f0", "Det-W")):
    c = crt("pi4", name)
    out[f"C {lab} pi4 1core ms"] = round(c["mean_ms"], 1)
    out[f"C {lab} pi4 4proc fps"] = round(c["throughput4"]["frames_per_s"], 1)
    out[f"C {lab} pi4 mem MB"] = round(MB(int(c["mem"]["VmHWM"].split()[0])), 3)
    for v in ("neon1", "neon4"):
        p = crt("pi2", f"{name}_{v}")
        out[f"C {lab} pi2 {v} 1core ms"] = round(p["mean_ms"], 1)
        out[f"C {lab} pi2 {v} 4proc fps"] = round(p["throughput4"]["frames_per_s"], 2)
for tag, lab in (("small_360_cv_f0", "Det-S"), ("small_wide_360_cv_f0", "Det-W")):
    r = S["pi4"][f"wheel_ort_{tag}"]["result"]
    out[f"ORT {lab} 1t ms"] = round(r[f"{tag}_t1"]["mean_ms"], 2)
    out[f"ORT {lab} 4t ms"] = round(r[f"{tag}_t4"]["mean_ms"], 2)
    out[f"ORT {lab} 4core fps"] = round(1000 / r[f"{tag}_t4"]["mean_ms"], 1)
    out[f"ORT {lab} mem MB"] = round(MB(int(r[f"{tag}_t1"]["vmhwm"].split()[0])), 2)
for tag, lab in (("yolov8n", "YOLOv8n"), ("yolo11n", "YOLO11n"), ("ssdlite", "SSDLite"), ("nanodet", "NanoDet-Plus-m"), ("yolopico", "YOLOv8-pico")):
    for t in (1, 4):
        out[f"ORT {lab} {t}t ms"] = round(wheel("pi4", "ort", tag, t), 2)
ENG = [("Det-S", "dets", "dets_int8"), ("YOLOv8n", "yolov8n", "yolov8n_int8"), ("YOLO11n", "yolo11n_fp32", "yolo11n_int8"),
       ("SSDLite", "ssdlite", "ssdlite_int8"), ("NanoDet-Plus-m", "nanodet", "nanodet_int8kl"), ("YOLOv8-pico", "yolopico_fp32", "yolopico_int8")]
for lab, f32, i8 in ENG:
    for prec, tag in (("fp32", f32), ("int8", i8)):
        for b in ("pi4", "pi2"):
            for t in (1, 4):
                v = wheel(b, "ncnn", tag, t)
                out[f"ncnn {prec} {lab} {b} {t}t ms"] = round(v, 2)
            out[f"ncnn {prec} {lab} {b} 4core fps"] = round(1000 / wheel(b, "ncnn", tag, 4), 1)
for name, lab in (("dets", "Det-S"), ("yolopico", "YOLOv8-pico"), ("nanodet", "NanoDet-Plus-m"), ("yolov8n", "YOLOv8n"),
                  ("ssdlite", "SSDLite"), ("yolo11n", "YOLO11n")):
    for b, suf, k in (("pi4", "", "pi4 int8"), ("pi4", "_fp32", "pi4 fp32"), ("pi2", "", "pi2 int8")):
        r = S[b].get(f"alone_{name}{suf}_t1")
        out[f"alone {lab} {k} MB"] = round(MB(r["result"]["vmhwm_end_kb"]), 3)
py = [S["pi4"][f"wheel_ncnn_{t}"]["result"][f"{t}_ncnn_t1"]["vmhwm"] for t in
      ("dets_int8", "yolopico_int8", "nanodet_int8kl", "yolov8n_int8", "ssdlite_int8", "yolo11n_int8")]
py = [MB(int(x.split()[0])) for x in py]
out["ncnn python pi4 int8 MB min"], out["ncnn python pi4 int8 MB max"] = round(min(py), 2), round(max(py), 2)
out["e2e pi4 fan ms"] = round(S["pi4"]["e2e_pi_time"]["result"]["rt_small"]["fan"]["total"], 2)
json.dump(out, open(H / "paper_values.json", "w"), indent=1)
print(json.dumps(out, indent=1))
