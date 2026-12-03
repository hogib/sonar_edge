"""M13 §1: ncnn and ONNX Runtime on the Jetson Nano CPU, as on the Pi 4 (same files, same protocol).

Each model is timed by pi_latency.py `bench` (10 warm-up + 3 x 50 runs, one process per model,
threads 1 and 4, network only), with tegrastats running and the thermal rule applied.
Run with the uv Python (ncnn, onnxruntime) after `sudo jetson_clocks`:
  .venv/bin/python bench/bench_cpu.py  -> results/cpu_engines.json
"""
import json
import os
import subprocess
import sys

import jcommon as J

ROOT = os.path.expanduser("~/sonar_edge_jetson")
P = ROOT + "/pi4"
D, Y = "1x360x240", "3x384x256"
# (name, file, ncnn shape or None for ONNX). int8 = percentile table; NanoDet int8kl = its default (KL) table.
MODELS = [
    ("dets_int8", P + "/c7/dets_c7_int8.ncnn.param", D),
    ("yolopico_int8", P + "/pico/yolopico_int8.ncnn.param", Y),
    ("nanodet_int8kl", P + "/sonar_edge_cv/ort/nanodet_int8kl.ncnn.param", Y),
    ("yolov8n_int8", P + "/sonar_edge_cv/ort/yolov8n_int8.ncnn.param", Y),
    ("ssdlite_int8", P + "/sonar_edge_cv/ort/ssdlite_int8.ncnn.param", Y),
    ("yolo11n_int8", P + "/y11/yolo11n_int8.ncnn.param", Y),
    ("dets_fp32", P + "/c7/dets_c7_fp32.ncnn.param", D),
    ("yolopico_fp32", P + "/pico/yolopico_fp32.ncnn.param", Y),
    ("nanodet_fp32", P + "/sonar_edge_cv/ort/nanodet.ncnn.param", Y),
    ("yolov8n_fp32", P + "/sonar_edge_cv/ort/yolov8n.ncnn.param", Y),
    ("ssdlite_fp32", P + "/sonar_edge_cv/ort/ssdlite.ncnn.param", Y),
    ("yolo11n_fp32", P + "/y11/yolo11n_fp32.ncnn.param", Y),
    ("dets_ort", P + "/sonar_edge_cv/ort/small_360_cv_f0.onnx", None),
    ("detw_ort", P + "/sonar_edge_cv/ort/small_wide_360_cv_f0.onnx", None),
    ("yolov8n_ort", P + "/sonar_edge_cv/ort/yolov8n.onnx", None),
    ("nanodet_ort", P + "/sonar_edge_cv/ort/nanodet.onnx", None),
    ("ssdlite_ort", P + "/sonar_edge_cv/ort/ssdlite.onnx", None),
]


def main():
    os.chdir(ROOT)
    for d in ("logs", "results"):
        os.makedirs(d, exist_ok=True)
    path = "results/cpu_engines.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["board"] = J.board_state()
    only = set(sys.argv[1:])
    for name, f, shape in MODELS:
        if only and name not in only:
            continue
        for t in (1, 4):
            key = "%s_t%d" % (name, t)
            for attempt in (1, 2):
                J.wait_cool(50.0)
                cmd = [sys.executable, "bench/pi_latency.py", "bench", f, "--threads", str(t), "--out", "logs/%s.json" % key]
                if shape:
                    cmd += ["--shapes", shape]
                with J.Power("logs/%s.tegra" % key) as pw:
                    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
                s = pw.summary(skip_s=2.0)
                if r.returncode:
                    res = {"error": r.stdout[-800:]}
                    break
                res = list(json.load(open("logs/%s.json" % key)).values())[0]
                drop = s["cpu_mhz_seen"] and min(s["cpu_mhz_seen"]) < 1479
                if not (s["hot"] or drop):
                    break
                print("thermal/clock event", key, s, flush=True)
            else:
                raise SystemExit("stopped: thermal or clock event twice in " + key)
            res.update({"file": f, "power": s, "attempt": attempt})
            out[key] = res
            print(key, res.get("mean_ms"), res.get("error", ""), flush=True)
            json.dump(out, open(path, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
