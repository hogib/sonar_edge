"""M13 §2: TensorRT on the Jetson Nano GPU, network only (no decoding, no NMS), batch 1.

For each model and precision (fp32, fp16): build the engine from the same ONNX file the Pi 4 used,
then time it with trtexec (10 s warm-up, 30 s timed). trtexec's "Latency" includes the
host-to-device and device-to-host copies; "GPU Compute Time" is the kernels alone.
Power and temperatures are logged during the timed part. Run after `sudo jetson_clocks`.
  python3 bench_trt.py [models...]  -> results/trt.json
"""
import json
import os
import re
import sys

import jcommon as J

ROOT = os.path.expanduser("~/sonar_edge_jetson")
T = "/usr/src/tensorrt/bin/trtexec"
ONNX = {"dets": "pi4/c7/dets_c7.onnx", "detw": "pi4/sonar_edge_cv/ort/small_wide_360_cv_f0.onnx",
        "yolopico": "pi4/pico/yolopico.onnx", "nanodet": "pi4/sonar_edge_cv/ort/nanodet.onnx",
        "yolov8n": "pi4/sonar_edge_cv/ort/yolov8n.onnx", "ssdlite": "bench/onnx/ssdlite_nohardswish.onnx",
        "yolo11n": "pi4/y11/yolo11n.onnx"}
# SSDLite: HardSwish rewritten as x * HardSigmoid(x) for TensorRT 8.2 (hardswish_rewrite.py; identical outputs)
STAT = re.compile(r"\[I\] (Latency|GPU Compute Time|H2D Latency|D2H Latency): min = ([\d.]+) ms, max = ([\d.]+) ms, "
                  r"mean = ([\d.]+) ms, median = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms")
QPS = re.compile(r"\[I\] Throughput: ([\d.]+) qps")


def parse(log):
    r = {}
    for k, mn, mx, mean, med, p99 in STAT.findall(log):
        r[k] = {"min": float(mn), "max": float(mx), "mean": float(mean), "median": float(med), "p99": float(p99)}
    m = QPS.search(log)
    r["throughput_qps"] = float(m.group(1)) if m else None
    return r


def main():
    os.chdir(ROOT)
    os.makedirs("trt", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    path = "results/trt.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["board"] = J.board_state()
    out["tensorrt"] = J.sh("dpkg -l tensorrt | tail -1 | awk '{print $3}'")
    for name in sys.argv[1:] or list(ONNX):
        for prec in ("fp32", "fp16"):
            eng = "trt/%s_%s.engine" % (name, prec)
            if not os.path.exists(eng):
                flag = "--fp16" if prec == "fp16" else ""
                b = J.sh("%s --onnx=%s %s --saveEngine=%s --workspace=1024 --duration=1 --warmUp=200 2>&1 | tail -1"
                         % (T, ONNX[name], flag, eng))
                if "PASSED" not in b:
                    out["%s_%s" % (name, prec)] = {"build": b}
                    continue
            for attempt in (1, 2):
                J.wait_cool(50.0)
                with J.Power("logs/trt_%s_%s.tegra" % (name, prec)) as pw:
                    log = J.sh("%s --loadEngine=%s --warmUp=10000 --duration=30 2>&1" % (T, eng))
                s = pw.summary(skip_s=11.0)  # timed part only
                drop = (s["gpu_mhz_seen"] and min(s["gpu_mhz_seen"]) < 921) or \
                       (s["cpu_mhz_seen"] and min(s["cpu_mhz_seen"]) < 1479)
                if not (s["hot"] or drop):
                    break
                print("thermal/clock event", name, prec, s, flush=True)
            else:
                raise SystemExit("stopped: thermal or clock event twice in %s %s" % (name, prec))
            open("logs/trt_%s_%s.log" % (name, prec), "w").write(log)
            r = parse(log)
            r.update({"onnx": ONNX[name], "power": s, "attempt": attempt})
            out["%s_%s" % (name, prec)] = r
            print(name, prec, json.dumps({k: r.get(k) for k in ("Latency", "throughput_qps")}), flush=True)
            json.dump(out, open(path, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
