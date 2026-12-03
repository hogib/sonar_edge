"""M13 summary: Jetson Nano results next to the Pi 4 / Pi 2 numbers of the paper's cost table.

  uv run python bench/jetson/report.py   (reads bench/jetson/results/*.json, fp16_check.json)
  -> bench/jetson/summary.json and bench/jetson/summary.md
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

# Paper Table tab:cost (Pi 4 / Pi 2): 1-core ms, 4-core frames/s. Source: paper/sections/03-results.tex.
PI = {
    "Det-S C int8": (20.3, 187, 124.5, 30.7), "Det-W C int8": (46.5, 67.1, 315.6, 12.0),
    "Det-S ncnn int8": (11.9, 172, 91.4, 29.3), "YOLOv8-pico ncnn int8": (27.5, 50.8, 215.4, 7.6),
    "NanoDet-Plus-m ncnn int8": (111.9, 15.9, 751.7, 3.1), "YOLOv8n ncnn int8": (131.6, 14.7, 879.7, 3.1),
    "SSDLite ncnn int8": (136.8, 13.0, 1050.6, 2.6), "YOLO11n ncnn int8": (137.8, 14.3, 988.2, 2.8),
    "Det-S ONNX fp32": (22.4, None, None, None), "Det-W ONNX fp32": (48.7, None, None, None),
}
NAMES = {"dets": "Det-S", "detw": "Det-W", "yolopico": "YOLOv8-pico", "nanodet": "NanoDet-Plus-m",
         "yolov8n": "YOLOv8n", "ssdlite": "SSDLite", "yolo11n": "YOLO11n"}
CPU_KEYS = {"Det-S ncnn int8": "dets_int8", "YOLOv8-pico ncnn int8": "yolopico_int8",
            "NanoDet-Plus-m ncnn int8": "nanodet_int8kl", "YOLOv8n ncnn int8": "yolov8n_int8",
            "SSDLite ncnn int8": "ssdlite_int8", "YOLO11n ncnn int8": "yolo11n_int8",
            "Det-S ONNX fp32": "dets_ort", "Det-W ONNX fp32": "detw_ort"}


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def f(x, d=1):
    return "--" if x is None else ("%.*f" % (d, x))


def main():
    c, cpu, trt, en = load("c_runtime.json"), load("cpu_engines.json"), load("trt.json"), load("energy.json")
    acc = json.load(open(os.path.join(HERE, "fp16_check.json"))) if os.path.exists(os.path.join(HERE, "fp16_check.json")) else {}
    out, md = {"cost": {}, "trt": {}, "energy": {}, "fp16": acc}, []

    md.append("## CPU: Jetson Nano next to the Pis (1 core ms / 4 cores frames/s)\n")
    md.append("| Model | Engine | Jetson 1c | Jetson 4c | Pi 4 1c | Pi 4 4c | Pi 2 1c | Pi 2 4c | Jetson mem |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for label, m in (("Det-S C int8", "small_360_cv_f0"), ("Det-W C int8", "small_wide_360_cv_f0")):
        r = c.get(m)
        if r:
            j1 = sum(r["latency_ms"]) / 3
            j4 = r["four"]["frames_per_s"]
            out["cost"][label] = {"jetson_1c_ms": j1, "jetson_4c_fps": j4, "peak_mem": r["peak_mem"]["VmHWM"],
                                  "identical_to_pi4": r["identical_to_pi4"], "golden": r["golden"]}
            p = PI[label]
            md.append("| %s | C, int8 | %s | %s | %s | %s | %s | %s | %s |" % (
                label.split()[0], f(j1), f(j4), f(p[0]), f(p[1]), f(p[2]), f(p[3]), r["peak_mem"]["VmHWM"]))
    for label, k in CPU_KEYS.items():
        r1, r4 = cpu.get(k + "_t1"), cpu.get(k + "_t4")
        if not r1 or "mean_ms" not in r1:
            continue
        j1 = r1["mean_ms"]
        j4 = 1000.0 / r4["mean_ms"] if r4 and "mean_ms" in r4 else None
        out["cost"][label] = {"jetson_1c_ms": j1, "jetson_4c_fps": j4, "vmhwm": r1.get("vmhwm")}
        p = PI[label]
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            " ".join(label.split()[:-2]), " ".join(label.split()[-2:]), f(j1), f(j4), f(p[0]), f(p[1]),
            f(p[2]), f(p[3]), r1.get("vmhwm", "")))

    md.append("\n## GPU: TensorRT (network only, batch 1; latency includes host-device copies)\n")
    md.append("| Model | fp32 ms | fp16 ms | fp16 GPU compute ms | fp16 frames/s | fp16 mean input power W |")
    md.append("|---|---|---|---|---|---|")
    for k, name in NAMES.items():
        a, b = trt.get(k + "_fp32", {}), trt.get(k + "_fp16", {})
        if "Latency" not in b:
            continue
        pw = b["power"]["mean_mw"].get("POM_5V_IN")
        out["trt"][name] = {"fp32_ms": a.get("Latency", {}).get("median"), "fp16_ms": b["Latency"]["median"],
                            "fp16_compute_ms": b["GPU Compute Time"]["median"], "fp16_qps": b["throughput_qps"],
                            "fp16_power_w": pw / 1000.0 if pw else None}
        o = out["trt"][name]
        md.append("| %s | %s | %s | %s | %s | %s |" % (name, f(o["fp32_ms"], 2), f(o["fp16_ms"], 2),
                                                     f(o["fp16_compute_ms"], 2), f(o["fp16_qps"]), f(o["fp16_power_w"], 2)))

    md.append("\n## Energy at 15 frames/s (default clocks, MAXN; module input power)\n")
    idle = [en[k]["power"]["mean_mw"]["POM_5V_IN"] for k in ("idle_a", "idle_b") if k in en]
    idle_w = sum(idle) / len(idle) / 1000.0 if idle else None
    out["energy"]["idle_w"] = idle_w
    md.append("Idle: %s W (runs: %s)\n" % (f(idle_w, 2), ", ".join(f(x / 1000.0, 2) for x in idle)))
    md.append("| Run | frames/s | missed | p50 ms | p99 ms | input W | above idle W | mJ/frame | above idle mJ/frame | max temp C |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in en.items():
        if k.startswith("idle") or "fps" not in r:
            continue
        w = r["power"]["mean_mw"].get("POM_5V_IN", 0) / 1000.0
        above = w - idle_w if idle_w else None
        e = r.get("energy_mj_per_frame")
        ea = 1000.0 * above / r["fps"] if above is not None and r["fps"] else None
        tmax = max(r["power"]["max_temp_c"].values()) if r["power"]["max_temp_c"] else None
        out["energy"][k] = {"fps": r["fps"], "missed": r["missed"], "p50": r["lat_ms_p50"], "p99": r["lat_ms_p99"],
                            "input_w": w, "above_idle_w": above, "mj": e, "mj_above_idle": ea, "max_temp": tmax,
                            "hot_abort": r.get("hot_abort")}
        md.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            k, f(r["fps"], 2), r["missed"], f(r["lat_ms_p50"]), f(r["lat_ms_p99"]), f(w, 2), f(above, 2), f(e, 0),
            f(ea, 0), f(tmax)))

    if acc:
        md.append("\n## fp16 accuracy check (fold 0, mAP@0.5 %)\n")
        md.append("| Model | ONNX fp32 | TRT fp32 | TRT fp16 | fp16 - ONNX (points) |")
        md.append("|---|---|---|---|---|")
        for k, r in acc.items():
            if "onnx_fp32" in r:
                md.append("| %s | %s | %s | %s | %s |" % (NAMES[k], f(100 * r["onnx_fp32"], 2),
                                                          f(100 * r["trt_fp32"], 2) if "trt_fp32" in r else "--",
                                                          f(100 * r["trt_fp16"], 2) if "trt_fp16" in r else "--",
                                                          f(r.get("trt_fp16_minus_onnx_points"), 2)))
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    open(os.path.join(HERE, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
