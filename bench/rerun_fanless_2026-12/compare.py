"""Paper numbers (JOE manuscript, Pi-derived) against the M15 fanless rerun.
Reads raw/<board>/steps.jsonl (copied from ~/rerun_fanless on each board) and stream/summary_*.json.
Writes summary.json and comparison.md."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent


def steps(board):
    out = {}
    p = H / "raw" / board / "steps.jsonl"
    if not p.exists():
        return out
    for line in open(p):
        r = json.loads(line)
        out[r["step"]] = r  # the last attempt wins
    return out


S = {"pi4": steps("pi4"), "pi2": steps("pi2")}


def wheel(board, kind, tag, t):
    r = S[board].get(f"wheel_{kind}_{tag}")
    if not r or not r["result"]:
        return None
    key = f"{tag}_ncnn_t{t}" if kind == "ncnn" else f"{tag}_t{t}"
    return r["result"][key]["mean_ms"]


def wheel_mem(board, tag):
    r = S[board].get(f"wheel_ncnn_{tag}")
    if not r or not r["result"]:
        return None
    return int(r["result"][f"{tag}_ncnn_t1"]["vmhwm"].split()[0]) / 1024


def alone_mem(board, name):
    r = S[board].get(f"alone_{name}_t1")
    return r["result"]["vmhwm_end_kb"] / 1024 if r and r["result"] else None


def crt(board, name):
    r = S[board].get(f"crt_{name}")
    return r["result"] if r else None


rows = []


def add(group, item, paper, rerun, unit=""):
    d = None if rerun is None or paper in (None, 0) else 100.0 * (rerun - paper) / paper
    rows.append({"group": group, "item": item, "paper": paper, "rerun": None if rerun is None else round(rerun, 2),
                 "diff_pct": None if d is None else round(d, 1), "unit": unit})


# --- C int8 runtime (tab:cost) ---
for name, lab, p1, p4, pm in (("small_360_cv_f0", "Det-S", 20.3, 187, 2.3), ("small_wide_360_cv_f0", "Det-W", 46.5, 67.1, 2.6)):
    c = crt("pi4", name)
    add("tab:cost Pi 4 C int8", f"{lab} 1 core", p1, c and c["mean_ms"], "ms")
    add("tab:cost Pi 4 C int8", f"{lab} 4 processes", p4, c and c["throughput4"]["frames_per_s"], "frames/s")
    add("tab:cost Pi 4 C int8", f"{lab} memory", pm, c and int(c["mem"]["VmHWM"].split()[0]) / 1000, "MB (VmHWM kB/1000)")
for name, lab, p1, p4 in (("small_360_cv_f0", "Det-S", 124.5, 30.7), ("small_wide_360_cv_f0", "Det-W", 315.6, 12.0)):
    a, b = crt("pi2", f"{name}_neon4"), crt("pi2", f"{name}_neon1")
    best = min((x for x in (a, b) if x), key=lambda x: x["mean_ms"], default=None)
    add("tab:cost Pi 2 C int8", f"{lab} 1 core (best NEON)", p1, best and best["mean_ms"], "ms")
    add("tab:cost Pi 2 C int8", f"{lab} 4 processes", p4, best and best["throughput4"]["frames_per_s"], "frames/s")
# --- ONNX Runtime fp32, Pi 4 (tab:cost, tab:s-engines) ---
for tag, lab, p1, p4 in (("small_360_cv_f0", "Det-S", 22.4, 9.0), ("small_wide_360_cv_f0", "Det-W", 48.7, 17.2),
                         ("yolov8n", "YOLOv8n", 285.8, 107.8), ("yolo11n", "YOLO11n", 244.3, 95.0), ("ssdlite", "SSDLite", 202.4, 94.2),
                         ("nanodet", "NanoDet-Plus-m", 158.6, 66.1), ("yolopico", "YOLOv8-pico", 43.4, 20.4)):
    add("ONNX fp32 Pi 4", f"{lab} 1 thread", p1, wheel("pi4", "ort", tag, 1), "ms")
    add("ONNX fp32 Pi 4", f"{lab} 4 threads", p4, wheel("pi4", "ort", tag, 4), "ms")
for tag, lab, pm in (("small_360_cv_f0", "Det-S", 58.1), ("small_wide_360_cv_f0", "Det-W", 58.7)):
    r = S["pi4"].get(f"wheel_ort_{tag}")
    v = int(r["result"][f"{tag}_t1"]["vmhwm"].split()[0]) / 1024 if r and r["result"] else None
    add("ONNX fp32 Pi 4", f"{lab} memory (pi_latency VmHWM, MiB; paper value from M7's method)", pm, v, "MiB")
# --- ncnn wheel (tab:cost, tab:s-engines) ---
ENG = [("Det-S", "dets", "dets_int8", (19.5, 11.3, 146.8, 53.7), (11.9, 5.8, 91.4, 34.1)),
       ("YOLOv8n", "yolov8n", "yolov8n_int8", (157.4, 92.0, 1260.8, 439.3), (131.6, 68.2, 879.7, 321.9)),
       ("YOLO11n", "yolo11n_fp32", "yolo11n_int8", (160.3, 85.3, 1299.6, 448.9), (137.8, 70.0, 988.2, 352.4)),
       ("SSDLite", "ssdlite", "ssdlite_int8", (140.3, 93.1, 1020.8, 426.7), (136.8, 76.7, 1050.6, 391.2)),
       ("NanoDet-Plus-m", "nanodet", "nanodet_int8kl", (122.8, 74.2, 873.9, 372.2), (111.9, 62.7, 751.7, 318.2)),
       ("YOLOv8-pico", "yolopico_fp32", "yolopico_int8", (29.1, 20.1, 204.1, 106.1), (27.5, 19.7, 215.4, 131.2))]
for lab, f32, i8, pf, pi in ENG:
    for prec, tag, pv in (("fp32", f32, pf), ("int8", i8, pi)):
        for (board, t), p in zip((("pi4", 1), ("pi4", 4), ("pi2", 1), ("pi2", 4)), pv):
            add(f"ncnn {prec}", f"{lab} {board} {t} thread{'s' if t > 1 else ''}", p, wheel(board, "ncnn", tag, t), "ms")
# --- standalone memory (tab:cost memory column, S5) ---
for name, lab, p4, p4f, p2 in (("dets", "Det-S", 6.6, 14.4, 8.3), ("yolopico", "YOLOv8-pico", 12.4, 13.7, 13.8),
                               ("nanodet", "NanoDet-Plus-m", 17.8, 21.2, 19.1), ("yolov8n", "YOLOv8n", 35.5, 75.4, 35.6),
                               ("ssdlite", "SSDLite", 26.3, 40.2, 27.6), ("yolo11n", "YOLO11n", 28.1, 53.5, 27.9)):
    add("standalone ncnn memory", f"{lab} Pi 4 int8", p4, alone_mem("pi4", name), "MiB")
    add("standalone ncnn memory", f"{lab} Pi 4 fp32", p4f, alone_mem("pi4", name + "_fp32"), "MiB")
    add("standalone ncnn memory", f"{lab} Pi 2 int8", p2, alone_mem("pi2", name), "MiB")
py = [wheel_mem("pi4", t) for t in ("dets_int8", "yolopico_int8", "nanodet_int8kl", "yolov8n_int8", "ssdlite_int8", "yolo11n_int8")]
py = [x for x in py if x]
add("ncnn from Python memory", "Pi 4 int8, smallest", 40.9, min(py) if py else None, "MiB")
add("ncnn from Python memory", "Pi 4 int8, largest", 68.7, max(py) if py else None, "MiB")
# --- end to end ---
e = S["pi4"].get("e2e_pi_time")
add("end to end Pi 4", "Det-S from the fan image", 21.9, e and e["result"]["rt_small"]["fan"]["total"], "ms")
# --- streaming ---
def stream(board, plan, tag):
    p = H / "stream" / f"summary_{board}_{plan}.json"
    return json.loads(p.read_text()).get(tag) if p.exists() else None


for board, tag, pv in (("pi4", "long_small_w1_f15_latest", (15.0, 0.03, 29.9, 31.9, 47.3, 21.8, 56.9)),
                       ("pi2", "long_small_w3_f15_latest", (14.97, 0.23, 144.6, 149.0, 160.1, 135.0, 50.3))):
    s = stream(board, "long", tag)
    vals = None if not s else (s["processed_fps"], s["dropped_pct"], s["latency_ms"]["p50"], s["latency_ms"]["p95"],
                               s["latency_ms"]["p99"], s["proc_ms_mean"], s["temp_c"]["max"])
    for i, (lab, unit) in enumerate((("processed", "frames/s"), ("dropped", "%"), ("latency median", "ms"), ("latency p95", "ms"),
                                     ("latency p99", "ms"), ("processing per frame", "ms"), ("max temperature", "C"))):
        add(f"30-min stream {board}", lab, pv[i], vals and vals[i], unit)
    if s:
        rows[-1]["throttled"] = s["throttled"]
for board, tag, lab, p, key in (("pi4", "sw_small_w1_f15_latest", "1 worker 15 fps, median latency", 22.6, "p50"),
                                ("pi4", "sw_small_w1_f30_latest", "1 worker 30 fps, median latency", 22.3, "p50"),
                                ("pi4", "sw_small_w1_f60_latest", "1 worker offered 60, processed", 46, "fps"),
                                ("pi4", "sw_small_w2_f60_latest", "2 workers offered 60, processed", 59.5, "fps"),
                                ("pi4", "sw_small_w4_f120_latest", "4 workers offered 120, processed", 119.9, "fps"),
                                ("pi2", "sw_small_w1_f15_latest", "1 worker offered 15, processed", 7.4, "fps"),
                                ("pi2", "sw_small_w2_f15_latest", "2 workers offered 15, processed", 14.8, "fps"),
                                ("pi2", "sw_small_w3_f15_latest", "3 workers 15 fps, median latency", 143, "p50")):
    s = stream(board, "sweep", tag)
    v = None if not s else (s["processed_fps"] if key == "fps" else s["latency_ms"][key])
    add(f"1-min stream {board}", lab, p, v, "")

json.dump({"rows": rows, "steps": {b: {k: {x: v[x] for x in ("attempt", "temp_start_c", "temp_end_c", "temp_max_c", "throttled", "arm_mhz_min", "error")}
                                         for k, v in S[b].items()} for b in S}}, open(H / "summary.json", "w"), indent=1)
with open(H / "comparison.md", "w") as f:
    f.write("| Group | Item | Paper | Rerun | Diff % | Unit |\n|---|---|---|---|---|---|\n")
    for r in rows:
        flag = " **" if r["diff_pct"] is not None and abs(r["diff_pct"]) > 5 else ""
        f.write(f"| {r['group']} | {r['item']} | {r['paper']} | {r['rerun']} | {r['diff_pct']}{flag} | {r['unit']} |\n")
print(open(H / "comparison.md").read())
