"""M17: ONNX Runtime fp32 on the Raspberry Pi 2 with the Pi 4 protocol (pi_latency.py bench,
unchanged: 10 warm-up + 3 x 50 timed runs, intra-op threads 1 and 4, one model per process, VmHWM).
Bare board, no heat sink or fan. Thermal rule: before each model wait until < 55 C; a reading of
>= 75 C or any throttle flag during a model is a thermal event: the model's result is discarded,
the board cools below 55 C and the model is repeated; a second event stops the run.
  ~/ort_pi2/ortenv/bin/python run_pi2_ort.py      (results in ~/ort_pi2/raw/)"""
import json, os, subprocess, sys, threading, time
H = os.path.expanduser("~/ort_pi2")
PY = f"{H}/ortenv/bin/python"
MODELS = ["small_360_cv_f0", "small_wide_360_cv_f0", "yolov8n", "ssdlite", "nanodet", "yolo11n", "yolopico"]
RAW = f"{H}/raw"; os.makedirs(RAW, exist_ok=True)
def temp(): return float(subprocess.check_output(["vcgencmd", "measure_temp"], text=True).split("=")[1].split("'")[0])
def thr(): return subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip().split("=")[1]
def cool(t):
    while temp() >= t: time.sleep(10)
events = 0
for m in MODELS:
    for attempt in (1, 2):
        cool(55.0)
        t0, f0 = temp(), thr()
        samples, stop = [], threading.Event()
        def watch():
            while not stop.is_set():
                samples.append((time.time(), temp(), thr())); time.sleep(2)
        w = threading.Thread(target=watch, daemon=True); w.start()
        out = f"{RAW}/wheel_ort_{m}.json"
        r = subprocess.run([PY, f"{H}/pi_latency.py", "bench", f"{H}/models/{m}.onnx", "--threads", "1", "4", "--out", out],
                           capture_output=True, text=True)
        stop.set(); w.join()
        mx = max([s[1] for s in samples] + [t0, temp()]); flags = sorted({s[2] for s in samples} | {f0, thr()})
        rec = {"model": m, "attempt": attempt, "rc": r.returncode, "temp_start_c": t0, "max_temp_c": mx, "throttled": flags,
               "stderr_tail": r.stderr[-400:]}
        if mx >= 75 or flags != ["0x0"]:
            events += 1; rec["thermal_event"] = True
            print(json.dumps(rec), flush=True)
            if events >= 2: print("STOP: second thermal event", flush=True); sys.exit(2)
            continue
        rec["result"] = json.load(open(out)) if r.returncode == 0 and os.path.exists(out) else None
        print(json.dumps(rec), flush=True)
        with open(f"{RAW}/steps.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        break
print("ALL DONE", flush=True)
