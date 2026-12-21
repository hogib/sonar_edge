"""M15: fanless rerun of every Raspberry Pi measurement in the JOE paper, one session per board.

Runs ON the board:  setsid nohup python3 rerun.py pi4|pi2 > rerun.log 2>&1 < /dev/null &
Reuses the paper's scripts and model files unchanged:
  wheel  : pi_latency.py bench (ncnn wheel / ONNX Runtime; 10 warm-up + 3 x 50, threads 1 and 4,
           one process per model, VmHWM incl. Python)                      -> tab:cost, tab:s-engines
  alone  : M14 ncnn_mem standalone (int8 and fp32 on the Pi 4, int8 on the Pi 2) -> S5 memory
  crt    : the C int8 runtime, M5 method (bench2/bench3 on the Pi 4, bench_pi2 on the Pi 2):
           latency 3 repeats over 10 frames, 4-process throughput, VmHWM    -> tab:cost
  e2e    : sonar_edge_e2e/pi_time.py (Pi 4 only)                           -> 21.9 ms from the fan image
Thermal rule: before each step wait below 50 C; a step that reaches 75 C or sets a throttle flag is
repeated once after cooling below 55 C; a second event on the board stops the script.
Every step is logged to steps.jsonl with start/end/max temperature and throttle flags.
"""
import glob, json, os, subprocess, sys, threading, time

BOARD = sys.argv[1]
H = os.path.expanduser("~")
OUT = f"{H}/rerun_fanless"
RAW = f"{OUT}/raw"
os.makedirs(RAW, exist_ok=True)
CMD = "command " if BOARD == "pi2" else ""


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def temp():
    return float(sh("vcgencmd measure_temp").split("=")[-1].rstrip("'C"))


def thr():
    return sh("vcgencmd get_throttled").split("=")[-1]


def clock():
    return int(sh("vcgencmd measure_clock arm").split("=")[-1] or 0)


def cool(limit):
    t0 = time.time()
    while temp() >= limit:
        time.sleep(10)
    return round(time.time() - t0)


EVENTS = 0


def step(name, fn):
    """Run fn() under the thermal rule; fn returns a JSON-able result."""
    global EVENTS
    for attempt in (1, 2):
        wait = cool(50.0)
        samples, stop = [], threading.Event()

        def sampler():
            while not stop.is_set():
                samples.append((round(time.time(), 1), temp(), clock(), thr()))
                stop.wait(2)
        th = threading.Thread(target=sampler, daemon=True)
        t_start, thr_start = temp(), thr()
        th.start()
        t0 = time.time()
        err, res = None, None
        try:
            res = fn()
        except Exception as e:  # keep going; the step is recorded as failed
            err = repr(e)[-600:]
        stop.set(); th.join()
        tmax = max([s[1] for s in samples] + [t_start])
        flags = sorted({s[3] for s in samples} | {thr_start, thr()})
        rec = {"step": name, "attempt": attempt, "cool_wait_s": wait, "seconds": round(time.time() - t0, 1),
               "temp_start_c": t_start, "temp_end_c": temp(), "temp_max_c": tmax,
               "arm_mhz_min": min((s[2] for s in samples), default=0) / 1e6, "throttled": flags,
               "error": err, "result": res}
        event = tmax >= 75.0 or flags != ["0x0"]
        with open(f"{OUT}/steps.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(time.strftime("%T"), name, "attempt", attempt, "max", tmax, flags, "ERR" if err else "ok", flush=True)
        if not event:
            return res
        EVENTS += 1
        print(time.strftime("%T"), "THERMAL EVENT", name, EVENTS, flush=True)
        if EVENTS >= 2:
            print("STOP: second thermal event on this board", flush=True)
            sys.exit(2)
        cool(55.0)
    return res


# ---------------- wheel (pi_latency.py, unchanged) ----------------
def wheel(py, path, shape=None):
    tag = os.path.basename(path).split(".")[0]
    kind = "ncnn" if path.endswith(".param") else "ort"
    out = f"{RAW}/wheel_{kind}_{tag}.json"
    cmd = [py, f"{H}/c7/pi_latency.py", "bench", path, "--threads", "1", "4", "--out", out]
    if shape:
        cmd += ["--shapes", shape]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
    return json.load(open(out))


# ---------------- standalone ncnn (M14 binary) ----------------
def alone(binp, path, w, h, c, t):
    r = subprocess.run([binp, path + ".ncnn.param", path + ".ncnn.bin", str(w), str(h), str(c), str(t)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------- C runtime (M5 functions, copied unchanged) ----------------
def frames(root, sub):
    return sorted(glob.glob(f"{root}/pgm/{sub}/*.pgm"), key=lambda p: int(os.path.basename(p)[:-4]))


def sel(root, sub):
    f = frames(root, sub)
    return f[:: len(f) // 10][:10]


def ms(e):
    return float(e.split("mean ")[1].split(" ms")[0])


def crt(root, binp, sub, n_lat, n_tp, mem_wait):
    s = sel(root, sub)
    if n_lat is None:  # Pi 2: repeats sized to ~25 s (bench_pi2.py)
        est = ms(subprocess.run([binp, "-n", "2"] + s, capture_output=True, text=True, check=True).stderr)
        n_lat = max(2, round(25.0 * 1000 / (10 * est)))
    lat = [ms(subprocess.run([binp, "-n", str(n_lat)] + s, capture_output=True, text=True, check=True).stderr)
           for _ in range(3)]
    p = subprocess.Popen([binp, "-n", "100000", s[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(mem_wait)
    st = dict(l.split(":", 1) for l in open(f"/proc/{p.pid}/status") if ":" in l)
    p.kill(); p.wait()
    mem = {k: st[k].strip() for k in ("VmHWM", "VmRSS", "VmSize")}
    time.sleep(15)
    if n_tp is None:  # Pi 2: ~60 s per copy
        n_tp = max(2, round(60_000 / (10 * sum(lat) / 3)))
    t0 = time.time()
    ps = [subprocess.Popen([binp, "-n", str(n_tp)] + s, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
          for _ in range(4)]
    per = [ms(q.communicate()[1]) for q in ps]
    wall = time.time() - t0
    return {"n_lat": n_lat, "latency_ms": lat, "mean_ms": sum(lat) / 3, "mem": mem,
            "throughput4": {"n": n_tp, "per_proc_ms": per, "frames_per_s": 4 * 10 * n_tp / wall, "wall_s": round(wall, 1)}}


def main():
    info = {"board": BOARD, "model": sh("cat /proc/device-tree/model | tr -d '\\0'"), "kernel": sh("uname -r"),
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "cooling": "none (bare board, no heat sink, no fan)", "start": time.strftime("%F %T"),
            "temp_start_c": temp(), "throttled_start": thr()}
    json.dump(info, open(f"{OUT}/board.json", "w"), indent=1)
    if BOARD == "pi4":
        py = f"{H}/ortenv/bin/python"
        O, C7, PI, Y = f"{H}/sonar_edge_cv/ort", f"{H}/c7", f"{H}/pico", f"{H}/y11"
        S1, S3 = "1x360x240", "3x384x256"
        ncnn_models = [(f"{O}/dets_int8", S1), (f"{O}/dets", S1), (f"{C7}/dets_c7_int8kl", S1), (f"{C7}/dets_c7_int8", S1),
                       (f"{C7}/dets_c7_fp32", S1), (f"{PI}/yolopico_int8", S3), (f"{PI}/yolopico_fp32", S3),
                       (f"{O}/nanodet_int8kl", S3), (f"{O}/nanodet_int8", S3), (f"{O}/nanodet", S3),
                       (f"{O}/yolov8n_int8", S3), (f"{O}/yolov8n", S3), (f"{O}/ssdlite_int8", S3), (f"{O}/ssdlite", S3),
                       (f"{Y}/yolo11n_int8", S3), (f"{Y}/yolo11n_fp32", S3)]
        ort_models = [f"{O}/small_360_cv_f0.onnx", f"{O}/small_wide_360_cv_f0.onnx", f"{O}/yolov8n.onnx",
                      f"{O}/ssdlite.onnx", f"{O}/nanodet.onnx", f"{Y}/yolo11n.onnx", f"{PI}/yolopico.onnx"]
        alone_bin = f"{H}/m14/ncnn_mem_a64"
        alone_models = [("dets", f"{C7}/dets_c7_int8kl", 240, 360, 1), ("yolopico", f"{PI}/yolopico_int8", 256, 384, 3),
                        ("nanodet", f"{O}/nanodet_int8kl", 256, 384, 3), ("yolov8n", f"{O}/yolov8n_int8", 256, 384, 3),
                        ("ssdlite", f"{O}/ssdlite_int8", 256, 384, 3), ("yolo11n", f"{Y}/yolo11n_int8", 256, 384, 3),
                        ("dets_fp32", f"{C7}/dets_c7_fp32", 240, 360, 1), ("yolopico_fp32", f"{PI}/yolopico_fp32", 256, 384, 3),
                        ("nanodet_fp32", f"{O}/nanodet", 256, 384, 3), ("yolov8n_fp32", f"{O}/yolov8n", 256, 384, 3),
                        ("ssdlite_fp32", f"{O}/ssdlite", 256, 384, 3), ("yolo11n_fp32", f"{Y}/yolo11n_fp32", 256, 384, 3)]
        M5 = f"{H}/sonar_edge_m5"
        crt_runs = [("small_360_cv_f0", f"{M5}/build/neon4/small_360_cv_f0/sonar-detect", "small_360_cv_f0"),
                    ("small_wide_360_cv_f0", f"{M5}/build/neon4/small_wide_360_cv_f0/sonar-detect", "small_360_cv_f0")]
        crt_args = (50, 40, 3)  # bench2/bench3: -n 50 latency, -n 40 throughput, 3 s before VmHWM
        crt_root = M5
    else:
        py = f"{H}/ncnnenv/bin/python"
        N, C7, PI, Y = f"{H}/sonar_edge_pi2/ncnn_bench", f"{H}/c7", f"{H}/pico", f"{H}/y11"
        S1, S3 = "1x360x240", "3x384x256"
        ncnn_models = [(f"{N}/dets_int8", S1), (f"{N}/dets", S1), (f"{C7}/dets_c7_int8kl", S1), (f"{C7}/dets_c7_int8", S1),
                       (f"{C7}/dets_c7_fp32", S1), (f"{PI}/yolopico_int8", S3), (f"{PI}/yolopico_fp32", S3),
                       (f"{N}/nanodet_int8kl", S3), (f"{N}/nanodet_int8", S3), (f"{N}/nanodet", S3),
                       (f"{N}/yolov8n_int8", S3), (f"{N}/yolov8n", S3), (f"{N}/ssdlite_int8", S3), (f"{N}/ssdlite", S3),
                       (f"{Y}/yolo11n_int8", S3), (f"{Y}/yolo11n_fp32", S3)]
        ort_models = []  # no onnxruntime build for the Pi 2
        alone_bin = f"{H}/ncnn_m14/ncnn_mem"
        alone_models = [("dets", f"{N}/dets_int8", 240, 360, 1), ("yolopico", f"{PI}/yolopico_int8", 256, 384, 3),
                        ("nanodet", f"{N}/nanodet_int8kl", 256, 384, 3), ("yolov8n", f"{N}/yolov8n_int8", 256, 384, 3),
                        ("ssdlite", f"{N}/ssdlite_int8", 256, 384, 3), ("yolo11n", f"{Y}/yolo11n_int8", 256, 384, 3)]
        P2 = f"{H}/sonar_edge_pi2"
        crt_runs = [(f"{m}_{v}", f"{P2}/build/{v}/{m}/sonar-detect", "small_360_cv_f0")
                    for m in ("small_360_cv_f0", "small_wide_360_cv_f0") for v in ("neon4", "neon1")]
        crt_args = (None, None, 8)  # bench_pi2: ~25 s repeats, ~60 s per copy, 8 s before VmHWM
        crt_root = P2

    for name, binp, sub in crt_runs:
        step(f"crt_{name}", lambda b=binp, s=sub: crt(crt_root, b, s, *crt_args))
        time.sleep(15)
    for path, shape in ncnn_models:
        step(f"wheel_ncnn_{os.path.basename(path)}", lambda p=path, s=shape: wheel(py, p + ".ncnn.param", s))
    for path in ort_models:
        step(f"wheel_ort_{os.path.basename(path).split('.')[0]}", lambda p=path: wheel(py, p))
    for name, path, w, h, c in alone_models:
        for t in (1, 4):
            step(f"alone_{name}_t{t}", lambda p=path, w=w, h=h, c=c, t=t: alone(alone_bin, p, w, h, c, t))
    if BOARD == "pi4":
        old = f"{H}/sonar_edge_e2e/e2e_timing_pi4.json"
        if os.path.exists(old) and not os.path.exists(f"{RAW}/e2e_timing_pi4.before.json"):
            sh(f"cp {old} {RAW}/e2e_timing_pi4.before.json")

        def e2e():
            subprocess.run(["python3", f"{H}/sonar_edge_e2e/pi_time.py"], capture_output=True, text=True, check=True)
            return json.load(open(old))
        step("e2e_pi_time", e2e)
    info.update({"end": time.strftime("%F %T"), "temp_end_c": temp(), "throttled_end": thr(), "thermal_events": EVENTS})
    json.dump(info, open(f"{OUT}/board.json", "w"), indent=1)
    print("ALL DONE", time.strftime("%T"), flush=True)


main()
