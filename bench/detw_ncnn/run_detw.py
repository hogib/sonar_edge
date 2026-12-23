"""M18: refined Det-W under ncnn on the Raspberry Pi boards, with the M15 methods (bench/rerun_fanless_2026-12/rerun.py):
  wheel : ~/c7/pi_latency.py bench (ncnn wheel; 10 warm-up + 3 x 50, threads 1 and 4, one process per model)
  alone : the M14 standalone ncnn binary (peak resident memory without Python)
Runs ON the board:  setsid nohup python3 run_detw.py pi4|pi2 > run.log 2>&1 < /dev/null &
Models in ~/detw_ncnn: detw_fp32, detw_int8kl (KL table, ncnn's default, as Det-S is timed), detw_int8 (percentile).
Sanity: Det-S int8 (the file timed in the paper) is re-timed in the same session.
Thermal rule as M15: wait below 50 C (Pi 4: 55 C, the bare board idles near 51 C) before each step; a step that
reaches 75 C or sets a throttle flag is repeated once after cooling below 55 C; a second event stops the script."""
import json, os, subprocess, sys, threading, time

BOARD = sys.argv[1]
H = os.path.expanduser("~")
OUT = f"{H}/detw_ncnn"
RAW = f"{OUT}/raw"
os.makedirs(RAW, exist_ok=True)
START = 55.0 if BOARD == "pi4" else 50.0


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
    global EVENTS
    for attempt in (1, 2):
        wait = cool(START)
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
        except Exception as e:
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
        print(time.strftime("%T"), name, "attempt", attempt, "max", tmax, flags, "ERR " + err if err else "ok", flush=True)
        if not event:
            return res
        EVENTS += 1
        print(time.strftime("%T"), "THERMAL EVENT", name, EVENTS, flush=True)
        if EVENTS >= 2:
            print("STOP: second thermal event on this board", flush=True)
            sys.exit(2)
        cool(55.0)
    return res


def wheel(py, path, shape="1x360x240"):
    tag = os.path.basename(path).split(".")[0]
    out = f"{RAW}/wheel_ncnn_{tag}.json"
    r = subprocess.run([py, f"{H}/c7/pi_latency.py", "bench", path, "--threads", "1", "4", "--out", out, "--shapes", shape],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
    return json.load(open(out))


def alone(binp, path, t):
    r = subprocess.run([binp, path + ".ncnn.param", path + ".ncnn.bin", "240", "360", "1", str(t)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    if BOARD == "pi4":
        py, binp, dets = f"{H}/ortenv/bin/python", f"{H}/m14/ncnn_mem_a64", f"{H}/sonar_edge_cv/ort/dets_int8"
        mem = ["detw_int8kl", "detw_fp32"]
    else:
        py, binp, dets = f"{H}/ncnnenv/bin/python", f"{H}/ncnn_m14/ncnn_mem", f"{H}/sonar_edge_pi2/ncnn_bench/dets_int8"
        mem = ["detw_int8kl"]
    json.dump({"board": BOARD, "model": sh("cat /proc/device-tree/model | tr -d '\\0'"), "kernel": sh("uname -r"),
               "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
               "cooling": "none (bare board, no heat sink, no fan)", "start": time.strftime("%F %T"),
               "temp_start_c": temp(), "throttled_start": thr()}, open(f"{OUT}/board.json", "w"), indent=1)
    step("wheel_ncnn_dets_int8_sanity", lambda: wheel(py, dets + ".ncnn.param"))
    for tag in ("detw_int8kl", "detw_int8", "detw_fp32"):
        step(f"wheel_ncnn_{tag}", lambda t=tag: wheel(py, f"{OUT}/{t}.ncnn.param"))
    for tag in mem:
        for t in (1, 4):
            step(f"alone_{tag}_t{t}", lambda g=tag, t=t: alone(binp, f"{OUT}/{g}", t))
    print(time.strftime("%T"), "ALL DONE", flush=True)


main()
