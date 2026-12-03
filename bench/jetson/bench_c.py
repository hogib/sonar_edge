"""M13 §1: the int8 C runtime on the Jetson Nano CPU, as M5 phase 3 on the Pi 4 (bench3.py there).

Same weights (Pi 4's sonar_edge_m5/models/<m>) and frames (10 evenly spaced test-fold-0 frames).
The runtime is the repo's current one, built with -mcpu=cortex-a57.
- golden test;
- all test-fold-0 frames -> detections, compared byte-for-byte with the Pi 4 NEON output;
- one-core latency (3 x `-n 50` over the 10 frames);
- four independent processes (`-n 40`), frames/s;
- peak resident memory (VmHWM).
Power and temperatures are logged with tegrastats during each timed part. Run after `sudo jetson_clocks`.
  python3 bench_c.py  -> c_runtime.json
"""
import filecmp
import glob
import json
import os
import subprocess
import time

import jcommon as J

ROOT = os.path.expanduser("~/sonar_edge_jetson")
PI = ROOT + "/pi4/sonar_edge_m5"
MODELS = {"small_360_cv_f0": "small_360_cv_f0", "small_wide_360_cv_f0": "small_360_cv_f0"}  # model -> pgm dir
CFLAGS = "-std=c11 -O2 -Wall -Wextra -Werror -pedantic -mcpu=cortex-a57"
LOGS = ROOT + "/logs"


def frames(m):
    return sorted(glob.glob("%s/pgm/%s/*.pgm" % (PI, MODELS[m])), key=lambda p: int(os.path.basename(p)[:-4]))


def sel(m):
    f = frames(m)
    return f[:: len(f) // 10][:10]


def ms(err):
    return float(err.split("mean ")[1].split(" ms")[0])


def run(b, m, n):
    return ms(subprocess.run([b, "-n", str(n)] + sel(m), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, check=True).stderr)


def build(m):
    dst = "%s/build/%s" % (ROOT, m)
    J.sh("rm -rf %s && mkdir -p %s && cp -r %s/runtime/. %s/" % (dst, dst, ROOT, dst))
    w = "%s/models_neon4/%s" % (PI, m)  # NEON-enabled export (SE_W_ELEMS), as timed on the Pi 4
    out = J.sh('make -s -C %s W=%s CFLAGS="%s" clean all 2>&1' % (dst, w, CFLAGS))
    golden = J.sh('make -s -C %s W=%s CFLAGS="%s" test 2>&1 | tail -1' % (dst, w, CFLAGS))
    return dst + "/sonar-detect", out or "ok", golden


def peak_mem(b, m):
    p = subprocess.Popen([b, "-n", "100000", sel(m)[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(8)
    st = dict(l.split(":", 1) for l in open("/proc/%d/status" % p.pid) if ":" in l)
    p.kill()
    p.wait()
    return {k: st[k].strip() for k in ("VmHWM", "VmRSS")}


def timed(fn, tag):
    """Run fn under the thermal rule: repeat once if hot or clocks dropped, stop if again."""
    for attempt in (1, 2):
        J.wait_cool(50.0)
        with J.Power("%s/%s.tegra" % (LOGS, tag)) as pw:
            r = fn()
        s = pw.summary()
        dropped = s["cpu_mhz_seen"] and min(s["cpu_mhz_seen"]) < 1479
        if not (s["hot"] or dropped):
            return r, s, attempt
        print("thermal/clock event in", tag, s, flush=True)
    raise SystemExit("stopped: thermal or clock event twice in " + tag)


def main():
    os.makedirs(LOGS, exist_ok=True)
    out = {"board": J.board_state(), "cflags": CFLAGS, "gcc": J.sh("gcc --version | head -1")}
    for m in MODELS:
        b, built, golden = build(m)
        r = {"build": built, "golden": golden}
        p = subprocess.run([b] + frames(m), stdout=subprocess.PIPE, universal_newlines=True, check=True)
        fn = "%s/dets_jetson_%s.txt" % (LOGS, m)
        with open(fn, "w") as f:
            for line in p.stdout.splitlines():
                a = line.split()
                a[0] = os.path.basename(a[0])
                f.write(" ".join(a) + "\n")
        ref = "%s/dets_neon4_%s.txt" % (PI, m)
        r["identical_to_pi4"] = filecmp.cmp(fn, ref, shallow=False) if os.path.exists(ref) else None
        r["latency_ms"], r["latency_power"], r["latency_attempt"] = timed(
            lambda: [run(b, m, 50) for _ in range(3)], "c_%s_t1" % m)

        def four():
            t0 = time.time()
            ps = [subprocess.Popen([b, "-n", "40"] + sel(m), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                   universal_newlines=True) for _ in range(4)]
            per = [ms(q.communicate()[1]) for q in ps]
            return {"per_proc_ms": per, "frames_per_s": 4 * 10 * 40 / (time.time() - t0)}

        r["four"], r["four_power"], r["four_attempt"] = timed(four, "c_%s_t4" % m)
        r["peak_mem"] = peak_mem(b, m)
        out[m] = r
        print(m, json.dumps(r), flush=True)
    json.dump(out, open(ROOT + "/results/c_runtime.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
