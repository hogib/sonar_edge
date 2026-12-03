"""M13 §3: power and energy per frame on the Jetson Nano at the sonar frame rate.

A paced loop starts one inference every 1/15 s (no catch-up: a frame whose start is already late is
counted as missed and the schedule moves on) for a fixed duration, with tegrastats at 100 ms.
Network only, as in the cost table. Inputs: the 10 timing frames for the C runtime; fixed random
inputs of the model's shape for ncnn and TensorRT (dense networks, so the content does not change
the work). Default frequency scaling at MAXN (no jetson_clocks), as a vehicle would run the board.

  python3      energy.py idle --seconds 300
  python3      energy.py trt  trt/yolov8n_fp16.engine --seconds 300          (system Python 3.6: tensorrt)
  .venv/python energy.py c    small_360_cv_f0 --seconds 300                  (runtime as a .so via ctypes)
  .venv/python energy.py ncnn pi4/.../yolov8n_int8.ncnn.param 3x384x256 --threads 4 --seconds 300
Each run appends one record to results/energy.json (key from --tag, default derived from the args).
"""
import argparse
import ctypes
import glob
import json
import os
import time

import numpy as np

import jcommon as J

ROOT = os.path.expanduser("~/sonar_edge_jetson")


def c_runner(model):
    """The repo's runtime with the Pi 4 weights of `model` (e.g. small_360_cv_f0) as a shared library;
    se_forward on the 10 timing frames."""
    so = "%s/build/lib_%s.so" % (ROOT, model)
    if not os.path.exists(so):
        w = "%s/pi4/sonar_edge_m5/models_neon4/%s/weights.h" % (ROOT, model)
        err = J.sh("mkdir -p %s/build && gcc -std=c11 -O2 -mcpu=cortex-a57 -fPIC -shared "
                   "-DSE_WEIGHTS_H='\"%s\"' -o %s %s/runtime/sonar_edge.c 2>&1" % (ROOT, w, so, ROOT))
        assert os.path.exists(so), err
    lib = ctypes.CDLL(so)
    lib.se_forward.restype = ctypes.c_void_p
    lib.se_forward.argtypes = [ctypes.c_void_p]
    pgm = ROOT + "/pi4/sonar_edge_m5/pgm/small_360_cv_f0"
    f = sorted(glob.glob(pgm + "/*.pgm"), key=lambda p: int(os.path.basename(p)[:-4]))
    frames = []
    for p in f[:: len(f) // 10][:10]:
        raw = open(p, "rb").read()
        frames.append(np.frombuffer(raw[-360 * 240:], dtype=np.uint8).copy())  # binary P5 360x240, 8-bit
    ptrs = [a.ctypes.data for a in frames]
    k = [0]

    def run():
        lib.se_forward(ptrs[k[0] % 10])
        k[0] += 1
    run.keep = (frames, lib)  # the pointers in ptrs must stay valid
    return run


def ncnn_runner(param, shape, threads):
    import re
    import ncnn
    outs = sorted({t for l in open(param) for t in l.split() if re.fullmatch(r"out\d+", t)})
    net = ncnn.Net()
    net.opt.num_threads = threads
    net.load_param(param)
    net.load_model(param[:-6] + ".bin")
    a = np.random.default_rng(0).random(tuple(map(int, shape.split("x"))), dtype=np.float32)
    x = ncnn.Mat(a)

    def run():
        ex = net.create_extractor()
        ex.input("in0", x)
        for o in outs:
            ex.extract(o)
    run.keep = (a, x, net)
    return run


def trt_runner(engine_path):
    """TensorRT 8.2 engine with CUDA memory from libcudart via ctypes (no pycuda on the board)."""
    import tensorrt as trt
    cuda = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
    eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(engine_path, "rb").read())
    ctx = eng.create_execution_context()
    host, dev = [], []
    for i in range(eng.num_bindings):
        h = np.ascontiguousarray(np.random.RandomState(0).random_sample(tuple(eng.get_binding_shape(i)))
                                 .astype(trt.nptype(eng.get_binding_dtype(i))))
        p = ctypes.c_void_p()
        assert cuda.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(h.nbytes)) == 0
        host.append((h, eng.binding_is_input(i)))
        dev.append(p)
    bindings = [p.value for p in dev]

    def run():
        for (h, is_in), p in zip(host, dev):
            if is_in:
                cuda.cudaMemcpy(p, ctypes.c_void_p(h.ctypes.data), ctypes.c_size_t(h.nbytes), 1)  # H2D
        ctx.execute_v2(bindings)
        for (h, is_in), p in zip(host, dev):
            if not is_in:
                cuda.cudaMemcpy(ctypes.c_void_p(h.ctypes.data), p, ctypes.c_size_t(h.nbytes), 2)  # D2H
    run.keep = (eng, ctx, host, dev)
    return run


def paced(run, fps, seconds):
    period = 1.0 / fps
    for _ in range(20):  # warm-up
        run()
    lat, missed = [], 0
    t0 = time.perf_counter()
    n = int(seconds * fps)
    hot = None
    for i in range(n):
        if i % int(10 * fps) == 0 and J.max_temp() >= J.LIMIT_C:  # thermal rule, checked every 10 s
            hot = {"frame": i, "temps": J.temps()}
            n = i
            break
        start = t0 + i * period
        now = time.perf_counter()
        if now > start + period:  # this slot is already over: count it as missed
            missed += 1
            continue
        if now < start:
            time.sleep(start - now)
        t1 = time.perf_counter()
        run()
        lat.append(1e3 * (time.perf_counter() - t1))
    wall = max(time.perf_counter() - t0, n * period)  # the schedule spans n periods
    lat = np.array(lat)
    return {"hot_abort": hot, "frames": len(lat), "missed": missed, "wall_s": wall, "fps": len(lat) / wall,
            "lat_ms_p50": float(np.median(lat)), "lat_ms_p99": float(np.percentile(lat, 99)),
            "lat_ms_max": float(lat.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["idle", "c", "ncnn", "trt"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--tag")
    a = ap.parse_args()
    os.chdir(ROOT)
    for d in ("logs", "results"):
        if not os.path.isdir(d):
            os.makedirs(d)
    tag = a.tag or "_".join([a.mode] + [os.path.basename(x).split(".")[0] for x in a.args[:1]] +
                            (["t%d" % a.threads] if a.mode == "ncnn" else []) + ["%ds" % a.seconds])
    state = J.board_state()
    J.wait_cool(50.0)
    run = None
    if a.mode == "c":
        run = c_runner(a.args[0])
    elif a.mode == "ncnn":
        run = ncnn_runner(a.args[0], a.args[1], a.threads)
    elif a.mode == "trt":
        run = trt_runner(a.args[0])
    with J.Power("logs/energy_%s.tegra" % tag) as pw:
        if run is None:
            time.sleep(a.seconds)
            r = {"wall_s": a.seconds}
        else:
            r = paced(run, a.fps, a.seconds)
    s = pw.summary(skip_s=2.0)
    r.update({"mode": a.mode, "args": a.args, "threads": a.threads, "target_fps": a.fps, "board_before": state,
              "power": s})
    if run is not None:
        p = s["mean_mw"].get("POM_5V_IN", 0.0)
        r["energy_mj_per_frame"] = p / r["fps"] if r["fps"] else None  # mW / (frames/s) = mJ/frame
    path = "results/energy.json"
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[tag] = r
    json.dump(allr, open(path, "w"), indent=1)
    print(tag, json.dumps({k: r.get(k) for k in ("fps", "missed", "lat_ms_p50", "energy_mj_per_frame")}),
          json.dumps(s["mean_mw"]), "hot" if s["hot"] else "", flush=True)


if __name__ == "__main__":
    main()
