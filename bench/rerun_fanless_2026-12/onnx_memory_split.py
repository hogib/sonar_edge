"""M15: split of the ONNX Runtime peak memory (VmHWM, Python process) on the Pi 4, fanless.
Runs ON the Pi 4 with ~/ortenv/bin/python, the interpreter of the paper's ONNX Runtime timings
(pi_latency.py). Each stage is a fresh process, repeated three times:
  python      : the interpreter alone
  numpy       : + import numpy (pi_latency.py imports it)
  ort_import  : + import onnxruntime
  session     : + InferenceSession of the model (intra-op threads 1, ORT_ENABLE_ALL), no inference
  full        : pi_latency.py bench <model> --threads 1 (the paper's run; its one-thread VmHWM is the
                paper's memory value: warm-up + 3 x 50 inferences)
Thermal rule: wait below 55 C before each process; stop at >= 75 C or a throttle flag.
Usage: ~/ortenv/bin/python onnx_memory_split.py > onnx_memory_split.json"""
import json, os, subprocess, sys, time

H = os.path.expanduser("~")
PY = f"{H}/ortenv/bin/python"
MODELS = {"Det-S": f"{H}/sonar_edge_cv/ort/small_360_cv_f0.onnx",
          "Det-W": f"{H}/sonar_edge_cv/ort/small_wide_360_cv_f0.onnx"}
HWM = "import re; print(re.search(r'VmHWM:\\s*(\\d+)', open('/proc/self/status').read()).group(1))"
STAGES = {
    "python": "",
    "numpy": "import numpy",
    "ort_import": "import numpy, onnxruntime",
    "session": ("import numpy, onnxruntime as ort; so = ort.SessionOptions(); so.intra_op_num_threads = 1; "
                "so.inter_op_num_threads = 1; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; s = ort.InferenceSession('{m}', so, providers=['CPUExecutionProvider'])"),
}


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def temp():
    return float(sh("vcgencmd measure_temp").split("=")[-1].rstrip("'C"))


def cool():
    while temp() >= 55:
        time.sleep(5)
    if sh("vcgencmd get_throttled").split("=")[-1] != "0x0":
        sys.exit("throttle flag set")


res = {"python": [], "numpy": [], "ort_import": [], "session": {}, "full": {}, "unit": "VmHWM kB (KiB)"}
for rep in range(3):
    for st in ("python", "numpy", "ort_import"):
        cool()
        res[st].append(int(sh(f'{PY} -c "{STAGES[st]}; {HWM}"' if STAGES[st] else f'{PY} -c "{HWM}"')))
    for name, m in MODELS.items():
        cool()
        res["session"].setdefault(name, []).append(int(sh(f'{PY} -c "{STAGES["session"].format(m=m)}; {HWM}"')))
        cool()
        out = f"/tmp/m15_full_{name}.json"
        subprocess.run(f"{PY} {H}/c7/pi_latency.py bench {m} --threads 1 --out {out}", shell=True,
                       capture_output=True, text=True)
        t = temp()
        if t >= 75:
            sys.exit(f"thermal event {t}")
        try:
            d = json.load(open(out))
        except Exception:
            d = {}
        def find(x):
            if isinstance(x, dict):
                if "vmhwm" in x:
                    yield int(str(x["vmhwm"]).split()[0])
                for v in x.values():
                    yield from find(v)
            elif isinstance(x, list):
                for v in x:
                    yield from find(v)
        hw = list(find(d))
        res["full"].setdefault(name, []).append(max(hw) if hw else None)
res["temp_end_c"] = temp()
res["throttled_end"] = sh("vcgencmd get_throttled").split("=")[-1]
print(json.dumps(res, indent=1))
