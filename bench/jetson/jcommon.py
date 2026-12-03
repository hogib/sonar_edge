"""M13 helpers on the Jetson Nano: temperatures, clocks, cooling, and power logging with tegrastats.

Runs under both Pythons on the board (system 3.6 for TensorRT, uv 3.11 for ncnn/ORT), so no syntax
newer than 3.6. Thermal rule (docs/M13-jetson-plan.md): a run that reaches 75 C or whose clocks drop
below the locked value is repeated once after cooling below 55 C; if it happens again, stop.
"""
import glob
import os
import re
import signal
import subprocess
import time

ZONES = {}
for z in glob.glob("/sys/devices/virtual/thermal/thermal_zone*"):
    t = open(z + "/type").read().strip()
    if t not in ("PMIC-Die", "thermal-fan-est"):  # PMIC reads a fixed 50 C on the Nano; fan-est is derived
        ZONES[t] = z + "/temp"
GPU_FREQ = "/sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq"
LIMIT_C, COOL_C = 75.0, 55.0


def temps():
    return {k: int(open(p).read()) / 1000.0 for k, p in ZONES.items()}


def max_temp():
    return max(temps().values())


def clocks():
    cpu = [int(open("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % i).read()) for i in range(4)]
    return {"cpu_khz": cpu, "gpu_hz": int(open(GPU_FREQ).read())}


def wait_cool(limit=COOL_C, max_s=900):
    t0 = time.time()
    while max_temp() > limit and time.time() - t0 < max_s:
        time.sleep(5)
    return max_temp()


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True).stdout.strip()


def board_state():
    return {"nvpmodel": sh("sudo -n nvpmodel -q | tail -2 | tr '\\n' ' '"), "temps": temps(), "clocks": clocks(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


RAIL = re.compile(r"(POM_5V_IN|POM_5V_GPU|POM_5V_CPU) (\d+)/(\d+)")
TEMP = re.compile(r"(\w+)@([\d.]+)C")
FREQ = re.compile(r"CPU \[([^\]]*)\].*GR3D_FREQ (\d+)%@?(\d*)")


class Power:
    """tegrastats at a fixed interval into a file; summary() gives mean power per rail (mW), the
    maximum temperature per zone and the CPU/GPU clocks seen (MHz)."""

    def __init__(self, path, interval_ms=100):
        self.path, self.interval = path, interval_ms

    def __enter__(self):
        sh("sudo -n pkill -x tegrastats")
        if os.path.exists(self.path):
            os.remove(self.path)
        self.p = subprocess.Popen(["sudo", "-n", "tegrastats", "--interval", str(self.interval)],
                                  stdout=open(self.path, "w"), stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
        time.sleep(0.5)
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
        sh("sudo -n pkill -x tegrastats")
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
        except OSError:
            pass
        self.p.wait()

    def summary(self, skip_s=0.0):
        rails, tmax, cpu_mhz, gpu_mhz, n = {}, {}, set(), set(), 0
        skip = int(skip_s * 1000 / self.interval)
        for i, line in enumerate(open(self.path)):
            if i < skip:
                continue
            n += 1
            for name, cur, _avg in RAIL.findall(line):
                rails.setdefault(name, []).append(int(cur))
            for z, t in TEMP.findall(line):
                if z != "PMIC":
                    tmax[z] = max(tmax.get(z, 0.0), float(t))
            m = FREQ.search(line)
            if m:
                for c in m.group(1).split(","):
                    if "@" in c:
                        cpu_mhz.add(int(c.split("@")[1]))
                if m.group(3):
                    gpu_mhz.add(int(m.group(3)))
        mean = {k: sum(v) / len(v) for k, v in rails.items()}
        return {"samples": n, "interval_ms": self.interval, "mean_mw": mean, "max_temp_c": tmax,
                "cpu_mhz_seen": sorted(cpu_mhz), "gpu_mhz_seen": sorted(gpu_mhz),
                "hot": any(t >= LIMIT_C for t in tmax.values())}
