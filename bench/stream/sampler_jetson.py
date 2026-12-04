"""Board sampler for stream runs on the Jetson Nano (M13 addendum); the Jetson counterpart of sampler.py.
Every PERIOD s append  t_unix, temp_c, arm_hz, throttled, load1, cpu_pct  to OUT.csv (same columns as
sampler.py: temp_c is the hottest thermal zone, arm_hz the lowest CPU clock, throttled "na"), and log
tegrastats (power rails) every second to OUT.tegra. Thermal rule: at 75 C the stream client is stopped
and "HOT" is written to OUT.hot. Python 3.6.

  python3 sampler_jetson.py OUT.csv DURATION [PERIOD]
"""
import glob
import os
import signal
import subprocess
import sys
import time

ZONES = [z + "/temp" for z in glob.glob("/sys/devices/virtual/thermal/thermal_zone*")
         if open(z + "/type").read().strip() not in ("PMIC-Die", "thermal-fan-est")]
LIMIT_C = 75.0


def cpu_times():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]


def main():
    out, duration = sys.argv[1], float(sys.argv[2])
    period = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    base = out[:-4] if out.endswith(".csv") else out
    teg = subprocess.Popen(["sudo", "-n", "tegrastats", "--interval", "1000"], stdout=open(base + ".tegra", "w"),
                           stderr=subprocess.DEVNULL, preexec_fn=os.setsid)

    def stop(*_):
        subprocess.run(["sudo", "-n", "pkill", "-x", "tegrastats"])
        try:
            os.killpg(teg.pid, signal.SIGTERM)
        except OSError:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    t_end = time.time() + duration
    tot0, idle0 = cpu_times()
    with open(out, "w") as f:
        f.write("t_unix,temp_c,arm_hz,throttled,load1,cpu_pct\n")
        while time.time() < t_end:
            temp = max(int(open(z).read()) for z in ZONES) / 1000.0
            clk = min(int(open("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % i).read()) for i in range(4))
            load1 = open("/proc/loadavg").read().split()[0]
            tot, idle = cpu_times()
            cpu = 100.0 * (1 - (idle - idle0) / max(1, tot - tot0))
            tot0, idle0 = tot, idle
            f.write("%.3f,%.1f,%d,na,%s,%.1f\n" % (time.time(), temp, clk * 1000, load1, cpu))
            f.flush()
            if temp >= LIMIT_C:
                open(base + ".hot", "w").write("HOT %.1f C at %.0f\n" % (temp, time.time()))
                subprocess.run(["pkill", "-f", "sonar-edge-run --stream"])
            time.sleep(period)
    stop()


if __name__ == "__main__":
    main()
