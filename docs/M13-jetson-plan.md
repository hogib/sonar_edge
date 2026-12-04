# M13: Jetson Nano benchmark (plan, pre-registered before any timed run)

The JOE paper measured only boards without a graphics unit (Raspberry Pi 4 and Pi 2) and states
two limitations: the reference detectors were not run on an embedded GPU, and energy was not
measured. M13 measures the same models on an NVIDIA Jetson Nano, on its CPU and its GPU, with the
board's own power sensors. This file fixes the design and the reading of the results before the
first timed run. Code goes to `bench/jetson/`, results to `bench/jetson/*.json`.

## Board and software (as set up on 2026-12-03)

- **Board:** Jetson Nano Developer Kit, 4 GB (Tegra X1): 4 × Cortex-A57 at up to 1.479 GHz,
  128-core Maxwell GPU at up to 921.6 MHz, LPDDR4 at 1600 MHz. Heatsink, no fan.
- **System:** NVIDIA's SD-card image JetPack 4.6.1 (L4T R32.7.1, Ubuntu 18.04), not upgraded.
  CUDA 10.2, TensorRT 8.2.1.8, gcc 7.5.0.
- **Python for the CPU engines:** uv with Python 3.11, numpy 2.4.6, ncnn 1.0.20261020 (same as on
  the Pis), onnxruntime 1.28.0. ORT 1.31.1, used on the Pis, has no wheel for glibc 2.27, so the
  ONNX Runtime numbers are not from the same version.
- **Power mode:** MAXN (10 W), `nvpmodel -m 0`. Supply: 5 V 4 A barrel jack (J48 jumper).
- **Original card:** the board's previous SD card was imaged to the PC and verified (sha256
  c9e801ba…1b71) and is restored when M13 is done.

**Clocks.** Latency and throughput runs are made after `sudo jetson_clocks`, which fixes the CPU,
GPU and memory clocks at their maximum. This is NVIDIA's standard setting for benchmarks and
removes frequency scaling as a source of variance. The energy runs (§3) use the default
frequency scaling at MAXN, because that is how a vehicle would run the board and because
fixed clocks raise the idle power.

**Thermal rule** (as for the Pis): sample the thermal zones every second. If any zone reaches
75 °C, or the CPU or GPU clock drops below the locked value, pause until it is below 55 °C.
If this happens twice, stop and report.

## 1. CPU: the Raspberry Pi measurements repeated

Same models, frames, repetitions and scripts as the Pi 4 row of the cost table (paper Table
`tab:cost`). The only change is the compiler target (`-mcpu=cortex-a57`).
- **C runtime, int8:** Det-S and Det-W, one process (latency, 3 repeats of about 25 s over 10
  frames) and four independent processes (throughput), peak resident memory. The golden test is
  run first (it passed on 2026-12-03 for Det-S and the front end).
- **ncnn, int8 (percentile calibration):** Det-S, YOLOv8-pico, NanoDet-Plus-m, YOLOv8n,
  SSDLite and YOLO11n, with 1 and 4 threads, by `pi_latency.py bench`.
- **ONNX Runtime, fp32:** Det-S and Det-W, 1 thread.

## 2. GPU: TensorRT

- **Engines:** `trtexec` from the same ONNX files, batch 1, at fp32 and fp16, for all models
  in §1. Int8 is not possible: the Maxwell GPU of the Nano has no int8 support in TensorRT.
- **Timing:** `trtexec`, 10 s warm-up, at least 30 s timed. Reported: median latency per frame,
  including the copies of input and output between CPU and GPU (end-to-end in trtexec), and
  throughput. This is the network only, as in the cost table: no decoding and no NMS.
- **Accuracy check (fp16):** the fp16 engines of the fold-0 models run on every test frame of
  fold 0. The scores are compared with the same models in fp32 under ONNX Runtime on the laptop.
  If an fp16 engine changes mAP@0.5 by more than 0.5 points, that model's GPU timing is
  reported with that loss.

## 3. Energy

Power is read from the board's INA3221 sensors (`tegrastats`, 100 ms):
- `POM_5V_IN`: the power into the module;
- `POM_5V_CPU` and `POM_5V_GPU`: CPU and GPU rails.

The sensors measure the module, not the carrier board, Ethernet or USB, and this is stated in
the paper.

- **Idle:** 5 min with no load before each block of runs.
- **At the sonar frame rate:** each model is run paced at 15 frames/s, at its most efficient
  setting, for 5 min:
  - Det-S and Det-W: C runtime, one core;
  - reference detectors: TensorRT fp16 on the GPU, and ncnn int8 with 4 threads on the CPU.
  A setting that cannot sustain 15 frames/s is run at its maximum rate and marked.
- **Sustained run:** 30 min paced at 15 frames/s for Det-S (C, one core) and YOLOv8n (TensorRT
  fp16), with temperatures, to compare with the 30-minute Pi runs.

**Reported:**
- mean input power and power above idle, in W;
- energy per frame in mJ: mean power ÷ frames per second, both total and above idle.

## 4. Reading, fixed now

- **The paper changes in any case.** The cost table gains Jetson columns, and an energy table
  is added. The limitation "only processors without a graphics unit were measured" and the
  statement that energy was not measured are replaced by the results.
- **If a reference detector on the GPU reaches 15 frames/s with headroom** (latency below about
  44 ms, two-thirds of the frame period), the paper must say so plainly. The comparison then
  turns on energy, memory and the cost of the board, not on whether the frame rate is
  reachable. The text that the reference detectors "reached the frame rate of the sonar on these
  boards at best, with all processor cores in use" holds only for the CPU and must be
  reworded.
- **If Det-S on one CPU core uses less energy per frame than the best reference detector on the
  GPU**, the paper may say so, with the numbers. If not, it says that too.
- The Pi 4 numbers are not replaced. The Jetson CPU results are reported next to them, as a
  third ARM board.

## 5. Choices (decided by the user, 2026-12-03)

1. The two 30-minute sustained runs are made.
2. TensorRT fp32 timings go to the supplement; the paper reports fp16.
3. Power is from the barrel jack (5 V 4 A, J48 fitted).

## 6. Results (2026-12-04, run 23:23 to 05:07)

Raw data: `bench/jetson/results/*.json`, `bench/jetson/fp16_check.json`, tegrastats and run logs in
`bench/jetson/logs.tar.xz`. Tables: `bench/jetson/summary.md` (generated by `report.py`).

**Run notes.**
- The first attempt ended when the micro-USB cable was unplugged. Without the J48 jumper the board was
  powered from the PC's USB port, not the barrel jack. Nothing timed had been recorded by then. After
  the jumper was fitted, the whole run was restarted from the beginning on barrel-jack power.
- No measurement reached the 75 °C limit or showed a clock below the locked value. The maximum was
  62 °C, during ncnn with four threads.
- TensorRT 8.2 cannot import SSDLite's HardSwish operator (ONNX opset 14). It was rewritten as
  `x * HardSigmoid(x; 1/6, 1/2)` (`hardswish_rewrite.py`). The rewritten graph gives identical
  outputs under ONNX Runtime on all 439 fold-0 frames (max abs difference 0). SSDLite's TensorRT
  timing, fp16 outputs and energy run were made after the main run (`run_extra.sh`), with the same
  protocol.
- Deviation: the follow-up first failed to start. A syntax error in `bench_trt.py` blocked its
  launch, and a false-positive process check hid this for about 30 minutes. It ran from 04:24.
- The Pi 4's `models/` weight exports lack `SE_W_ELEMS`, which disables the NEON path. The Pi 4
  timings in the paper used `models_neon4`, so M13 used those too; the weights are identical.

**§1 CPU.**
- Det-S C int8: 28.0 ms on one core and 131 frames/s on four cores (Pi 4: 20.3 ms and 187). Det-W:
  68.9 ms and 48.4 frames/s.
- Both passed the golden test. Their detections on all fold-0 frames are byte-identical to the
  Pi 4's.
- ncnn int8 on one thread was 1.1 to 1.2 times slower than on the Pi 4. On four threads the
  reference detectors reached 15.8 to 19.3 frames/s (Pi 4: 13.0 to 15.9).

**§2 GPU.**
- TensorRT fp16 latency: 11.8 to 22.6 ms for the reference detectors (44 to 84 frames/s). Det-S took
  1.47 ms and Det-W 1.88 ms.
- YOLOv8-pico was slightly faster in fp32 (5.93 ms) than in fp16 (6.34 ms).
- The fp32 engines reproduce the ONNX fold-0 mAP exactly. fp16 changes it by −0.13 to +0.09
  points, so no model is above the 0.5-point limit.

**§3 Energy at 15 frames/s.**
- Idle power was 1.23 and 1.22 W.
- Det-S: 142 mJ/frame on one core (61 above idle) and 97 mJ on the GPU (16 above idle).
- Det-W: 96 mJ on the GPU. On one core it cannot sustain 15 frames/s: 14.2 frames/s, 225 of 4,500
  frames missed.
- Published reference detectors:
  - on the GPU: 188 to 259 mJ (104 to 178 above idle);
  - on four ncnn threads: 320 to 362 mJ, with 8 to 12 of 4,500 frames missed.
- YOLOv8-pico: 146 mJ on the GPU and 189 mJ on four threads.
- 30-minute runs, both with no frame missed:
  - Det-S on one core: 2.10 W, 140 mJ, max 45.5 °C;
  - YOLOv8n on the GPU: 2.78 W, 186 mJ, max 49.5 °C.

**Reading (§4).**
- The GPU case applies. Every reference detector stays far below 44 ms on the GPU, so the paper's
  statement that they reach the frame rate "at best, with all processor cores in use" now holds only
  for processor-only boards. It has been reworded on the paper branch `jetson`.
- Det-S on one CPU core uses less energy per frame than every published reference detector on the
  GPU (1.3 to 1.8 times less). On the GPU, Det-S uses 1.9 to 2.7 times less.
- Caveats:
  - the INA3221 measures the module input, not the whole carrier board;
  - above-idle values of tens of mJ are close to the sensor's resolution;
  - fixed random inputs were used for ncnn and TensorRT;
  - the processor-only boards have no energy figures.

**Paper.** The integration is drafted on the paper repo's branch `jetson`, which has not been merged
into main pending the user's review. It changes:
- Methods (platform and power measurement);
- a new Results subsection and table;
- the Discussion paragraph and limitations;
- the conclusion and abstract (249 words);
- the introduction's contribution list;
- the cover letter;
- Supplement S5 (Jetson paragraph, Jetson columns in the engine table, a TensorRT / fp16 / energy
  table).

## 7. Addendum (pre-registered 2026-12-04, before the timed run): 30-minute live stream

Requested after §6, to put the Jetson next to the Pi 4 and Pi 2 sustained stream runs of M9 §6.

**Protocol (as M9).**
- `sonar-stream` runs on the laptop, connected by wire to the same switch as the boards.
- It loops the same six DANS recordings at 15 frames/s.
- The Jetson runs `sonar-edge-run --stream` with Det-S (`models_neon4/small_360_cv_f0`, the §1 build),
  the `latest` policy and one worker, for 30 minutes.
- The board is in MAXN with default clocks (schedutil), as for the §3 energy runs. Like the Pis in M9,
  it is not locked.
- Command: `STREAM_LAPTOP_IP=<laptop wired IP> python3 bench/stream/run_stream.py jetson long`.
- `sampler_jetson.py` logs temperature, CPU clock and load every 2 s, and tegrastats every 1 s.
- Thermal rule: at 75 °C the client is stopped.

**Measured.** The same as M9 §6:
- frames processed and dropped;
- capture-to-result latency p50 / p95 / p99 / max;
- receive-to-result time and stage times;
- temperatures;
- additionally, the mean input power and energy per processed frame.

**Reading, fixed now.**
- Det-S takes 28.0 ms on one Jetson core (§1), against a 66.7 ms period, so 15 frames/s with under
  1% dropped is expected. If that holds, the Jetson is added to the sustained-run reporting next to
  the Pis (supplement, and one sentence in the Jetson subsection on the paper branch).
- If it does not hold (over 1% dropped, or a thermal stop), the result is reported as measured and
  the user decides how it enters the paper.
- The wired-link requirement is part of the protocol. Over Wi-Fi the round trip ranged from 3 to
  94 ms, so a Wi-Fi run would not be comparable with M9.

**Done so far (correctness, does not depend on the link).** On 2026-12-04, the PlasticContainer
recording (195 frames) was streamed to the Jetson over Wi-Fi with the queue policy. All 195 / 195
results were identical to laptop file mode with the same weights (`bench/stream/correctness.json`,
`jetson_small`). This run's latencies are not a timing result.

**Setup change (2026-12-04, before the timed run).** The laptop could not be wired, so the sender
is another wired machine on the same LAN, `mouseb`.
- **Machine:** x86-64 Arch Linux, 12 cores, Python 3.14, NIC `enp5s0`, 192.168.1.117.
- **Software:** the same repo runtime, `sonar-stream` built there, and the same six recordings,
  checked by sha256.
- **How the run is driven:** `run_stream.py` runs on mouseb, starts the server locally and controls
  the Jetson over ssh (Tailscale name).
- **Why this keeps the measurement valid:** latency is measured on the sender's clock alone (M9 §2),
  so changing the sender does not change what is measured. The difference is the link: the
  mouseb → Jetson round trip with 1400-byte pings was 0.90 / 1.13 / 1.71 ms (min / mean / max), against
  0.33 ms laptop → Pi 4 in M9. The network share of the latency is therefore slightly larger than in
  M9, and it is reported with the result.
- **Link checks on mouseb:** TCP throughput mouseb → Jetson was 934 Mbit/s (`tcp_path.py`, 500 MB;
  laptop → Pi 4 in M9: 941). Stream correctness, rerun with mouseb sending: 195 / 195 identical.
- **Timed run:** started 09:44, with mouseb otherwise idle (load average 0.04).

**Result (09:44–10:15).**

| | Jetson Nano, 1 worker | Pi 4, 1 worker (M9) |
|---|---|---|
| Frames processed | 27,000 / 27,000 (15.0 fps) | 26,993 / 27,000 |
| Dropped | 0 | 7 (0.03%) |
| Latency p50 / p95 / p99 / max | 39.6 / 47.9 / 54.6 / 145 ms | 29.9 / 31.9 / 47.3 / 352 ms |
| Deadline (66.7 ms) met | 99.94% of produced | 99.95% |
| Receive to result, p50 | 33.5 ms | 21.3 ms |
| Stages: front end / network / decode | 2.42 / 29.84 / 0.50 ms | 0.55 / 20.35 / 0.38 ms |
| CPU load, mean | 18% | 9% |
| Temperature start / end / max | 36.0 / 42.5 / 43.5 °C | 49.6 / 53.5 / 56.9 °C |
| Input power, energy per frame | 2.16 W, 144 mJ | not measured |

**Reading.**
- The pre-registered condition holds (under 1% dropped, no thermal stop). The Jetson was added to
  Table `tab:stream`, the Results text and Supplement S6 on the paper branch `jetson`.
- The energy figure, 144 mJ per frame, agrees with the §3 30-minute paced run of Det-S, which
  measured 140 mJ.
- The front end takes 2.4 ms here, against 0.55 ms on the Pi 4. It was not investigated; at a
  66.7 ms period it does not matter.

Raw files: `bench/stream/raw/jetson/`, `bench/stream/summary_jetson_long.json`. The correctness rerun
with mouseb sending is in `summary_jetson_correct_mouseb.json`; the `raw/jetson/correct_small.*`
files are from that rerun.
