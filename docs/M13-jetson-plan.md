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
