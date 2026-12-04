# M14: ncnn memory and latency without Python (pre-registered 2026-12-04, before any run)

## Why

The paper's Table VI gives peak memory for the C runtime as a standalone program (2.3 MB for Det-S),
but for ONNX Runtime (58.1 / 58.7 MB) as whole Python processes. Those figures include the
interpreter, numpy and the engine; the interpreter plus ONNX Runtime alone take about 45.5 MB (M7 §3).
The ncnn memory figures (Pi 4 40.9–68.7 MiB, Pi 2 32.2–60.9 MiB, `bench/baselines/int8_ncnn.json`)
were also taken from Python processes and are reported only in one sentence of Supplement S5. A
reviewer comparing 2.3 MB with tens of MB would be comparing a program with an interpreter. M14
measures ncnn the way the C runtime was measured: a standalone C++ program.

## What

- **Engine:** ncnn built from the source tag `20261020`, the version of the pip wheel used for
  every ncnn number in the paper. Release build, OpenMP on, Vulkan off, tools off.
  - Pi 4: cross-compiled on the laptop (`aarch64-linux-gnu`), statically linked.
  - Pi 2: built on the board, with cmake from pip.
  - Both use ncnn's default compiler flags and its runtime CPU dispatch, as the pip wheel does.
    Amended 2026-12-04, before any timed run: the first Pi 2 build used
    `-mcpu=cortex-a7 -mfpu=neon-vfpv4` and failed to compile ncnn's fp16 paths. The Pi 4 build
    with `-mcpu=cortex-a72` was rebuilt the same way, for consistency with the wheel.
    Second amendment, same day: Raspbian's GCC targets ARMv6 by default, so the build without flags
    had no NEON. Its first two Pi 2 runs were much slower than the wheel: Det-S with 4 threads
    101 ms against 34.1 ms, YOLOv8-pico with 1 thread 464 ms against 215 ms. They were discarded.
    The Pi 2 build now uses the flags of ncnn's own `arm-linux-gnueabihf` toolchain file,
    `-march=armv7-a -mfpu=neon -mfloat-abi=hard`.
- **Program:** `bench/ncnn_standalone/ncnn_mem.cpp`.
  - Loads one `.param`/`.bin` pair and runs the network on a fixed input of the network's size
    (seeded pseudo-random values; ncnn's speed does not depend on the values).
  - Uses 10 warm-up runs, then 3 × 50 timed runs, with 1 or 4 threads.
  - Prints the mean ms per run and the process's `VmHWM`. `VmHWM` is also read before the model is
    loaded, to give the process's own baseline.
  - One process per model and thread count, as in `pi_latency.py`.
- **Models:** the same int8 ncnn files as the paper's Table VI and Supplement table S-engines:
  - Det-S (KL table, latency only);
  - YOLOv8-pico, YOLOv8n, YOLO11n and SSDLite (percentile tables);
  - NanoDet-Plus-m (default table).

  Also the fp32 files of the same models, for the memory comparison with ONNX Runtime fp32.
- **Boards:** Pi 4 (when its Ethernet cable is back) and Pi 2, default clocks, as in M5. The
  thermal rule applies: pause at 75 °C or on a throttle flag until below 55 °C; stop the board if
  it happens twice.

## Reading (fixed now)

- **Main target: peak memory.** Table VI's memory column gets the standalone ncnn int8 values, and
  the text states that the ONNX Runtime figures include the Python interpreter.
- **The paper's ncnn latencies stay as they are,** measured through the Python wheel.
- **Latency cross-check:** if the standalone latency differs from them by more than 10% for any
  model on one thread, this is reported, and the user decides whether the table changes. Below 10%,
  the standalone latencies are only recorded here.
- **Pi 2 memory:** the values go to Supplement S5 next to the Pi 4 ones.

## Results: Raspberry Pi 2 (2026-12-04, 12:35–12:50)

The build used ncnn 20261020 with `-march=armv7-a -mfpu=neon -mfloat-abi=hard`. There was no thermal
event; the maximum temperature was 50.8 °C. The raw results are in
`bench/ncnn_standalone/results/pi2.jsonl`; the discarded runs of the build without NEON are in
`pi2_noneon_discarded.jsonl`.

| Model (int8) | 1 thread, ms (paper) | 4 threads, ms (paper) | Largest difference | Peak memory, MiB: standalone (Python) |
|---|---|---|---|---|
| Det-S | 87.8 (91.4) | 34.3 (34.1) | 3.9% | 8.3 (32.2) |
| YOLOv8-pico | 210.3 (215.4) | 133.5 (131.2) | 2.4% | 13.8 (38.8) |
| NanoDet-Plus-m | 738.1 (751.7) | 311.5 (318.2) | 2.1% | 19.1 (45.4) |
| YOLOv8n | 862.3 (879.7) | 319.8 (321.9) | 2.0% | 35.6 (60.9) |
| SSDLite | 1010.2 (1050.6) | 374.9 (391.2) | 4.2% | 27.6 (52.9) |
| YOLO11n | 965.5 (988.2) | 347.0 (352.4) | 2.3% | 27.9 (52.4) |

**Reading, as pre-registered.**
- **Latency:** every model is within 10% of the Python-wheel timings, so the paper's ncnn latencies
  stand.
- **Memory:** without Python, ncnn needs a quarter (Det-S) to three fifths (YOLOv8n) of the memory
  the Python processes used. The process's own baseline is 2.9 MiB.
- **Pending:** the Pi 4 runs, for Table VI's memory column.

## Results: Raspberry Pi 4 (2026-12-04, 17:53–18:07)

Static aarch64 build of `ncnn_mem.cpp` (ncnn 20261020, default flags, cross-compiled), run by
`bench/ncnn_standalone/run_pi4.sh` on the same files as the paper's Pi 4 ncnn timings (Det-S:
`c7/dets_c7_int8kl`). No thermal event; the maximum temperature was 65.7 °C. Raw results:
`bench/ncnn_standalone/results/pi4.jsonl` and `pi4.log`.

| Model (int8) | 1 thread, ms (paper) | 4 threads, ms (paper) | Largest difference | Peak memory, MiB: standalone (Python) | fp32 standalone, MiB |
|---|---|---|---|---|---|
| Det-S | 11.6 (11.9) | 5.5 (5.8) | 5.8% | 6.6 (40.9) | 14.4 |
| YOLOv8-pico | 26.4 (27.5) | 19.5 (19.7) | 4.2% | 12.4 (46.9) | 13.7 |
| NanoDet-Plus-m | 108.6 (111.9) | 63.1 (62.7) | 3.0% | 17.8 (52.4) | 21.2 |
| YOLOv8n | 129.8 (131.6) | 68.2 (68.2) | 1.4% | 35.5 (68.7) | 75.4 |
| SSDLite | 133.5 (136.8) | 76.3 (76.7) | 2.4% | 26.3 (60.6) | 40.2 |
| YOLO11n | 135.7 (137.8) | 70.5 (70.0) | 1.5% | 28.1 (61.1) | 53.5 |

Memory is the larger of the 1- and 4-thread peaks. The process's own baseline is 1.3 MiB.

**Reading, as pre-registered.**
- **Latency:** every model is within 10% of the Python-wheel timings, so the paper's ncnn latencies
  stand.
- **Memory:** standalone int8 ncnn needs 6.6 MiB (Det-S) to 35.5 MiB (YOLOv8n), against 40.9–68.7
  MiB from Python. Table VI's memory column can now be filled for ncnn.
- **Effect on a paper claim (for the user to decide):** the Discussion's "25 times less memory in
  the integer runtime than under a general inference engine" compares the C runtime (2.3 MB) with
  ONNX Runtime run from Python (58.1 MB). Against standalone ncnn int8 on the same network
  (6.6 MiB), the C runtime needs about a third of the memory.
