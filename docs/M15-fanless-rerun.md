# M15: Fanless rerun of every Raspberry Pi measurement (2026-12-20/21)

## Why

The Raspberry Pi numbers of the JOE paper were collected over several milestones (M5, M7, M9, M11,
M14), with different sessions, senders and, for the Pi 4 30-minute stream, a faulty Ethernet link
that had renegotiated at 100 Mbit/s. M15 repeats every Pi measurement in the paper in one session
per board, with the same scripts, models, inputs, repeat counts and thread settings, so that the
published values come from one consistent setup.

## Setup

- **Boards, bare:** no heat sink and no fan on either board (a fan and heat sink bought for the Pi 4
  were removed before the session).
  - Raspberry Pi 4 Model B Rev 1.5: Linux 6.18.60+rpt-rpi-v8, 64-bit Debian 13, `ondemand` governor.
  - Raspberry Pi 2 Model B Rev 1.1: Linux 6.18.50+rpt-rpi-v7, 32-bit Raspbian 13, `ondemand` governor.
- **Software:** the C int8 runtime of this repository (M5 build flags); ncnn 1.0.20261020 (pip wheel
  and the M14 standalone program); ONNX Runtime 1.31.1 (Pi 4 only; no build for the Pi 2).
- **Streaming sender:** `mouseb`, a wired x86 computer, its port negotiated at 1 Gbit/s. The Pi 4
  port negotiated at 1 Gbit/s (round trip from the sender 0.38 ms with 1400-byte packets); the Pi 2
  has a 100 Mbit/s port (0.97 ms). The Jetson stream of M13 used the same sender.
- **Thermal rule:** wait for the board to cool before each step; a step that reaches 75 °C or sets a
  throttle flag is repeated after cooling below 55 °C; a second event stops the board.

## Method

- `rerun.py` runs on each board and reuses the paper's scripts unchanged:
  - `pi_latency.py bench` for ncnn (wheel) and ONNX Runtime: 10 warm-up runs, 3 × 50 timed runs,
    1 and 4 threads, one process per model and thread count, VmHWM including Python;
  - the M14 standalone ncnn program for memory without Python;
  - the C runtime (M5 method): latency over ten frames repeated, throughput of four independent
    processes, VmHWM;
  - `sonar_edge_e2e/pi_time.py` for the latency from the fan image (Pi 4).
- Every step is logged in `raw/<board>/steps.jsonl` with start, end and maximum temperature, the
  minimum clock and the throttle flags.
- Streaming: `bench/stream/run_stream.py` unchanged, driven by `stream_m15.py` with the server on
  the sender (`srv_mouseb.sh`): a correctness check against file processing, the one-minute sweep,
  and the 30-minute runs at 15 frames/s (Pi 4 one worker, Pi 2 three workers, newest-frame policy).
- `onnx_memory_split.py` (Pi 4): peak memory of the ONNX Runtime process in stages, three times each
  (Python alone; with numpy; with onnxruntime imported; with the session created; the full timed run).
- `compare.py` writes `summary.json` and `comparison.md` (every paper value against the rerun);
  `paper_values.py` writes `paper_values.json`, the values as printed in the paper.
- Memory in the paper is now in decimal MB throughout: VmHWM is in KiB, MB = KiB × 1024 / 10⁶.
  Earlier tables had mixed MiB and kB/1000 under the label MB.

## Results

- **No thermal events, no throttle flag on either board.** Pi 4 maximum 74.0 °C (Det-W, four C
  runtime processes); Pi 2 maximum 55.1 °C. All 50 Pi 4 and 32 Pi 2 bench steps ran once, without
  errors.
- **Bench:** of about 110 values, all but five lie within 5 % of the paper (`comparison.md`):

| Value | Paper | Rerun |
|---|---|---|
| Det-W, ONNX Runtime, 1 thread (ms) | 48.7 | 51.3 |
| YOLO11n, ONNX Runtime, 1 thread (ms) | 244.3 | 231.5 |
| YOLO11n, ncnn standalone peak, Pi 4 int8 / fp32 (MiB) | 28.1 / 53.5 | 26.7 / 48.7 |
| ONNX Runtime peak, Det-S / Det-W (MiB) | 58.1 / 58.7 | 64.6 / 65.0 |

  The ONNX Runtime peak of the paper came from the M7 method; the `pi_latency.py` VmHWM gave 64.6 MiB
  in November as well, so the difference is the method, not the board.
- **ONNX Runtime memory split** (median of three, MB): Python 9.4; with numpy 26.5; with onnxruntime
  imported 46.5; with the Det-S session 55.4 (Det-W 55.9); full run 67.8 (Det-W 68.2). The
  interpreter and the engine thus account for 46.5 of the 67.8 MB (M7: 45.5 of 58.1).
- **Streaming, correctness:** streamed output identical to file processing on all 195 frames of the
  reference recording, for Det-S and Det-S with the segmentation head, on both boards.
- **Streaming, one-minute sweep:** within 2.6 % of the paper on both boards.
- **Streaming, 30 minutes at 15 frames/s:**

| | Pi 4, paper | Pi 4, rerun | Pi 2, paper | Pi 2, rerun |
|---|---|---|---|---|
| Processed (frames/s) | 15.0 | 15.0 | 14.97 | 14.82 |
| Dropped (%) | 0.03 | 0.01 | 0.23 | 1.21 |
| Latency median / 95th / 99th (ms) | 29.9 / 31.9 / 47.3 | 22.3 / 23.7 / 39.2 | 144.6 / 149.0 / 160.1 | 144.6 / 161.2 / 209.7 |
| Processing per frame (ms) | 21.8 | 21.8 | 135.0 | 136.3 |
| Maximum temperature (°C) | 56.9 | 57.4 | 50.3 | 51.9 |

  The Pi 4 latency is lower because the paper's run went over a link that had fallen back to
  100 Mbit/s (about 8 ms of transfer per frame); the processing time is unchanged. The Pi 2, on the
  same 100 Mbit/s port as before, dropped more frames and had a longer tail; its median latency and
  processing time are unchanged.
- **Pi 2 first attempt (discarded):** the first Pi 2 30-minute run stopped writing on the board
  about 7 minutes in (last result and temperature sample at 00:34, 6,567 of 27,000 frames), while the
  sender kept receiving acknowledgements until 00:57 (26,817 of 27,000). The board then refused new
  SSH connections and needed a power cycle; its journal is not persistent, so the cause is not
  recorded. The pattern, processing continuing while nothing more reached the SD card, points to a
  write stall of the card (SD card "SL16G", manufactured 12/2016); temperature (50 °C), clock (900 MHz) and throttle
  flags were normal. The repeat (`stream/pi2_long_retry/`) ran with an external monitor over one
  persistent SSH session: no kernel errors, at most 6 MB of dirty pages, minimum 436 MB available,
  maximum 51.9 °C. Its result is the one reported.

## Paper changes (JOE, same day)

All Pi cells and the sentences that depend on them were updated to `paper_values.json`. Ratios
recomputed from the MB values: the runtime needs about 28 times less memory than ONNX Runtime run
from Python (was 25) and about a third of the standalone ncnn memory (unchanged); ncnn int8 speed
ratios (9.4 to 11.6 times) unchanged. The supplement keeps the earlier Pi 4 30-minute run over the
100 Mbit/s link (median 29.9 ms at the same 21.8 ms of processing) in one sentence.

## Limitations

- One session per board: run-to-run variation is not estimated, apart from the agreement with the
  earlier milestones (within 5 % for nearly all values).
- The Pi 2's higher frame drop in the 30-minute run cannot be separated from variation of its old SD
  card, which also caused the discarded first attempt.
- The ONNX Runtime memory split is cumulative (each stage includes the previous ones); it attributes
  memory to stages of loading, not to components exclusively.
- The Jetson Nano was not remeasured (board returned after M13); its values stand from M13.
