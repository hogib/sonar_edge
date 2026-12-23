# M18: the refined Det-W under ncnn

## Purpose

The paper compared the latency of the refined Det-W in the integer C runtime (46.2 ms per frame on
one Pi 4 core) with that of the reference detectors in ncnn int8 (111.6 to 138.0 ms). The two
figures come from different inference engines, so the ratio mixed the network with the runtime.
This milestone measures Det-W in ncnn, so that it is compared with the reference detectors under
the same engine, as Det-S already is.

## Method

- **Model.** Refined Det-W (M12: `small_wide` at 240 x 360 with EMA, copy-paste, repeat-factor
  sampling and the TTF box loss), seed 0, fold 0 (`runs/m12_detw_ref_s0_cv_f0`). The original and
  the refined Det-W share one network, so the timings hold for both.
- **Conversion.** As for the refined Det-S (`bench/baselines/dets_c7`): `torch.onnx` opset 17
  (`bench/detw_ncnn/export.py`), `pnnx fp16=0`, then `ncnn2table` and `ncnn2int8`
  (ncnn 1.0.20261020) on the same 64 calibration frames of fold 0. Two tables were made: KL (ncnn's
  default, the calibration with which Det-S is timed in the paper) and percentile.
- **Accuracy.** `bench/baselines/dets_ncnn_eval.py` on the 439 test frames of fold 0: PyTorch fp32,
  the C int8 runtime, ncnn fp32 and both ncnn int8 models, scored by the cross-validation evaluator.
- **Latency and memory.** The M15 methods on the bare boards (no heat sink, no fan), in one session
  per board (`bench/detw_ncnn/run_detw.py`): `pi_latency.py bench` with the ncnn wheel (10 warm-up
  runs, 3 x 50 runs, 1 and 4 threads), and the M14 standalone binary for peak resident memory
  without Python. Four-core frames per second are 1000 divided by the four-thread latency, as in
  the ncnn rows of Table VI. Det-S int8 was re-timed first as a check of the session.
- **Thermal rule.** As M15. No step reached 75 °C or set a throttle flag (maximum 57.4 °C on the
  Pi 4 and 47.6 °C on the Pi 2).

## Results

**Accuracy, fold 0, seed 0 (mAP@0.5, %)**

| PyTorch fp32 | C int8 runtime | ncnn fp32 | ncnn int8, KL | ncnn int8, percentile |
|---|---|---|---|---|
| 70.20 | 68.95 | 70.19 | 69.15 | 69.48 |

ncnn reproduces the fp32 model, and both int8 models stay within about one point of it, as close
as the C int8 runtime. Unlike Det-S, Det-W loses little under KL calibration.

**Latency and memory of Det-W under ncnn**

| Board | Precision | 1 thread (ms) | 4 threads (ms) | 4 cores (frames/s) | Standalone memory (MB) |
|---|---|---|---|---|---|
| Pi 4 | int8 (KL) | 24.59 | 9.57 | 104.5 | 7.79 |
| Pi 4 | int8 (percentile) | 24.58 | 9.47 | 105.6 | not measured |
| Pi 4 | fp32 | 38.02 | 18.93 | 52.8 | 16.22 |
| Pi 2 | int8 (KL) | 175.82 | 56.82 | 17.6 | 9.35 |
| Pi 2 | int8 (percentile) | 174.56 | 56.55 | 17.7 | not measured |
| Pi 2 | fp32 | 313.42 | 101.22 | 9.9 | not measured |

The check of the session reproduced the paper's Det-S value: 11.93 ms on one Pi 4 core (paper
11.93) and 90.62 ms on the Pi 2 (paper 90.69).

**Same engine, Pi 4, one core, int8**

- Det-W took 24.6 ms, 2.06 times the latency of Det-S (11.9 ms).
- The reference detectors took 111.6 to 138.0 ms, 4.5 to 5.6 times the latency of Det-W
  (NanoDet-Plus-m 4.54, YOLOv8n 5.35, SSDLite 5.60, YOLO11n 5.61). Det-W therefore needs between
  18 and 22% of their latency, about a fifth.
- On the Pi 2 the ratios are 4.3 to 6.0.
- ncnn ran Det-W faster than the C runtime of this study (46.2 ms), as it does Det-S.

The earlier statement, a third to two fifths of the latency of the reference detectors, compared
the C runtime with ncnn and so understated the difference. Under one engine the conclusion keeps
its direction and becomes stronger.

## Limitations

- One seed and one fold for the accuracy check; the timings do not depend on the weights.
- The Pi 2 fp32 file stores its weights in 32 bits, whereas the other Pi 2 fp32 models of the paper
  store them in 16 bits. Only the int8 values are used in the paper's main table.
- The latencies cover the network alone, without box decoding, as for the other ncnn rows.

## Files

`bench/detw_ncnn/`: `export.py`, `run_detw.py`, `summarize.py`, `summary.json`,
`accuracy_fold0_seed0.json`, the two quantization logs and `raw/<board>/`. The ncnn model files
are in the git-ignored work directory `bench/baselines/onnx/detw_ref/`.
