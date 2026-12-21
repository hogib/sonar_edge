# M17: ONNX Runtime on the Raspberry Pi 2

## Purpose

Table VI of the paper compares the integer C runtime with ONNX Runtime (fp32) on the Raspberry Pi 4,
but had no ONNX Runtime values for the Pi 2: no ONNX Runtime package exists for its 32-bit ARM system
(no wheel on PyPI or piwheels for armv7l with Python 3.13; Raspbian 13 ships only `onnxruntime-tools`).
M17 builds ONNX Runtime 1.31.1, the version used on the Pi 4, for the Pi 2 and measures it with the
protocol of the Pi 4 values, so that the two boards can be compared directly.

## Build

- **Source:** ONNX Runtime v1.31.1 (commit 6af1a93), CPU execution provider only.
- **Route:** cross-compilation on udap2 (16 cores, Ubuntu 22.04) inside a Debian trixie amd64
  container with the multiarch `crossbuild-essential-armhf` toolchain (GCC 14.2), so that the library
  links against the same glibc and Python 3.13 as the Pi 2's Raspbian 13.
  - Toolchain file `bench/onnxruntime_pi2/armhf.cmake`: `-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard`.
  - Python headers from `libpython3.13-dev:armhf`; NumPy 2.2.4 headers unpacked from the armhf
    `python3-numpy-dev` package (32-bit `_numpyconfig.h`).
  - Host protoc 33.6 (the protobuf version pinned by ONNX Runtime 1.31.1).
  - Script: `bench/onnxruntime_pi2/build.sh` (`tools/ci_build/build.py --build_wheel --skip_tests`,
    Release, Ninja, 16 jobs). The build took about 15 minutes and completed without errors; MLAS was
    built with its aarch32 NEON kernels.
- **Wheel:** `onnxruntime-1.31.1-cp313-cp313-linux_armv7l.whl`, 23.2 MB, retagged from the host
  platform tag with `wheel tags --platform-tag linux_armv7l`. sha256
  `5f123f7a4d45e22173f7b9db88008b726fa596ea305ab278374cc630e52344f9`. Not committed (size); kept on
  udap2 in `~/ortbuild/` and on the Pi 2 in `~/ort_pi2/`. The extension is ELF32 ARM, EABI5 hard-float,
  `Tag_CPU_arch: v7`, `Tag_Advanced_SIMD_arch: NEONv1 with Fused-MAC`.

## Functional checks

Each of the seven models of the paper was run once on a fixed input (`default_rng(0).random`, the input
generator of `pi_latency.py`) and its outputs compared with ONNX Runtime 1.31.1 on x86-64
(`ref_outputs.py`, `compare_outputs.py`).

- **Under emulation (before deployment):** a Debian trixie armhf container on udap2. With the
  distribution's qemu-user 6.2 the import crashed (segmentation fault while loading the extension, in
  its static initialisers); with qemu-user 10.2.3 (`tonistiigi/binfmt`) the wheel imported, reported
  `CPUExecutionProvider`, and every output matched the x86 reference: largest absolute difference
  2.75e-4 on outputs of magnitude up to 471, at most 7e-7 relative (`qemu_vs_x86.json`). The crash is
  therefore attributed to the old emulator, which the hardware run below confirms.
- **On the Pi 2:** the same check gave a largest relative difference of 6.8e-7 (`pi2_vs_x86.json`).

## Measurement

- **Board:** Raspberry Pi 2 Model B Rev 1.1, kernel 6.18.50+rpt-rpi-v7, governor ondemand, bare board
  without heat sink or fan, as in M15.
- **Software:** a venv with system NumPy 2.2.4 (the piwheels NumPy needs libopenblas, which is not
  installed), the wheel above, flatbuffers 26.12.11, protobuf 7.37.1.
- **Protocol:** `pi_latency.py bench`, the unchanged script of the Pi 4 values (10 warm-up runs, then
  3 x 50 timed runs; intra-op threads 1 and 4, inter-op 1, ORT_ENABLE_ALL; one model per process;
  peak resident memory VmHWM), on the same seven ONNX files as the Pi 4 (checksums in `models.md5`).
  Derivations as in M15's `paper_values.py`: four-core frames/s = 1000 / four-thread latency; memory =
  VmHWM of the one-thread process in decimal MB.
- **Thermal rule:** wait below 55 C before each model; a reading of 75 C or more or any throttle flag
  would have discarded and repeated the model. No such event occurred; the maximum was 53.5 C and the
  throttle flag stayed 0x0 (`raw/steps.jsonl`).

## Results

| Model | Pi 2, 1 thread (ms) | Pi 2, 4 threads (ms) | Pi 2, 4 cores (frames/s) | Pi 2 memory (MB) | Pi 4, 1 thread (ms) | Pi 4, 4 threads (ms) |
|---|---|---|---|---|---|---|
| Det-S | 235.3 | 79.3 | 12.6 | 50.8 | 22.7 | 8.6 |
| Det-W | 565.1 | 174.3 | 5.7 | 51.1 | 51.3 | 16.9 |
| YOLOv8-pico | 377.6 | 156.0 | 6.4 | 54.4 | 41.9 | 20.0 |
| NanoDet-Plus-m | 1583.2 | 612.3 | 1.6 | 62.6 | 156.4 | 65.8 |
| YOLOv8n | 3105.7 | 968.1 | 1.0 | 70.6 | 299.1 | 110.1 |
| SSDLite | 2058.6 | 751.2 | 1.3 | 79.0 | 202.0 | 94.7 |
| YOLO11n | 2466.8 | 797.3 | 1.3 | 71.1 | 231.5 | 95.4 |

Pi 4 values from M15 (`bench/rerun_fanless_2026-12/paper_values.json`). Source: `summary.json`.

- **C runtime against ONNX Runtime on the Pi 2:** the int8 C runtime (M15: Det-S 124.7 ms, Det-W
  316.0 ms on one core; 30.0 and 11.9 frames/s with four processes) took 0.53 and 0.56 times the time of
  ONNX Runtime fp32 on one core and reached 2.4 and 2.1 times its four-core throughput. On the Pi 4 the
  C runtime was only about 12% faster than ONNX Runtime (20.2 against 22.7 ms).
- **ONNX Runtime against ncnn fp32 on the Pi 2:** ONNX Runtime took 1.6 (Det-S) to 2.5 (YOLOv8n) times
  the single-thread time of ncnn fp32 (M15), more than on the Pi 4 (about 1.2 to 1.9 times), so its
  32-bit ARM kernels are relatively slower than its 64-bit ones.
- **Board ratio:** ONNX Runtime was 9.0 (YOLOv8-pico) to 11.0 (Det-W) times slower on the Pi 2 than on the
  Pi 4 on one thread.
- **Memory:** 50.8 to 79.0 MB, about 17 MB less than on the 64-bit Pi 4 for Det-S and Det-W
  (67.8 and 68.1 MB), including the Python interpreter as on the Pi 4.

## Limitations

- The wheel is a self-built, unofficial build of an unsupported target; ONNX Runtime publishes no
  32-bit ARM Linux packages. It was built with the default MLAS options and no further tuning.
- NumPy differs from the Pi 4 (2.2.4 system package against 2.5.4 in the Pi 4 venv); NumPy only creates
  the input, so the timings are not affected, but the memory figures include a different NumPy.
- As for all Pi 2 values, the measurements come from one board and one session.
