# ONNX Runtime 1.31.1 on the Raspberry Pi 2 (M17)

See `docs/M17-onnxruntime-pi2.md`.

- `build.sh`, `armhf.cmake`: cross-build of the cp313 linux_armv7l wheel (Debian trixie container with
  crossbuild-essential-armhf). The wheel itself (23.2 MB, sha256 5f123f7a...e52344f9) is not committed.
- `ref_outputs.py`, `compare_outputs.py`: fixed-input output check against x86-64 ONNX Runtime 1.31.1;
  results in `qemu_vs_x86.json` (armhf container under qemu-user 10.2.3) and `pi2_vs_x86.json` (Pi 2).
- `run_pi2_ort.py`: the measurement on the Pi 2 (pi_latency.py bench per model, thermal rule).
- `raw/`: per-model JSON from pi_latency.py, `steps.jsonl` with temperatures, `run.log`.
- `summarize.py` -> `summary.json`: values derived as in M15's paper_values.py.
- `models.md5`: checksums of the seven ONNX files (the same files as on the Pi 4).
