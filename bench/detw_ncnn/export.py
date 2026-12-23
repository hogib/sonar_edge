"""Refined Det-W (M12, seed 0, fold 0) -> ONNX for ncnn, as done for the refined Det-S (bench/baselines/dets_c7):
torch.onnx opset 17, one input in0 [1,1,360,240], one output out0 [1,15,45,30].
  uv run --extra baselines python bench/detw_ncnn/export.py [run dir] [work dir]
Then (work dir W = bench/baselines/onnx/detw_ref, git-ignored; T = ncnn tools bin dir):
  cd $W && uv run --with pnnx pnnx dets.onnx fp16=0 "inputshape=[1,1,360,240]" && mkdir -p fp32 && mv dets.ncnn.* fp32/
  cp -r ../dets_c7/calib .        # same 64 calibration frames of fold 0 (int8_ncnn calib, default_rng(0))
  uv run --extra baselines --with ncnn==1.0.20261020 python -m sonar_edge.baselines.int8_ncnn quantize --work $W --tools $T --models dets --tag int8 --method kl
  uv run ... quantize --work $W --tools $T --models dets --tag int8_dets_percentile --method percentile
  uv run --extra baselines --with ncnn==1.0.20261020 python bench/baselines/dets_ncnn_eval.py $W runs/m12_detw_ref_s0_cv_f0"""
import sys
from pathlib import Path
import torch
from sonar_edge.model import Detector

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/m12_detw_ref_s0_cv_f0")
work = Path(sys.argv[2] if len(sys.argv) > 2 else "bench/baselines/onnx/detw_ref")
work.mkdir(parents=True, exist_ok=True)
c = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
assert c["config"] == "small_wide" and not c["seg"], c["config"]
m = Detector(len(c["classes"]), c["config"]).eval()
m.load_state_dict(c["model"])
x = torch.zeros(1, 1, 360, 240)
torch.onnx.export(m, (x,), work / "dets.onnx", opset_version=17, dynamo=False, input_names=["in0"], output_names=["out0"])
print("wrote", work / "dets.onnx", tuple(m(x).shape))
