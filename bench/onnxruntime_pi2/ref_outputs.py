"""Run each ONNX model once on a fixed input (rng seed 0) and save outputs, for comparing builds.
  python ref_outputs.py OUT.npz model1.onnx [model2.onnx ...]
Prints the ORT version and providers. Same input generator as pi_latency.py (default_rng(0).random)."""
import sys, os, numpy as np, onnxruntime as ort
out, models = sys.argv[1], sys.argv[2:]
print("onnxruntime", ort.__version__, ort.get_available_providers(), flush=True)
res = {}
for m in models:
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"])
    i = s.get_inputs()[0]
    x = np.random.default_rng(0).random(i.shape, dtype=np.float32)
    ys = s.run(None, {i.name: x})
    tag = os.path.basename(m).split(".")[0]
    for k, y in enumerate(ys):
        res[f"{tag}__{k}"] = y
    print(tag, [y.shape for y in ys], flush=True)
np.savez(out, **res)
