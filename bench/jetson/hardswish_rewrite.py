"""SSDLite for TensorRT 8.2: its ONNX parser has no HardSwish (ONNX opset 14), so each
HardSwish(x) is rewritten as Mul(x, HardSigmoid(x; alpha=1/6, beta=0.5)), which is the
definition of HardSwish in the ONNX specification. The rewritten graph is checked against the
original with ONNX Runtime on the fold-0 test inputs (max abs difference of all outputs).
  uv run --extra baselines --with onnx --with onnxruntime python bench/jetson/hardswish_rewrite.py
"""
import os
import numpy as np
import onnx
from onnx import helper

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "baselines", "onnx", "ssdlite.onnx")
DST = os.path.join(HERE, "onnx", "ssdlite_nohardswish.onnx")

m = onnx.load(SRC)
nodes, n = [], 0
for node in m.graph.node:
    if node.op_type == "HardSwish":
        x, y = node.input[0], node.output[0]
        hs = y + "_hsig"
        nodes.append(helper.make_node("HardSigmoid", [x], [hs], name=node.name + "_hsig", alpha=1.0 / 6, beta=0.5))
        nodes.append(helper.make_node("Mul", [x, hs], [y], name=node.name + "_mul"))
        n += 1
    else:
        nodes.append(node)
del m.graph.node[:]
m.graph.node.extend(nodes)
onnx.checker.check_model(m)
onnx.save(m, DST)
print("rewrote %d HardSwish nodes -> %s" % (n, DST))

import onnxruntime as ort
import sys
sys.path.insert(0, HERE)
from fp16_check import tensor
z = np.load(os.path.join(HERE, "fp16check", "ssdlite_in.npz"))
a = ort.InferenceSession(SRC, providers=["CPUExecutionProvider"])
b = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
d = 0.0
for u8 in z["img"]:
    x = {a.get_inputs()[0].name: tensor("ssdlite", u8)}
    for p, q in zip(a.run(None, x), b.run(None, x)):
        d = max(d, float(np.abs(p - q).max()))
print("max abs output difference over %d frames: %.3g" % (len(z["img"]), d))
