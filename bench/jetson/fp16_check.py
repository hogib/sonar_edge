"""M13 §2 accuracy check: do the TensorRT engines on the Jetson keep the accuracy of the fp32 ONNX models?

Fold-0 test frames (439), fold-0 seed-0 models, the same ONNX files as the Pi 4 and the engines.
  1. laptop:  uv run --extra baselines python bench/jetson/fp16_check.py prep  -> bench/jetson/fp16check/<model>_in.npz
     (uint8 network inputs exactly as in int8_ncnn.Inputs: YOLO LetterBox inputs, Det/SSDLite/NanoDet
     box-filtered dataset frames)
  2. Jetson:  python3 fp16_check.py run   (system Python 3.6, TensorRT; raw outputs of the fp32 and
     fp16 engines -> fp16check/<model>_<prec>_out.npz)
  3. laptop:  uv run --extra baselines --with onnxruntime python bench/jetson/fp16_check.py score
     ONNX Runtime fp32 on the same inputs is the reference; every output set goes through the model's
     own post-processing (int8_ncnn) and is scored on fold 0 (VOC AP@0.5, as in the paper).
     -> bench/jetson/fp16_check.json
The reading is fixed in docs/M13-jetson-plan.md: more than 0.5 points of mAP lost in fp16 is reported.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "fp16check")
MODELS = ["dets", "detw", "yolopico", "nanodet", "yolov8n", "ssdlite", "yolo11n"]
NANO_MEAN = (103.53, 116.28, 123.675)
NANO_STD = (57.375, 57.12, 58.395)


def tensor(model, u8):
    """As int8_ncnn.tensor, with the batch dimension (numpy-only, runs on Python 3.6)."""
    x = u8.astype(np.float32) / 255.0
    if model == "nanodet":
        m = np.array(NANO_MEAN, np.float32).reshape(3, 1, 1)
        s = np.array(NANO_STD, np.float32).reshape(3, 1, 1)
        return np.ascontiguousarray(((x[None] * 255.0 - m) / s)[None], dtype=np.float32)
    c = 1 if model in ("dets", "detw") else 3
    return np.ascontiguousarray(np.broadcast_to(x, (1, c) + x.shape), dtype=np.float32)


def cmd_prep():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
    from sonar_edge.baselines.int8_ncnn import Inputs, fold_parts
    from sonar_edge.data import class_names, load_frames
    frames = load_frames()
    classes = class_names(frames)
    test = fold_parts(frames, 0)["test"]
    os.makedirs(WORK, exist_ok=True)
    yolo_work = os.path.join(HERE, "..", "baselines", "onnx", "yolo11n")
    for model in MODELS:
        key = {"detw": "dets"}.get(model, model)
        imgs = Inputs(key, frames, classes, yolo_work).get(test)
        np.savez_compressed(os.path.join(WORK, model + "_in.npz"), idx=np.array([f.index for f in test]),
                            img=np.stack(imgs))
        print(model, len(imgs), imgs[0].shape, flush=True)


def cmd_run():
    import ctypes
    import tensorrt as trt
    cuda = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
    trt_dir = os.path.expanduser("~/sonar_edge_jetson/trt")
    for model in sys.argv[2:] or MODELS:
        z = np.load(os.path.join(WORK, model + "_in.npz"))
        for prec in ("fp32", "fp16"):
            if not os.path.exists(os.path.join(trt_dir, "%s_%s.engine" % (model, prec))):
                print(model, prec, "no engine, skipped", flush=True)
                continue
            eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
                open(os.path.join(trt_dir, "%s_%s.engine" % (model, prec)), "rb").read())
            ctx = eng.create_execution_context()
            names = [eng.get_binding_name(i) for i in range(eng.num_bindings)]
            host, dev = [], []
            for i in range(eng.num_bindings):
                h = np.zeros(tuple(eng.get_binding_shape(i)), dtype=trt.nptype(eng.get_binding_dtype(i)))
                p = ctypes.c_void_p()
                assert cuda.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(h.nbytes)) == 0
                host.append(h)
                dev.append(p)
            outs = {n: [] for i, n in enumerate(names) if not eng.binding_is_input(i)}
            for u8 in z["img"]:
                x = tensor(model, u8)
                for i in range(eng.num_bindings):
                    if eng.binding_is_input(i):
                        assert x.shape == host[i].shape, (x.shape, host[i].shape)
                        cuda.cudaMemcpy(dev[i], ctypes.c_void_p(x.ctypes.data), ctypes.c_size_t(x.nbytes), 1)
                ctx.execute_v2([p.value for p in dev])
                for i in range(eng.num_bindings):
                    if not eng.binding_is_input(i):
                        cuda.cudaMemcpy(ctypes.c_void_p(host[i].ctypes.data), dev[i], ctypes.c_size_t(host[i].nbytes), 2)
                        outs[names[i]].append(host[i].copy())
            for p in dev:
                cuda.cudaFree(p)
            np.savez_compressed(os.path.join(WORK, "%s_%s_out.npz" % (model, prec)), idx=z["idx"],
                                **{n: np.stack(v) for n, v in outs.items()})
            print(model, prec, {n: np.stack(v).shape for n, v in outs.items()}, flush=True)


def cmd_score():
    import json
    import onnxruntime as ort
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
    from sonar_edge.baselines.int8_ncnn import SSDPost, nanodet_post, yolo_post
    from sonar_edge.cv import fold_gt
    from sonar_edge.data import class_names, load_frames
    from sonar_edge.metrics import evaluate
    from sonar_edge.targets import decode
    frames = load_frames()
    classes = class_names(frames)
    C = len(classes)
    gt = fold_gt(frames, classes, 0, 1.0)
    P4 = os.path.join(HERE, "..", "baselines", "onnx")
    onnx = {"dets": P4 + "/dets_c7/dets.onnx", "yolopico": P4 + "/yolopico/yolopico_f0.onnx",
            "nanodet": P4 + "/nanodet.onnx", "yolov8n": P4 + "/yolov8n.onnx", "ssdlite": P4 + "/ssdlite.onnx",
            "yolo11n": P4 + "/yolo11n/yolo11n_f0.onnx",
            "detw": os.path.join(HERE, "onnx", "detw_small_wide_360_cv_f0.onnx")}  # copied from the Pi 4 (sonar_edge_cv/ort)

    def det_post(outs):
        out = torch.from_numpy(np.array(outs[0]))[None]
        return [(c, s, *(v * 4 / 3 for v in b)) for c, s, *b in
                decode(out[:, :C], out[:, C:C + 2], out[:, C + 2:C + 4], 240 // out.shape[-1], 32, -4.0)[0]]

    res = {}
    for model in MODELS:
        if not os.path.exists(onnx[model]):
            res[model] = {"error": "no ONNX file " + onnx[model]}
            continue
        post = {"dets": det_post, "detw": det_post, "ssdlite": SSDPost(C), "yolov8n": yolo_post,
                "yolo11n": yolo_post, "yolopico": yolo_post, "nanodet": lambda o: nanodet_post(o, C)}[model]
        z = np.load(os.path.join(WORK, model + "_in.npz"))
        s = ort.InferenceSession(onnx[model], providers=["CPUExecutionProvider"])
        names = [o.name for o in s.get_outputs()]
        sets = {"onnx_fp32": [[o[0] for o in s.run(None, {s.get_inputs()[0].name: tensor(model, u8)})]
                              for u8 in z["img"]]}
        for prec in ("fp32", "fp16"):
            f = os.path.join(WORK, "%s_%s_out.npz" % (model, prec))
            if os.path.exists(f):
                o = np.load(f)
                arr = {n: o[n] for n in names}  # load each array once (NpzFile re-reads on every access)
                sets["trt_" + prec] = [[arr[n][k][0] for n in names] for k in range(len(z["idx"]))]
        r = {}
        for tag, outs in sets.items():
            pred = {int(i): post(o) for i, o in zip(z["idx"], outs)}
            r[tag] = evaluate(pred, gt, C)[1]
        for tag in ("trt_fp32", "trt_fp16"):
            if tag in r:
                r[tag + "_minus_onnx_points"] = 100 * (r[tag] - r["onnx_fp32"])
        res[model] = r
        print(model, json.dumps({k: round(100 * v, 2) if "points" not in k else round(v, 2) for k, v in r.items()}),
              flush=True)
    json.dump(res, open(os.path.join(HERE, "fp16_check.json"), "w"), indent=1)


if __name__ == "__main__":
    {"prep": cmd_prep, "run": cmd_run, "score": cmd_score}[sys.argv[1]]()
