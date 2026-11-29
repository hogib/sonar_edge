"""Paired delta (per-fold mAP, 15 fold-seed pairs) of the from-scratch reference detectors against nested Det-S;
adds report.json["paired_scratch"].   uv run python bench/m11/scratch_delta.py"""
import json, numpy as np, torch
from pathlib import Path
from sonar_edge.cv import fold_gt, load_pred
from sonar_edge.data import class_names, load_frames
from sonar_edge.metrics import evaluate
ROOT = Path(__file__).resolve().parents[2]
frames = load_frames(); classes = class_names(frames); n = len(classes)
gtk = [fold_gt(frames, classes, k, 1.0) for k in range(5)]
rep = json.loads((ROOT/"bench/m11/report.json").read_text())
base = np.array([x["perfold"] for x in rep["map"]["nested"]["per_seed"]])
b3 = json.loads((ROOT/"bench/review_b/b3_pooled_vs_perfold.json").read_text())
def perfold(fam):
    out = []
    for s in range(3):
        row = []
        for k in range(5):
            r = ROOT/"runs"/f"bl_{fam}_s{s}_f{k}"
            sc = torch.load(r/"best.pt", map_location="cpu", weights_only=False)["scale"]
            p = {i: [(d[0], d[1], *(v*sc for v in d[2:])) for d in ds] for i, ds in load_pred(r/"pred_test.json").items()}
            row.append(evaluate(p, gtk[k], n)[1])
        out.append(row)
    return np.array(out)
chk = perfold("yolo_pretrained"); print("check yolo_pretrained perfold mean", chk.mean(), "vs b3", np.array(b3["YOLOv8n"]["perfold"]).mean())
res = {}
for nm, fam in [("YOLOv8n scratch","yolo_scratch"),("SSDLite scratch","ssdlite_scratch"),("NanoDet-Plus-m scratch","nanodet_scratch")]:
    pf = perfold(fam); d = (pf - base)*100
    res[nm] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "wins": int((d>0).sum()), "perfold": pf.tolist()}
    print(nm, round(d.mean(),1), round(d.std(ddof=1),1), int((d>0).sum()))
rep["paired_scratch"] = {"nested": res}
(ROOT/"bench/m11/report.json").write_text(json.dumps(rep, indent=1))
