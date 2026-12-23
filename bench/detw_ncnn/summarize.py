"""M18 summary: refined Det-W under ncnn on the Pi 4 and Pi 2 (raw/<board>/steps.jsonl) -> summary.json.
MB = KiB x 1024 / 1e6 (decimal, as in the paper). 4-core frames/s = 1000 / 4-thread latency (Table VI, ncnn rows).
Reference latencies: bench/rerun_fanless_2026-12/paper_values.json."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
PV = json.loads((H.parent / "rerun_fanless_2026-12" / "paper_values.json").read_text())
MB = lambda kib: kib * 1024 / 1e6
out = {"model": "refined Det-W (M12), seed 0, fold 0 (runs/m12_detw_ref_s0_cv_f0)",
       "export": "torch.onnx opset 17 -> pnnx fp16=0; 64 calibration frames of fold 0 (the Det-S set); int8kl = KL table "
                 "(ncnn default, the calibration Det-S is timed with), int8 = percentile table; ncnn 1.0.20261020",
       "accuracy_fold0_test_map": {k: round(100 * v, 2) for k, v in json.loads((H / "accuracy_fold0_seed0.json").read_text()).items()
                                   if isinstance(v, float)}}
for b in ("pi4", "pi2"):
    S = {}
    for l in (H / "raw" / b / "steps.jsonl").read_text().splitlines():
        r = json.loads(l)
        S[r["step"]] = r
    o = {"temp_max_c": max(r["temp_max_c"] for r in S.values()), "throttled": sorted({f for r in S.values() for f in r["throttled"]})}
    for tag in ("dets_int8", "detw_int8kl", "detw_int8", "detw_fp32"):
        key = f"wheel_ncnn_{tag}" + ("_sanity" if tag == "dets_int8" else "")
        res = S[key]["result"]
        t1, t4 = res[f"{tag}_ncnn_t1"]["mean_ms"], res[f"{tag}_ncnn_t4"]["mean_ms"]
        o[tag] = {"t1_ms": round(t1, 2), "t4_ms": round(t4, 2), "four_core_fps": round(1000 / t4, 1),
                  "python_vmhwm_mb": round(MB(int(res[f"{tag}_ncnn_t1"]["vmhwm"].split()[0])), 2)}
    for tag in ("detw_int8kl", "detw_fp32"):
        if f"alone_{tag}_t1" in S:
            o[tag]["standalone_mb"] = round(MB(S[f"alone_{tag}_t1"]["result"]["vmhwm_end_kb"]), 2)
            o[tag]["standalone_t1_ms"] = round(S[f"alone_{tag}_t1"]["result"]["mean_ms"], 2)
    out[b] = o
refs = {m: PV[f"ncnn int8 {m} pi4 1t ms"] for m in ("NanoDet-Plus-m", "YOLOv8n", "SSDLite", "YOLO11n")}
w, s = out["pi4"]["detw_int8kl"]["t1_ms"], PV["ncnn int8 Det-S pi4 1t ms"]
out["same_engine_pi4_int8_1core"] = {"det_w_ms": w, "det_s_ms_paper": s, "det_s_ms_this_session": out["pi4"]["dets_int8"]["t1_ms"],
                                     "references_ms": refs, "det_w_over_det_s": round(w / s, 2),
                                     "references_over_det_w": {m: round(v / w, 2) for m, v in refs.items()},
                                     "det_w_share_of_references": {m: round(w / v, 3) for m, v in refs.items()}}
refs2 = {m: PV[f"ncnn int8 {m} pi2 1t ms"] for m in refs}
w2 = out["pi2"]["detw_int8kl"]["t1_ms"]
out["same_engine_pi2_int8_1core"] = {"det_w_ms": w2, "references_over_det_w": {m: round(v / w2, 2) for m, v in refs2.items()}}
(H / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
