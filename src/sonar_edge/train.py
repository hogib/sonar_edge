"""M1: train and evaluate the float detector.

  uv run sonar-edge train --config base --epochs 60 --out runs/base_f0
  uv run sonar-edge eval runs/base_f0/best.pt [--split test]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import dev_datasets
from .metrics import evaluate
from .model import Detector, macs
from .targets import decode, dice_loss, focal_loss, reg_l1

ROOT = Path(__file__).resolve().parents[2]


def predict(model, ds, device, bs=16, k=32, thr=-4.0):
    """image index -> list of (cls, score_logit, x0, y0, x1, y1)."""
    model.eval()
    dl = DataLoader(ds, bs, shuffle=False, num_workers=0)
    out = {}
    with torch.no_grad():
        for batch in dl:
            o = model(batch["image"].to(device))
            heat, size, off = model.split(o)
            dets = decode(heat, size, off, model.stride, k, thr)
            for idx, d in zip(batch["index"].tolist(), dets):
                out[idx] = d
    return out


def run_eval(model, ds, device, classes):
    pred = predict(model, ds, device)
    aps, m = evaluate(pred, ds.gt_boxes(), len(classes))
    return aps, m, pred


@torch.no_grad()
def seg_confusion(model, ds, device, bs=16):
    """(C+1)x(C+1) confusion matrix [true, pred] of the per-pixel labels at working scale:
    the per-cell argmax is nearest-upsampled by the stride and compared with the full label map."""
    model.eval()
    n = model.n_classes + 1
    conf = torch.zeros(n, n, dtype=torch.int64, device=device)
    pos = {f.index: i for i, f in enumerate(ds.frames)}
    dl = DataLoader(ds, bs, shuffle=False, num_workers=0)
    for batch in dl:
        logits = model.split_seg(model(batch["image"].to(device)))
        up = model.stride // model.seg_up
        pred = logits.argmax(1).repeat_interleave(up, 1).repeat_interleave(up, 2)
        for b, idx in enumerate(batch["index"].tolist()):
            gt = torch.from_numpy(ds.seg_mask(pos[idx]).astype(np.int64)).to(device)
            p = pred[b, : gt.shape[0], : gt.shape[1]]
            conf += torch.bincount(gt.flatten() * n + p.flatten(), minlength=n * n).view(n, n)
    return conf.cpu().numpy()


def seg_iou(conf):
    """Per-class IoU (background first) from a confusion matrix; NaN where the class is absent."""
    tp = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def cmd_train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = Detector(config=args.config, seg=args.seg, seg_up=args.seg_up).to(device)
    if args.polar:  # back-projected beam x range frames (polar_data.py); box-only
        from .polar_data import dev_polar_datasets
        ds, classes = dev_polar_datasets(model.stride, args.test_fold, args.val_fold, args.seed, args.aug,
                                         beams=args.polar_beams)
    else:
        ds, classes = dev_datasets(model.stride, args.scale, args.test_fold, args.val_fold, args.seed, args.aug,
                                   seg=args.seg, seg_up=model.seg_up)
    if device == "cuda" and args.gpu_mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    if args.limit:
        for d in ds.values():
            d.frames = d.frames[: args.limit]
            d.images = d.images[: args.limit]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"config {args.config} {'polar ' if args.polar else ''}scale {args.scale}{f' +seg(up {model.seg_up})' if args.seg else ''}: "
          f"{sum(p.numel() for p in model.parameters()):,} params, "
          f"{macs(model, ds['train'].h, ds['train'].w) / 1e6:.1f}M MACs/frame, stride {model.stride}, "
          f"train/val/test {len(ds['train'])}/{len(ds['val'])}/{len(ds['test'])}, device {device}")
    # M11 (docs/M11-accuracy-plan.md), all opt-in: C1 --ema, C2 --copy-paste/--rfs, C3 --distill-teacher, C4 --box-loss ttf
    m11 = {k: v for k, v in (("ema", args.ema), ("copy_paste", args.copy_paste), ("rfs", args.rfs),
                             ("distill_teacher", args.distill_teacher), ("box_loss", args.box_loss)) if v and v != "l1"}
    if m11:
        from .m11 import EMA, CopyPaste, RepeatFactorSampler, distill_loss, load_teacher, ttf_box_loss
        print(f"M11 options: {m11}", flush=True)
    if args.copy_paste:
        ds["train"].paster = CopyPaste(ds["train"])
        print(f"copy-paste: {len(ds['train'].paster.objs)} objects from the training frames", flush=True)
    if args.box_loss == "ttf":
        ds["train"].ttf = True
    sampler = RepeatFactorSampler(ds["train"].frames, classes, args.epochs, args.seed) if args.rfs else None
    if sampler is not None:
        dl = DataLoader(ds["train"], args.bs, sampler=sampler, num_workers=0, drop_last=True)
        total_steps = sampler.steps(args.bs)
        print(f"repeat-factor sampling: {np.mean(sampler.factors > 1):.1%} of frames repeated, "
              f"{total_steps} steps", flush=True)
    else:
        dl = DataLoader(ds["train"], args.bs, shuffle=True, num_workers=0, drop_last=True)
        total_steps = args.epochs * len(dl)
    teacher = load_teacher(args.distill_teacher, args.test_fold, args.scale, device) if args.distill_teacher else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total_steps, pct_start=0.1)
    ema = EMA(model) if args.ema else None
    # class weights of the segmentation cross-entropy: background down-weighted (it is ~95% of the pixels)
    seg_w = torch.ones(len(classes) + 1, device=device)
    seg_w[0] = args.seg_bg_w
    best, log = -1.0, []
    for ep in range(args.epochs):
        model.train()
        if sampler is not None:
            sampler.epoch = ep
        t0, tot = time.time(), np.zeros(4)
        for batch in dl:
            b = {k: v.to(device) for k, v in batch.items() if k != "index"}
            o = model(b["image"])
            heat, size, off = model.split(o)
            l_heat = focal_loss(heat, b["heat"])
            extra = []
            if args.box_loss == "ttf":
                l_size, l_giou = ttf_box_loss(size, off, b["ind"], b["size"], b["off"], b["mask"], b["rad"])
                extra.append(1.0 * l_giou)
            else:
                l_size = reg_l1(size, b["ind"], b["size"], b["mask"])
            if teacher is not None:
                with torch.no_grad():
                    t_heat, t_size, _ = teacher.split(teacher(b["image"]))
                extra.append(distill_loss(heat, size, t_heat, t_size, b["ind"], b["mask"]))
            l_off = reg_l1(off, b["ind"], b["off"], b["mask"])
            if args.seg:
                sl = model.split_seg(o)
                l_seg = F.cross_entropy(sl, b["seg"], weight=seg_w)
                if args.seg_dice > 0:
                    l_seg = l_seg + args.seg_dice * dice_loss(sl, b["seg"])
            else:
                l_seg = torch.zeros((), device=device)
            loss = l_heat + 0.1 * l_size + l_off + args.seg_w * l_seg
            for e in extra:
                loss = loss + e
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            tot += (l_heat.item(), l_size.item(), l_off.item(), l_seg.item())
        tot /= len(dl)
        if ep == 0 and device == "cuda":
            print(f"peak CUDA memory allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
                  f"reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)
        em = ema.module if ema is not None else model  # C1: validation and checkpoint use the EMA weights
        aps, m, _ = run_eval(em, ds["val"], device, classes)
        miou = float(np.nanmean(seg_iou(seg_confusion(em, ds["val"], device)))) if args.seg else None
        log.append({"epoch": ep + 1, "loss_heat": tot[0], "loss_size": tot[1], "loss_off": tot[2],
                    "loss_seg": tot[3], "val_map": m, "val_miou": miou})
        flag = ""
        if m > best:
            best = m
            torch.save({"model": em.state_dict(), "config": args.config, "scale": args.scale, "seg": args.seg,
                        "polar": args.polar, "polar_beams": args.polar_beams if args.polar else None,
                        "seg_up": model.seg_up,
                        "classes": classes, "epoch": ep + 1, "val_map": m} | ({"m11": m11} if m11 else {}),
                       out / "best.pt")
            flag = " *"
        segtxt = f" seg {tot[3]:.3f} val mIoU {100 * miou:5.1f}" if args.seg else ""
        print(f"ep {ep + 1:3d}  heat {tot[0]:.3f} size {tot[1]:.3f} off {tot[2]:.3f}{segtxt}  "
              f"val mAP {100 * m:5.1f}  ({time.time() - t0:.0f}s){flag}", flush=True)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    report(model, ds, device, classes, out, ck["epoch"])


def report(model, ds, device, classes, out, epoch):
    res = {"epoch": epoch}
    for split in ("val", "test"):
        aps, m, pred = run_eval(model, ds[split], device, classes)
        res[split] = {"map": m, "ap": {c: (None if np.isnan(a) else float(a)) for c, a in zip(classes, aps)}}
        print(f"{split}: mAP@0.5 {100 * m:.1f} (best epoch {epoch})")
        for c, a in zip(classes, aps):
            n = sum(sum(g[0] == i for g in gs) for gs in ds[split].gt_boxes().values() for i in [classes.index(c)])
            print(f"   {c:16s} {'  n/a' if np.isnan(a) else f'{100 * a:5.1f}'}  ({n} boxes)")
        (out / f"pred_{split}.json").write_text(json.dumps({str(k): v for k, v in pred.items()}))
        if model.seg:
            conf = seg_confusion(model, ds[split], device)
            iou = seg_iou(conf)
            res[split]["seg"] = {"miou": float(np.nanmean(iou)), "miou_fg": float(np.nanmean(iou[1:])),
                                 "iou": {c: (None if np.isnan(v) else float(v)) for c, v in zip(["Background"] + classes, iou)},
                                 "confusion": conf.tolist()}
            print(f"{split}: mIoU {100 * np.nanmean(iou):.1f} (foreground classes {100 * np.nanmean(iou[1:]):.1f})")
            for c, v in zip(["Background"] + classes, iou):
                print(f"   {c:16s} {'  n/a' if np.isnan(v) else f'{100 * v:5.1f}'}")
    (out / "results.json").write_text(json.dumps(res, indent=1))


def cmd_quantize(args):
    """M2: calibrate, build the integer model, evaluate it, export weights + goldens."""
    from .quant import IntDetector, calibrate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / args.checkpoint, map_location=device, weights_only=False)
    model = Detector(config=ck["config"], seg=ck.get("seg", False), seg_up=ck.get("seg_up", 1)).to(device).eval()
    model.load_state_dict(ck["model"])
    if ck.get("polar"):
        from .polar_data import dev_polar_datasets
        ds, classes = dev_polar_datasets(model.stride, args.test_fold, args.val_fold, beams=ck.get("polar_beams") or 128)
    else:
        ds, classes = dev_datasets(model.stride, ck["scale"], args.test_fold, args.val_fold, seg=model.seg, seg_up=model.seg_up)
    out = (ROOT / args.checkpoint).parent

    def seg_labels(acc):  # per-cell argmax of the int8 segmentation channels on their real values, [B, gh*r, gw*r] uint8
        c0 = model.n_classes + 4
        real = acc[:, c0:].to(torch.float64) * torch.from_numpy(q.head_scale[c0:]).to(acc.device)[None, :, None, None]
        real = real.to(torch.float32)
        if model.seg_up > 1:
            real = F.pixel_shuffle(real, model.seg_up)
        return real.argmax(1).to(torch.uint8)

    def u8(d, idx):  # working-scale uint8 frames
        return np.stack([np.round(d._prep(d.images[i]) * 255).astype(np.uint8) for i in idx])

    rng = np.random.default_rng(0)
    calib = u8(ds["train"], rng.choice(len(ds["train"]), args.calib, replace=False))
    scales = calibrate(model, calib, device, args.pct)
    print("activation scales (x255 = uint8 range top):", [f"{s * 255:.2f}" for s in scales])
    q = IntDetector(model, scales)
    res = {"calib": args.calib, "pct": args.pct, "act_scales": scales}
    for split in ("val", "test"):
        d = ds[split]
        pred = {}
        nseg = model.n_classes + 1
        conf = torch.zeros(nseg, nseg, dtype=torch.int64, device=device)
        for a in range(0, len(d), 8):
            idx = list(range(a, min(a + 8, len(d))))
            acc, _ = q.forward(u8(d, idx), device)
            heat, size, off = q.split_real(acc)
            for i, dets in zip(idx, decode(heat, size, off, model.stride, 32, -4.0)):
                pred[d.frames[i].index] = dets
            if model.seg:
                up = model.stride // model.seg_up
                lab = seg_labels(acc).to(torch.int64).repeat_interleave(up, 1).repeat_interleave(up, 2)
                for b, i in enumerate(idx):
                    gt = torch.from_numpy(d.seg_mask(i).astype(np.int64)).to(device)
                    pcell = lab[b, : gt.shape[0], : gt.shape[1]]
                    conf += torch.bincount(gt.flatten() * nseg + pcell.flatten(), minlength=nseg * nseg).view(nseg, nseg)
        aps, m = evaluate(pred, d.gt_boxes(), len(classes))
        flres = json.loads((out / "results.json").read_text())[split]
        fl = flres["map"]
        print(f"{split}: int8 mAP@0.5 {100 * m:.1f}  (float {100 * fl:.1f}, delta {100 * (m - fl):+.1f})")
        res[split] = {"map_int8": m, "map_float": fl, "ap": {c: (None if np.isnan(a) else float(a)) for c, a in zip(classes, aps)}}
        if model.seg:
            iou = seg_iou(conf.cpu().numpy())
            res[split]["seg"] = {"miou_int8": float(np.nanmean(iou)), "miou_fg_int8": float(np.nanmean(iou[1:])),
                                 "miou_float": flres["seg"]["miou"],
                                 "iou": {c: (None if np.isnan(v) else float(v)) for c, v in zip(["Background"] + classes, iou)},
                                 "confusion": conf.cpu().numpy().tolist()}
            print(f"{split}: int8 mIoU {100 * np.nanmean(iou):.1f}  (float {100 * flres['seg']['miou']:.1f}, "
                  f"delta {100 * (np.nanmean(iou) - flres['seg']['miou']):+.1f}; foreground {100 * np.nanmean(iou[1:]):.1f})")
        (out / f"pred_{split}_int8.json").write_text(json.dumps({str(k): v for k, v in pred.items()}))
    (out / "quant_results.json").write_text(json.dumps(res, indent=1))
    q.export(out / "int_model.json")
    # golden vectors: a few test frames with the exact int32 head map
    gold_idx = [0, len(ds["test"]) // 2, len(ds["test"]) - 1]
    imgs = u8(ds["test"], gold_idx)
    acc, _ = q.forward(imgs, device)
    gold = {"images": imgs, "head": acc.cpu().numpy().astype(np.int32),
            "frame_index": np.array([ds["test"].frames[i].index for i in gold_idx])}
    if model.seg:
        gold["seg"] = seg_labels(acc).cpu().numpy()
    np.savez_compressed(out / "golden.npz", **gold)
    print(f"wrote {out / 'int_model.json'}, {out / 'golden.npz'}, {out / 'quant_results.json'}")


def _cmd_seeds(args):
    from .cv import cmd_seeds

    cmd_seeds(args)


def _cmd_cv(args):
    from .cv import cmd_cv

    cmd_cv(args)


def cmd_eval(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / args.checkpoint, map_location=device, weights_only=False)
    model = Detector(config=ck["config"], seg=ck.get("seg", False), seg_up=ck.get("seg_up", 1)).to(device)
    model.load_state_dict(ck["model"])
    ds, classes = dev_datasets(model.stride, ck["scale"], args.test_fold, args.val_fold, seg=model.seg, seg_up=model.seg_up)
    report(model, ds, device, classes, (ROOT / args.checkpoint).parent, ck["epoch"])


def _scale(text):
    """'1', '2' -> int; '4/3' or '1.5' -> float."""
    num, _, den = text.partition("/")
    v = float(num) / float(den) if den else float(text)
    return int(v) if v.is_integer() else v


def main():
    p = argparse.ArgumentParser(prog="sonar-edge")
    sub = p.add_subparsers(required=True)

    def folds(sp):
        sp.add_argument("--test-fold", type=int, default=0)
        sp.add_argument("--val-fold", type=int, default=1)

    t = sub.add_parser("train")
    t.add_argument("--config", default="base")
    t.add_argument("--scale", type=_scale, default=1, help="input downsample factor: integer, or e.g. 4/3 for 360x240")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--aug", choices=["basic", "strong"], default="basic")
    t.add_argument("--seg", action="store_true", help="add a per-cell semantic segmentation head (needs Masks/)")
    t.add_argument("--seg-w", type=float, default=1.0, help="weight of the segmentation cross-entropy")
    t.add_argument("--seg-bg-w", type=float, default=1.0, help="class weight of background in that cross-entropy")
    t.add_argument("--seg-up", type=int, default=1, help="segmentation grid finer than the stride by this factor (pixel shuffle)")
    t.add_argument("--seg-dice", type=float, default=0.0, help="weight of a soft Dice term added to the segmentation loss")
    t.add_argument("--limit", type=int, default=0, help="use only N frames per split (smoke test)")
    t.add_argument("--polar", action="store_true", help="train on back-projected polar frames (polar_data.py)")
    t.add_argument("--polar-beams", type=int, default=128, help="beam columns of the polar input (128 = ARIS 3000)")
    t.add_argument("--gpu-mem-frac", type=float, default=0.0, help="cap this process's share of GPU memory (0 = no cap)")
    t.add_argument("--ema", action="store_true", help="M11 C1: EMA of weights (decay 0.999, warm-up), used for val/test/checkpoint")
    t.add_argument("--copy-paste", action="store_true", help="M11 C2: paste 1-2 mask-cut objects from other training frames (p 0.5)")
    t.add_argument("--rfs", action="store_true", help="M11 C2: LVIS repeat-factor sampling of the training frames (t 0.1)")
    t.add_argument("--distill-teacher", default="", help="M11 C3: teacher run prefix, e.g. small_wide_360_cv (uses runs/<prefix>_f<test-fold>/best.pt)")
    t.add_argument("--box-loss", choices=["l1", "ttf"], default="l1", help="M11 C4: ttf = Gaussian-weighted size L1 + GIoU over the object's Gaussian")
    t.add_argument("--out", default="runs/dev")
    folds(t)
    t.set_defaults(func=cmd_train)

    qz = sub.add_parser("quantize")
    qz.add_argument("checkpoint")
    qz.add_argument("--calib", type=int, default=64, help="calibration frames from the train split")
    qz.add_argument("--pct", type=float, default=99.99, help="activation percentile for the uint8 range")
    folds(qz)
    qz.set_defaults(func=cmd_quantize)

    e = sub.add_parser("eval")
    e.add_argument("checkpoint")
    folds(e)
    e.set_defaults(func=cmd_eval)

    cv = sub.add_parser("cv", help="pool the test predictions of runs/<prefix>_f{0..k-1} (see cv.py)")
    cv.add_argument("prefix", help="run prefix, e.g. runs/small_cv")
    cv.add_argument("--k", type=int, default=5)
    cv.set_defaults(func=_cmd_cv)
    sd = sub.add_parser("seeds", help="mean/sd over seeds of several runs/<prefix>_cv.json (same config)")
    sd.add_argument("prefixes", nargs="+", help="run prefixes, e.g. runs/small_cv runs/small_s1_cv")
    sd.set_defaults(func=_cmd_seeds)

    args = p.parse_args()
    args.func(args)
