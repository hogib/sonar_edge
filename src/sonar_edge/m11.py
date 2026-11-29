"""M11 training-only candidates (docs/M11-accuracy-plan.md). All opt-in; none changes the network,
the decoder, the export or the C runtime.

  C1  EMA of weights                         EMA
  C2  copy-paste + repeat-factor sampling    CopyPaste, RepeatFactorSampler
  C3  distillation from Det-W                load_teacher, distill_loss
  C4  TTFNet-style box loss                  ttf_box_loss
"""

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler

from .data import Box
from .targets import gather, gaussian_radius, reg_l1

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- C1: EMA of weights
class EMA:
    """Exponential moving average of all floating-point state (weights and BatchNorm statistics),
    decay d = min(0.999, (1 + n) / (10 + n)) at the n-th update (n = 0, 1, ...), every step."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1 - d)
            else:
                v.copy_(src[k])
        self.n += 1


# ---------------------------------------------------------------- C2: repeat factors, copy-paste
def class_repeat_factors(frames, classes, t=0.1):
    """LVIS repeat factor per class: r_c = max(1, sqrt(t / f_c)), f_c = fraction of the given
    (training) frames that contain class c."""
    n = len(frames)
    f = {c: sum(any(b.cls == c for b in fr.boxes) for fr in frames) / n for c in classes}
    return {c: (max(1.0, math.sqrt(t / f[c])) if f[c] > 0 else 1.0) for c in classes}


class RepeatFactorSampler(Sampler):
    """LVIS repeat-factor sampling over the training frames: frame factor r_i = max over the classes
    in frame i of r_c (1 for a frame without boxes); each epoch repeats frame i floor(r_i) times plus
    once more with probability frac(r_i), then shuffles. All epochs are drawn up front from their own
    generator, so the scheduler knows the total number of steps. Set `.epoch` before iterating."""

    def __init__(self, frames, classes, epochs, seed, t=0.1):
        rc = class_repeat_factors(frames, classes, t)
        self.factors = np.array([max([rc[b.cls] for b in fr.boxes], default=1.0) for fr in frames])
        rng = np.random.default_rng([seed, 11])
        self.lists = []
        for _ in range(epochs):
            reps = np.floor(self.factors).astype(int) + (rng.random(len(frames)) < self.factors % 1)
            idx = np.repeat(np.arange(len(frames)), reps)
            self.lists.append(rng.permutation(idx).tolist())
        self.epoch = 0

    def __iter__(self):
        return iter(self.lists[self.epoch])

    def __len__(self):
        return len(self.lists[self.epoch])

    def steps(self, bs):  # optimizer steps over all epochs with drop_last
        return sum(len(lst) // bs for lst in self.lists)


class CopyPaste:
    """With probability p per training frame, paste 1 or 2 non-Wall objects from OTHER training
    frames of the same split, drawn with weights r_c (the class repeat factors), cut by their
    segmentation mask, at a uniformly random position where every object pixel lies inside the
    sonar fan and the box overlaps no box already in the frame (at most 20 tries, else skipped).
    Works on the raw 320x480 frame before any other augmentation; returns the new frame, boxes and
    label mask (when one is given)."""

    def __init__(self, ds, p=0.5, t=0.1, tries=20):
        self.p, self.tries = p, tries
        self.frames, self.images = ds.frames, ds.images
        self.cidx = ds.cidx
        classes = list(ds.cidx)
        self.masks = ds.masks if ds.masks is not None else np.stack([f.load_mask() for f in ds.frames])
        # fan support: pixels that are non-zero in at least half of the training frames
        cnt = np.zeros(self.images.shape[1:], np.int32)
        for a in range(0, len(self.images), 128):
            cnt += (self.images[a : a + 128] > 0).sum(0)
        self.fan = cnt >= len(self.images) / 2
        rc = class_repeat_factors(ds.frames, classes, t)
        self.objs, w = [], []
        for i, fr in enumerate(ds.frames):
            for b in fr.boxes:
                if b.cls == "Wall" or b.w < 2 or b.h < 2:
                    continue
                m = self.masks[i, b.y : b.y + b.h, b.x : b.x + b.w] == self.cidx[b.cls] + 1
                if m.any():
                    self.objs.append((i, b, m))
                    w.append(rc[b.cls])
        self.w = np.array(w) / np.sum(w)
        self.H, self.W = self.images.shape[1:]

    def __call__(self, i, raw, boxes, rng, mask=None):
        if rng.random() >= self.p:
            return raw, boxes, mask
        raw, boxes = raw.copy(), list(boxes)
        mask = mask.copy() if mask is not None else None
        for _ in range(int(rng.integers(1, 3))):
            for _ in range(10):  # an object from another frame
                j, b, m = self.objs[int(rng.choice(len(self.objs), p=self.w))]
                if j != i:
                    break
            else:
                continue
            if b.w > self.W or b.h > self.H:
                continue
            for _ in range(self.tries):
                x, y = int(rng.integers(0, self.W - b.w + 1)), int(rng.integers(0, self.H - b.h + 1))
                if not self.fan[y : y + b.h, x : x + b.w][m].all():
                    continue
                if any(x < o.x + o.w and o.x < x + b.w and y < o.y + o.h and o.y < y + b.h for o in boxes):
                    continue
                src = self.images[j, b.y : b.y + b.h, b.x : b.x + b.w]
                raw[y : y + b.h, x : x + b.w][m] = src[m]
                if mask is not None:
                    mask[y : y + b.h, x : x + b.w][m] = self.cidx[b.cls] + 1
                boxes.append(Box(b.cls, x, y, b.w, b.h))
                break
        return raw, boxes, mask


# ---------------------------------------------------------------- C3: distillation from Det-W
def load_teacher(prefix, test_fold, scale, device):
    """Frozen teacher = runs/<prefix>_f<test_fold>/best.pt (same folds as the student), eval mode."""
    from .model import Detector

    p = prefix[len("runs/"):] if prefix.startswith("runs/") else prefix
    ck = torch.load(ROOT / "runs" / f"{p}_f{test_fold}" / "best.pt", map_location=device, weights_only=False)
    assert abs(float(ck["scale"]) - float(scale)) < 1e-9, f"teacher scale {ck['scale']} != student scale {scale}"
    t = Detector(config=ck["config"], seg=ck.get("seg", False), seg_up=ck.get("seg_up", 1)).to(device).eval()
    t.load_state_dict(ck["model"])
    for q in t.parameters():
        q.requires_grad_(False)
    return t


def distill_loss(heat, size, t_heat, t_size, ind, mask):
    """1.0 x MSE between student and teacher heatmap sigmoids over all cells
    + 0.1 x L1 between student and teacher sizes at the ground-truth centres."""
    l_heat = F.mse_loss(torch.sigmoid(heat), torch.sigmoid(t_heat))
    l_size = reg_l1(size, ind, gather(t_size, ind), mask)
    return l_heat + 0.1 * l_size


# ---------------------------------------------------------------- C4: TTFNet-style box loss
def object_radii(boxes, stride, max_objs=16):
    """Heatmap Gaussian radius of each object, computed exactly as in targets.make_targets."""
    rad = np.zeros(max_objs, np.int64)
    for k, (_, x0, y0, x1, y1) in enumerate(boxes[:max_objs]):
        w, h = (x1 - x0) / stride, (y1 - y0) / stride
        rad[k] = max(0, int(gaussian_radius(math.ceil(h), math.ceil(w))))
    return rad


def ttf_box_loss(size, off, ind, t_size, t_off, mask, rad):
    """Size regressed at every cell inside each object's heatmap Gaussian (radius r, sigma (2r+1)/6,
    as drawn by targets.draw_gaussian), weighted by the Gaussian value and normalised by the weight
    sum; plus GIoU of the box decoded at each such cell (centre = cell + predicted offset, size =
    predicted size) against the ground-truth box, with the same weights.
    Returns (weighted L1 of the size, GIoU loss); both in grid units."""
    B, _, gh, gw = size.shape
    R = int(rad.max().item()) if mask.any() else 0
    d = torch.arange(-R, R + 1, device=size.device)
    dy, dx = torch.meshgrid(d, d, indexing="ij")
    dy, dx = dy.reshape(-1), dx.reshape(-1)  # M
    iy, ix = (ind // gw)[..., None], (ind % gw)[..., None]  # B,K,1
    r = rad[..., None]
    cy, cx = iy + dy, ix + dx  # B,K,M
    valid = (mask[..., None] > 0) & (dy.abs() <= r) & (dx.abs() <= r) & (cy >= 0) & (cy < gh) & (cx >= 0) & (cx < gw)
    sigma = (2 * r + 1).float() / 6
    g = torch.exp(-(dx * dx + dy * dy).float() / (2 * sigma * sigma)) * valid
    cell = (cy.clamp(0, gh - 1) * gw + cx.clamp(0, gw - 1)).view(B, -1)
    ps = gather(size, cell).view(*cy.shape, 2)  # B,K,M,2
    po = gather(off, cell).view(*cy.shape, 2)
    ts = t_size[:, :, None, :]
    wsum = g.sum().clamp(min=1e-6)
    l1 = (g * (ps - ts).abs().sum(-1)).sum() / (2 * wsum)
    # GIoU, boxes as (cx, cy, w, h) in grid units
    pcx, pcy = cx.float() + po[..., 0], cy.float() + po[..., 1]
    pw, ph = ps[..., 0].clamp(min=0), ps[..., 1].clamp(min=0)
    gcx, gcy = (ix.float() + t_off[..., 0:1]), (iy.float() + t_off[..., 1:2])
    gw_, gh_ = t_size[..., 0:1], t_size[..., 1:2]
    px0, py0, px1, py1 = pcx - pw / 2, pcy - ph / 2, pcx + pw / 2, pcy + ph / 2
    gx0, gy0, gx1, gy1 = gcx - gw_ / 2, gcy - gh_ / 2, gcx + gw_ / 2, gcy + gh_ / 2
    iw = (torch.minimum(px1, gx1) - torch.maximum(px0, gx0)).clamp(min=0)
    ih = (torch.minimum(py1, gy1) - torch.maximum(py0, gy0)).clamp(min=0)
    inter = iw * ih
    union = pw * ph + gw_ * gh_ - inter
    iou = inter / union.clamp(min=1e-6)
    ew = torch.maximum(px1, gx1) - torch.minimum(px0, gx0)
    eh = torch.maximum(py1, gy1) - torch.minimum(py0, gy0)
    enc = (ew * eh).clamp(min=1e-6)
    giou = iou - (enc - union) / enc
    l_giou = (g * (1 - giou)).sum() / wsum
    return l1, l_giou
