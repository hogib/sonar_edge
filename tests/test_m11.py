"""M11 training-only candidates: loss and sampler sanity checks (no data needed)."""

import math

import numpy as np
import torch

from sonar_edge.data import Box, Frame
from sonar_edge.m11 import EMA, RepeatFactorSampler, class_repeat_factors, distill_loss, object_radii, ttf_box_loss
from sonar_edge.targets import make_targets, reg_l1


def _targets(boxes, gh=30, gw=45, stride=8):
    heat, ind, size, off, mask = make_targets(boxes, 11, gh, gw, stride)
    rad = object_radii(boxes, stride)
    t = lambda a: torch.from_numpy(a)[None]
    return t(ind), t(size), t(off), t(mask), t(rad)


def test_ttf_at_centre_only_equals_l1():
    # objects small enough for radius 0: the TTF size term is the centre L1 of reg_l1
    boxes = [(0, 10.0, 12.0, 14.0, 17.0), (3, 100.0, 80.0, 105.0, 84.0)]
    ind, size, off, mask, rad = _targets(boxes)
    assert rad[0, :2].tolist() == [0, 0]
    pred = torch.randn(1, 2, 30, 45)
    l1, _ = ttf_box_loss(pred, torch.zeros(1, 2, 30, 45), ind, size, off, mask, rad)
    assert torch.allclose(l1, reg_l1(pred, ind, size, mask))


def test_ttf_perfect_prediction_has_zero_loss():
    boxes = [(1, 40.0, 40.0, 120.0, 110.0)]
    ind, size, off, mask, rad = _targets(boxes)
    assert rad[0, 0] > 0
    gh, gw = 30, 45
    iy, ix = divmod(int(ind[0, 0]), gw)
    psize = torch.zeros(1, 2, gh, gw)
    poff = torch.zeros(1, 2, gh, gw)
    psize[0, 0], psize[0, 1] = size[0, 0, 0], size[0, 0, 1]
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    poff[0, 0] = ix + off[0, 0, 0] - xs  # every cell decodes the ground-truth centre
    poff[0, 1] = iy + off[0, 0, 1] - ys
    l1, lg = ttf_box_loss(psize, poff, ind, size, off, mask, rad)
    assert l1.item() < 1e-6 and lg.item() < 1e-5


def test_distill_zero_when_student_equals_teacher():
    ind, size, off, mask, rad = _targets([(2, 30.0, 30.0, 60.0, 70.0)])
    h, s = torch.randn(1, 11, 30, 45), torch.randn(1, 2, 30, 45)
    assert distill_loss(h, s, h.clone(), s.clone(), ind, mask).item() == 0.0


def test_repeat_factors_and_sampler():
    frames = [Frame(i, None, [Box("A", 0, 0, 4, 4)]) for i in range(95)]
    frames += [Frame(95 + i, None, [Box("B", 0, 0, 4, 4)]) for i in range(5)]  # f_B = 0.05
    rc = class_repeat_factors(frames, ["A", "B"])
    assert rc["A"] == 1.0 and math.isclose(rc["B"], math.sqrt(0.1 / 0.05))
    s = RepeatFactorSampler(frames, ["A", "B"], epochs=200, seed=0)
    counts = np.mean([sum(i >= 95 for i in lst) / 5 for lst in s.lists])
    assert abs(counts - math.sqrt(2)) < 0.05  # expected repeats of a B frame per epoch
    assert s.steps(16) == sum(len(lst) // 16 for lst in s.lists)


def test_ema_warmup_and_decay():
    m = torch.nn.Linear(2, 2)
    e = EMA(m)
    with torch.no_grad():
        m.weight.add_(1.0)
    w0 = e.module.weight.clone()
    e.update(m)  # n = 0: d = 0.1
    assert torch.allclose(e.module.weight, 0.1 * w0 + 0.9 * m.weight)
