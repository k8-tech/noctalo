"""Unit tests for scripts/k3/masked_pose.py (K3 step 3.3). Run: .venv/bin/python -m pytest -q scripts/k3/tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import masked_pose  # noqa: E402

K = 22
EARS = [17, 18]


def _model():
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import PoseModel
    torch.manual_seed(0)
    m = PoseModel("yolo26n-pose.yaml", nc=1, data_kpt_shape=(K, 3), verbose=False)
    m.args = get_cfg()
    m.train()
    return m


def _batch(mask_ears):
    """2 images 128x128, one horse each; ears 'not in schema' (v = 3) when mask_ears."""
    rng = np.random.default_rng(0)
    kp = np.zeros((2, K, 3), np.float32)
    kp[..., 0] = rng.uniform(0.3, 0.7, (2, K)); kp[..., 1] = rng.uniform(0.3, 0.7, (2, K)); kp[..., 2] = 2
    kp[0, 5, 2] = 1; kp[1, 9] = 0                                  # one occluded point, one unlabelled (in schema)
    if mask_ears:
        kp[:, EARS] = (0, 0, masked_pose.MASKED_V)
    return {"img": torch.rand(2, 3, 128, 128), "batch_idx": torch.tensor([0.0, 1.0]), "cls": torch.zeros(2, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.45, 0.5]]), "keypoints": torch.from_numpy(kp)}


def _grads(loss_cls, batch):
    m = _model()
    preds = m(batch["img"])
    p = preds["one2many"] if isinstance(preds, dict) and "one2many" in preds else preds
    leaf = p["kpts"].detach().requires_grad_(True); p["kpts"] = leaf
    crit = loss_cls(m)
    loss, items = crit(p, batch)
    loss.sum().backward()
    g = leaf.grad.view(leaf.shape[0], K, 3, -1)                  # (b, K, (x, y, v), anchors)
    return g, items


def test_masked_ears_get_zero_gradient():
    cls = masked_pose.install()
    g, items = _grads(cls, _batch(True))
    assert torch.isfinite(g).all()
    assert g[:, EARS, 2].abs().max() == 0, "masked ear visibility channel got a gradient"
    assert g[:, EARS, :2].abs().max() == 0, "masked ear coordinates got a gradient"
    others = [k for k in range(K) if k not in EARS]
    assert g[:, others, 2].abs().sum() > 0 and g[:, others, :2].abs().sum() > 0


def test_stock_loss_trains_masked_points_to_invisible():
    """Control: the stock loss with the same points as `0 0 0` puts a visibility gradient on the ears."""
    from ultralytics.utils.loss import PoseLoss26 as Stock
    b = _batch(True); b["keypoints"][:, EARS] = 0
    stock = Stock.__mro__[1] if getattr(Stock, "__name__", "") == "MaskedPoseLoss26" else Stock
    g, _ = _grads(stock, b)
    assert g[:, EARS, 2].abs().max() > 0


def test_equal_to_stock_without_masks():
    cls = masked_pose.install()
    stock = cls.__mro__[1]
    torch.manual_seed(1); g1, i1 = _grads(cls, _batch(False))
    torch.manual_seed(1); g2, i2 = _grads(stock, _batch(False))
    for k in i1:
        assert torch.allclose(i1[k], i2[k], atol=1e-6), k
    assert torch.allclose(g1, g2, atol=1e-7)


def test_augment_keeps_mask_and_flip_permutes_it():
    masked_pose.install()
    from ultralytics.data.augment import RandomPerspective
    from ultralytics.utils.instance import Instances
    kp = np.zeros((1, K, 3), np.float32); kp[..., :2] = 50; kp[..., 2] = 2; kp[0, 17] = (0, 0, 3); kp[0, 0] = (500, 50, 2)
    rp = RandomPerspective()
    M = np.eye(3); M[0, 2] = -60                                      # shift left: (0,0) and the l_eye leave the image
    out = rp.apply_keypoints(kp.copy(), M, (100, 100))
    assert out[0, 17, 2] == 3 and out[0, 0, 2] == 0
    ins = Instances(np.array([[0, 0, 10, 10]], np.float32), np.zeros((1, 0, 2), np.float32), kp.copy(), bbox_format="xyxy", normalized=False)
    ins.clip(100, 100)
    assert ins.keypoints[0, 17, 2] == 3 and ins.keypoints[0, 0, 2] == 0
    flip = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13, 18, 17, 19, 20, 21]
    assert kp[0, flip][18, 2] == 3 and kp[0, flip][17, 2] == 2         # flip moves the mask with the point (l_ear -> r_ear slot)


def test_kpt_iou_ignores_masked():
    masked_pose.install()
    from ultralytics.utils import metrics
    gt = torch.zeros(1, K, 3); gt[..., :2] = 10; gt[..., 2] = 2; gt[0, EARS] = torch.tensor([0.0, 0.0, 3.0])
    pr = torch.zeros(1, K, 3); pr[..., :2] = 10; pr[..., 2] = 1
    iou = metrics.kpt_iou(gt, pr, torch.tensor([100.0]), [0.05] * K)
    assert torch.allclose(iou, torch.ones_like(iou), atol=1e-4)
