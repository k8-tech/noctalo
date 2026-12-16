"""K3 step 3.3: schema-masked YOLO-pose loss for mixed-schema training (Ultralytics 8.4.x, yolo26 Pose26 head).

Problem: a point that a source does not define (AP-10K has no ears, Horse-30 labels one side only) is stored as `0 0 0`,
and stock Ultralytics then trains it towards "not visible" (keypoint-objectness target 0) for every such instance.
Fix: such points carry visibility 3 in the TRAINING label files (scripts/k3/build_views.py writes them from masks_S*/),
and this module makes Ultralytics treat v = 3 as "no label at all":

  * augmentations: RandomPerspective.apply_keypoints and Instances.clip set v = 0 for points that leave the image;
    for v = 3 points that would erase the mask, so both are wrapped to keep v = 3 (flip_idx permutes v with the point,
    so horizontal flips stay exact);
  * loss (MaskedPoseLoss26): v = 3 -> -1 inside the loss; coordinate loss (OKS-style + RLE) only on v in {1, 2} as stock;
    keypoint-objectness BCE only on schema points (v >= 0), normalised by their count (= stock mean when nothing is
    masked); the task-aligned assigner already ignores v <= 0;
  * validation: kpt_iou treats v = 3 as "not labelled" (v = 0) so OKS / mAP-pose ignore masked points.

Synthetic labels never contain v = 3, so on them the masked loss equals the stock loss (unit test).
Use: `import masked_pose; masked_pose.install()` before building the trainer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MASKED_V = 3


def _keep_masked(fn):
    def wrapped(self, keypoints, *a, **k):
        masked = None if keypoints is None or len(keypoints) == 0 else keypoints[..., 2] == MASKED_V
        out = fn(self, keypoints, *a, **k)
        if masked is not None and masked.any():
            out[..., 2][masked] = MASKED_V
        return out
    wrapped._k3_masked = True
    return wrapped


def _keep_masked_clip(fn):
    def wrapped(self, *a, **k):
        kp = self.keypoints
        masked = None if kp is None or len(kp) == 0 else kp[..., 2] == MASKED_V
        r = fn(self, *a, **k)
        if masked is not None and masked.any():
            self.keypoints[..., 2][masked] = MASKED_V
        return r
    wrapped._k3_masked = True
    return wrapped


def _kpt_iou_masked(fn):
    def wrapped(kpt1, kpt2, area, sigma, eps=1e-7):
        if kpt1.shape[-1] == 3 and (kpt1[..., 2] == MASKED_V).any():
            kpt1 = kpt1.clone(); kpt1[..., 2][kpt1[..., 2] == MASKED_V] = 0
        return fn(kpt1, kpt2, area, sigma, eps)
    wrapped._k3_masked = True
    return wrapped


def build_loss_class():
    from ultralytics.utils.loss import PoseLoss26
    from ultralytics.utils.ops import xyxy2xywh

    class MaskedPoseLoss26(PoseLoss26):
        """PoseLoss26 with per-point schema masks encoded as v = 3 (see module docstring)."""

        def _batch_keypoints(self, batch, batch_size, imgsz):
            kp = super()._batch_keypoints(batch, batch_size, imgsz)
            if kp.shape[-1] == 3:
                kp[..., 2] = torch.where(kp[..., 2] == MASKED_V, torch.full_like(kp[..., 2], -1.0), kp[..., 2])
            return kp

        def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, stride_tensor, target_bboxes, pred_kpts):
            kpts_loss = 0
            kpts_obj_loss = 0
            rle_loss = 0
            if masks.any():
                target_bboxes /= stride_tensor
                gt_kpt = keypoints[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]]
                gt_kpt[..., :2] /= stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None]
                area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
                pred_kpt = pred_kpts[masks]
                kpt_mask = gt_kpt[..., 2] > 0          # labelled (v = 1 or 2): coordinate loss (stock: v != 0)
                schema = gt_kpt[..., 2] >= 0           # defined by the source schema: visibility loss
                kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)
                if self.rle_loss is not None and pred_kpt.shape[-1] in (4, 5):
                    rle_loss = self.calculate_rle_loss(pred_kpt, gt_kpt, kpt_mask).clamp(min=0)
                if pred_kpt.shape[-1] in (3, 5):
                    bce = F.binary_cross_entropy_with_logits(pred_kpt[..., 2], kpt_mask.to(pred_kpt.dtype), reduction="none")
                    kpts_obj_loss = (bce * schema).sum() / schema.sum().clamp(min=1)
            return kpts_loss, kpts_obj_loss, rle_loss

    return MaskedPoseLoss26


def install():
    """Patch Ultralytics in this process (idempotent). Returns the loss class."""
    import ultralytics.data.augment as aug
    import ultralytics.models.yolo.pose.val as pval
    import ultralytics.nn.tasks as tasks
    import ultralytics.utils.instance as inst
    import ultralytics.utils.metrics as met

    if not getattr(aug.RandomPerspective.apply_keypoints, "_k3_masked", False):
        aug.RandomPerspective.apply_keypoints = _keep_masked(aug.RandomPerspective.apply_keypoints)
    if not getattr(inst.Instances.clip, "_k3_masked", False):
        inst.Instances.clip = _keep_masked_clip(inst.Instances.clip)
    if not getattr(met.kpt_iou, "_k3_masked", False):
        met.kpt_iou = _kpt_iou_masked(met.kpt_iou)
    pval.kpt_iou = met.kpt_iou
    cls = getattr(tasks, "_K3_MASKED_LOSS", None)
    if cls is None:
        cls = build_loss_class(); tasks._K3_MASKED_LOSS = cls; tasks.PoseLoss26 = cls   # PoseModel.init_criterion picks it up
    return cls


def encode_masked(lines_kpts: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(N, K, 3) keypoints + (N, K) schema mask -> keypoints with v = 3 where mask == 0 (coords 0, 0)."""
    out = lines_kpts.copy()
    out[mask == 0] = (0.0, 0.0, MASKED_V)
    return out
