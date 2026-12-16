"""Head init by keypoint name for every K3 set: the shared S22 points must give exactly the source model's outputs
(the cv4 branch width depends on K, so Ultralytics' own shape-matched loading skips it for S15/S29/S37)."""
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import train_k3 as T  # noqa: E402

CKPT = T.ROOT / "runs/pose_v1/train/weights/best.pt"


@pytest.mark.skipif(not CKPT.exists(), reason="pose_v1 checkpoint not on this machine")
@pytest.mark.parametrize("st", ["S15_annotation", "S22_current", "S29_training", "S37_master", "C11_common"])
def test_transfer_preserves_shared_points(st):
    from ultralytics.nn.tasks import PoseModel
    src = torch.load(CKPT, weights_only=False, map_location="cpu")["model"].float()
    S = T.SC["sets"]; K = S[st]["n"]
    m = PoseModel(dict(src.yaml), nc=1, data_kpt_shape=(K, 3), verbose=False); m.load(src, verbose=False)
    info = T.transfer_head(m, src, S["S22_current"]["names"], S[st]["names"])
    assert info["check_n_compared"] > 0 and info["check_max_abs_diff"] < 1e-4
    assert info["width_used"] >= info["width_src"]
    assert set(info["copied_points"]) == set(S[st]["names"]) & set(S["S22_current"]["names"])
