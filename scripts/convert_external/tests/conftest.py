import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIX = Path(__file__).resolve().parent / "fixtures"
MU_IDX = [1718, 1684, 1271, 1634, 1650, 1643, 1659, 925, 392, 564, 993, 726, 1585, 1556, 427, 1548, 967, 877]


@pytest.fixture
def maps():
    from convert_external.common import load_maps
    return load_maps()


@pytest.fixture
def fx(tmp_path):
    """Copy text fixtures and add the binary ones (png, npy, pickle) built here, values hand-chosen."""
    d = tmp_path / "fx"
    shutil.copytree(FIX, d)
    Image.new("RGB", (100, 60)).save(d / "horse30/labeled-data/H1/0001.png")
    Image.new("RGB", (100, 60)).save(d / "horse30/labeled-data/H1/0002.png")
    Image.new("RGB", (100, 60)).save(d / "horse30/labeled-data/H1/0003.png")
    (d / "animal_pose/imgs/horse").mkdir(parents=True)
    Image.new("RGB", (120, 60)).save(d / "animal_pose/imgs/horse/ho1.jpeg")
    # Mu2020: 2 frames, 3299 vertices; keypoint vertices placed on a grid, eye 0 visible, eye 1 hidden,
    # one hoof outside the 640x480 frame
    mu = d / "mu2020"
    mu.mkdir()
    for n, name in enumerate(["1_SK_horse_skeleton_horse_eat_anim_0.50_250.00_20.00_150.00.png",
                              "ori_2_SK_horse_skeleton_horse_death_anim_0.10_300.00_80.00_0.00.png"]):
        a = np.zeros((3299, 3))
        a[:, :2] = 300
        for j, v in enumerate(MU_IDX):
            a[v] = [100 + 10 * j, 100 + 5 * j, 1.0]
        a[MU_IDX[1], 2] = 0.0
        a[MU_IDX[6]] = [700, 100, 1.0]
        np.save(mu / f"{name}_kpts.npy", a)
        seg = np.zeros((480, 640), np.uint8)
        seg[90:220, 95:300] = 255
        Image.fromarray(seg).save(mu / f"{name}_seg.png")
    # AwA: 2 pickles, one with two animals; -1 = missing
    aw = d / "awa"
    aw.mkdir()
    base = {"left_eye": [10, 10], "right_eye": [14, 10], "nose": [12, 20], "tail_base": [60, 15],
            "tail_end": [65, 40], "left_earend": [9, 2], "right_earend": [15, 2], "front_left_knee": [20, 40],
            "front_left_paw": [20, 55], "back_left_thai": [55, 30], "neck_base": [18, 12],
            "front_left_thai": [21, 30], "bbox": [5, 1, 70, 58]}
    other = {"nose": [1, 1], "front_left_paw": [-1, -1], "bbox": [0, 0, 5, 5]}
    pickle.dump({"a1": base}, open(aw / "horse_1.pickle", "wb"))
    pickle.dump({"a1": base, "a2": other}, open(aw / "horse_2.pickle", "wb"))
    return d
