import json
from pathlib import Path

import pytest

from convert_external import animal_pose, ap10k_yolo, aptv2, awa_pose, horse30, mu2020, to_coco
from convert_external.common import K, NOCTALO22, Writer, parse_yolo_line

I = {n: i for i, n in enumerate(NOCTALO22)}


def read(out, rid):
    return json.loads((Path(out) / "truth_ext" / f"{rid}.json").read_text())


def lines(out, split, rid, sub="labels"):
    return [l for l in (Path(out) / sub / split / f"{rid}.txt").read_text().splitlines() if l]


def check_format(out):
    n = 0
    for f in Path(out).glob("labels/*/*.txt"):
        for l in f.read_text().splitlines():
            p = l.split()
            assert len(p) == 71
            coords = p[1:5] + [v for i, v in enumerate(p[5:]) if i % 3 != 2]
            assert all(0.0 <= float(v) <= 1.0 for v in coords)
            cls, box, kp = parse_yolo_line(l)
            for x, y, v in kp:
                assert v in (0, 1, 2)
                assert (v == 0) == (x == 0 and y == 0) or v > 0
            n += 1
    return n


def test_aptv2(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "aptv2", "aptv2", maps, "x").convert(aptv2.load(fx / "aptv2", (3,))).finish()
    assert st["images"] == 1 and st["instances"] == 1 and st["oob_points"] == 1
    r = read(out, "aptv2_000001")
    ins = r["instances"][0]
    # dropped AP-10K neck/shoulders: labelled in source but mask 0, v 0
    for n in ("neck", "l_shoulder", "r_shoulder"):
        assert ins["schema_mask"][I[n]] == 0 and ins["keypoints_px"][I[n]][2] == 0
    assert ins["keypoints_px"][I["r_eye"]] == [22, 11, 1]          # COCO v=1 kept as occluded
    assert ins["keypoints_px"][I["l_hind_hoof"]][2] == 0              # x=120 > width 100 -> oob
    assert ins["schema_mask"][I["l_ear"]] == 0 and ins["schema_mask"][I["l_carpus"]] == 1
    assert ins["folder_species"] == "horse" and r["horse_id"] == "7_t1" and r["split_hint"] == "train"
    assert check_format(out) == 1
    # zebra only on request
    out2 = tmp_path / "o2"
    st2 = Writer(out2, "aptv2", "aptv2", maps, "x").convert(aptv2.load(fx / "aptv2", (3, 12))).finish()
    assert st2["instances"] == 2


def test_ap10k_yolo(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "ap10k", "ap10k", maps, "x").convert(ap10k_yolo.load(fx / "ap10k_yolo")).finish()
    assert st["instances"] == 1                                       # cat line ignored
    ins = read(out, "ap10k_000001")["instances"][0]
    assert ins["keypoints_px"][I["neck"]][2] == 0 and ins["schema_mask"][I["neck"]] == 0
    assert ins["keypoints_px"][I["l_shoulder"]][2] == 0 and ins["schema_mask"][I["l_shoulder"]] == 0
    assert ins["keypoints_px"][I["tail_base"]] == [0.6, 0.3, 1]
    assert ins["keypoints_px"][I["r_eye"]][2] == 0 and ins["schema_mask"][I["r_eye"]] == 1
    _, box, kp = parse_yolo_line(lines(out, "train", "ap10k_000001")[0])
    assert box == [0.5, 0.5, 0.4, 0.6] and kp[I["l_eye"]] == [0.4, 0.3, 2]


def test_horse30_one_sided(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "horse30", "horse30_nearright", maps, "x").convert(horse30.load(fx / "horse30", maps)).finish()
    assert st["images"] == 2 and st["skipped_no_bbox"] == 1          # single-point frame -> no bbox
    ins = read(out, "horse30_H1_0001")["instances"][0]
    m = ins["schema_mask"]
    for n in ("l_eye", "l_shoulder", "l_stifle", "neck", "tail_base", "l_ear", "croup", "tail_tip"):
        assert m[I[n]] == 0, n                                        # far side / absent -> mask 0, not v=0 visible-missing
    # fixture horse faces right (Nose x=90 > Ischium x=15) -> camera sees its RIGHT side
    assert ins["keypoints_px"][I["r_eye"]] == [80, 15, 2]
    assert ins["keypoints_px"][I["r_carpus"]] == [70, 40, 2]        # Nearknee -> r_carpus
    assert ins["keypoints_px"][I["l_carpus"]] == [72, 41, 2]        # Offknee -> l_carpus
    assert ins["keypoints_px"][I["r_shoulder"]] == [65, 25, 2] and ins["keypoints_px"][I["r_stifle"]] == [30, 35, 2]
    assert ins["keypoints_px"][I["withers"]] == [55, 15, 2]
    assert ins["bbox_source"] == "keypoints+10%"
    x, y, w, h = ins["bbox_xywh_px"]                                  # all labelled source points (Ischium..Nose) + 10 %
    assert x == pytest.approx(15 - 7.5) and x + w == pytest.approx(97.5)
    ins2 = read(out, "horse30_H1_0002")["instances"][0]
    assert ins2["schema_mask"][I["r_eye"]] == 1 and ins2["keypoints_px"][I["r_eye"]][2] == 0  # NaN -> v0, mask 1
    assert check_format(out) == 2
    # the original keypoint_maps.json scheme (near = left) is still reproducible and is the exact mirror
    out2 = tmp_path / "old"
    # keypoint_maps_external.json `horse30` is now the corrected map (near = right); the old near = left map lives in maps_extra.json
    Writer(out2, "horse30", "horse30_nearleft_old", maps, "x").convert(horse30.load(fx / "horse30", maps, scheme="horse30_nearleft_old")).finish()
    old = read(out2, "horse30_H1_0001")["instances"][0]
    from convert_external.common import FLIP_IDX
    assert [old["keypoints_px"][FLIP_IDX[i]] for i in range(K)] == ins["keypoints_px"]


def test_animal_pose(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "animal_pose", "animal_pose", maps, "x").convert(
        animal_pose.load(fx / "animal_pose/keypoints.json", [fx / "animal_pose/imgs"])).finish()
    assert st["instances"] == 3 and st["txt_written"] == 1 and st["txt_pending_no_size"] == 1
    r = read(out, "animalpose_ho1")
    a = r["instances"][0]
    assert a["bbox_xywh_px"] == [15, 5, 75, 43]                       # xyxy -> xywh
    assert a["keypoints_px"][I["withers"]] == [50, 12, 2] and a["keypoints_px"][I["tail_base"]] == [80, 15, 2]
    assert a["keypoints_px"][I["l_carpus"]] == [56, 35, 2]          # left_front_knee
    assert a["schema_mask"][I["neck"]] == 0                           # throat is not the poll
    b = r["instances"][1]
    assert b["keypoints_px"][I["r_ear"]] == [0, 0, 0] and b["keypoints_px"][I["l_ear"]] == [10, 5, 2]
    assert len(lines(out, "all", "animalpose_ho1")) == 2
    assert read(out, "animalpose_2008_000001")["img_w"] is None      # VOC image missing -> truth only


def test_mu2020_chin_as_nose(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "mu2020", "mu2020_tigdog18", maps, "x").convert(mu2020.load(fx / "mu2020", maps)).finish()
    assert st["images"] == 2 and st["oob_points"] == 2
    rid = "mu2020_1_SK_horse_skeleton_horse_eat_anim_0.50_250.00_20.00_150.00"
    r = read(out, rid)
    ins = r["instances"][0]
    assert ins["quality"][I["nose"]] == "approx"                      # chin
    assert ins["keypoints_px"][I["nose"]] == [120, 110, 2]           # vertex 1271 = source index 2
    assert ins["keypoints_px"][I["r_eye"]][2] == 1                    # vertex hidden -> v=1
    assert ins["keypoints_px"][I["r_hind_hoof"]][2] == 0              # x=700 outside 640 -> v=0
    assert ins["schema_mask"][I["tail_base"]] == 0                    # rump index 7 not mapped
    assert ins["bbox_xywh_px"] == [95, 90, 205, 130] and ins["bbox_source"] == "mask"
    assert r["video_id"] == "eat" and r["texture"] == "random"


def test_awa(fx, maps, tmp_path):
    out = tmp_path / "o"
    st = Writer(out, "awa_pose", "awa_pose39", maps, "x").convert(awa_pose.load(fx / "awa", maps)).finish()
    assert st["instances"] == 3 and st["txt_written"] == 0
    a = read(out, "awapose_horse_1")["instances"][0]
    assert a["keypoints_px"][I["tail_tip"]] == [65, 40, 2] and a["quality"][I["tail_tip"]] == "check"
    assert a["keypoints_px"][I["l_ear"]] == [9, 2, 2]
    assert a["schema_mask"][I["neck"]] == 0 and a["schema_mask"][I["l_shoulder"]] == 0  # neck_base / thai not mapped
    assert a["bbox_xywh_px"] == [5, 1, 65, 57]


def test_roundtrip_coco(fx, maps, tmp_path):
    outs = []
    for name, src, scheme, recs in [
        ("aptv2", "aptv2", "aptv2", aptv2.load(fx / "aptv2", (3, 12))),
        ("horse30", "horse30", "horse30_nearright", horse30.load(fx / "horse30", maps)),
        ("mu", "mu2020", "mu2020_tigdog18", mu2020.load(fx / "mu2020", maps)),
        ("ap", "animal_pose", "animal_pose", animal_pose.load(fx / "animal_pose/keypoints.json", [fx / "animal_pose/imgs"])),
        ("ap10k", "ap10k", "ap10k", ap10k_yolo.load(fx / "ap10k_yolo"))]:
        out = tmp_path / name
        Writer(out, src, scheme, maps, "x").convert(recs).finish()
        coco = to_coco.to_coco(out)
        assert len(coco["categories"][0]["keypoints"]) == K
        back = to_coco.from_coco(json.loads(json.dumps(coco)))
        assert back
        for rid, (split, ls, ms) in back.items():
            assert ls == lines(out, split, rid), rid
            assert ms == lines(out, split, rid, "masks"), rid
        outs.append(name)
    assert len(outs) == 5


def test_deterministic(fx, maps, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for o in (a, b):
        Writer(o, "aptv2", "aptv2", maps, "x").convert(list(reversed(aptv2.load(fx / "aptv2", (3, 12))))).finish()
    assert (a / "manifest.csv").read_text() == (b / "manifest.csv").read_text()
    for f in (a / "labels").rglob("*.txt"):
        assert f.read_text() == (b / f.relative_to(a)).read_text()
