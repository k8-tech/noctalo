"""Shared by dataset.py / train.py / predict.py: the 26 points, name mapping from the older sets, zone masking."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]; ANNO = ROOT / "real/anno26"; DATA = ANNO / "_dataset"; RUNS = ROOT / "runs/anno26"
NAMES = ["muzzle_tip", "l_eye", "r_eye", "l_ear", "r_ear", "poll", "crest_mid", "withers", "mid_back", "croup", "tail_base", "tail_tip",
         "l_shoulder", "r_shoulder", "l_carpus", "r_carpus", "l_front_toe", "r_front_toe", "l_tuber_coxae", "r_tuber_coxae",
         "l_stifle", "r_stifle", "l_hock", "r_hock", "l_hind_toe", "r_hind_toe"]
FLIP = [NAMES.index(n if n[:2] not in ("l_", "r_") else ("r_" if n[0] == "l" else "l_") + n[2:]) for n in NAMES]
# old name -> new name, used to start the new head from an old checkpoint (nose and coronet are only close to muzzle tip and toe)
OLD = dict(nose="muzzle_tip", neck="poll", l_front_hoof="l_front_toe", r_front_hoof="r_front_toe", l_hind_hoof="l_hind_toe", r_hind_hoof="r_hind_toe")
MASKED = 3   # "no label" for the masked loss (scripts/k3/masked_pose.py)

def zone_image(path, name):
    """The camera's target-stall zone, everything else painted grey, as the models were trained (spec section 4)."""
    im = Image.open(path).convert("RGB")
    zones = json.loads((ROOT / "real/zones.json").read_text())
    key = next((k for k in zones if name.startswith(k)), None)
    if not key: return im
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon([tuple(p) for p in zones[key]], fill=255)
    return Image.composite(im, Image.new("RGB", im.size, (114, 114, 114)), m)

def held_out(name):
    """About every fifth real frame is never trained on: the honest score of each new model."""
    import hashlib
    return int(hashlib.sha1(name.encode()).hexdigest(), 16) % 5 == 0

def approved():
    """Real frames the reviewer marked done (not skipped): [(batch, name, checked_json)]."""
    out = []
    for f in sorted(ANNO.glob("batch_*/checked/*.json")):
        c = json.loads(f.read_text())
        if c.get("done") and not c.get("skip") and "synthetic" not in f.parts[-3]: out.append((f.parts[-3], f.stem, c))
    return out
