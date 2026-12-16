"""Summary of a gen.py --dry 1 motion json (dry_seq_<id>.json): activity shares, body path, leg QA breaks by frame.
python scripts/tools/dry_report.py <dry_seq.json> [box_len_m]"""
import sys, json, collections, numpy as np
j = json.load(open(sys.argv[1])); F = j["frames"]; n = len(F)
act = collections.Counter(f["activity"] for f in F); B = np.array([f["body"][:2] for f in F]); path = float(np.hypot(*np.diff(B, axis=0).T).sum())
W = np.array([f["kp2d"]["withers"] for f in F])
pair = sum(1 for f in F if (f["feet"]["LF"] != "stance" and f["feet"]["RF"] != "stance") or (f["feet"]["LH"] != "stance" and f["feet"]["RH"] != "stance"))
print("frames", n, "activity", {k: round(v / n, 2) for k, v in act.items()}, "body path m", round(path, 2),
      ("= %.2f box lengths" % (path / float(sys.argv[2]))) if len(sys.argv) > 2 else "", "withers px path", round(float(np.hypot(*np.diff(W, axis=0).T).sum())),
      "both fores / hinds in air frames", pair, "params", j["params"])
for f in F:
    if f["bad"]: print(" bad f%03d t=%.3f %s feet %s %s" % (f["frame"], f["t"], f["activity"], f["feet"], f["bad"][:3]))
