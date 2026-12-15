"""motion._apply with the v0.11m2 leg solver on hand-made frames: fore hoof forward / back / lifted; report stretch, angles, drops, toe."""
import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
ns.reset(); name = ns.build_horse_rig("horse"); homes, _ = mo.setup(name); inf = ns.INFO[name]
def fr_(off=None):
    fr = dict(P={}, body=(0.0, 0.0, 0.0), dz=0.0, feet={f: dict(T=homes[f], yaw=0.0, flex=0.0, toe=0.0, planted=True, toe_rest=False) for f in mo.HOOVES})
    for f, (dx, dz, fl, planted) in (off or {}).items():
        fr["feet"][f] = dict(T=(homes[f][0] + dx, homes[f][1], homes[f][2] + dz), yaw=0.0, flex=fl, toe=0.0, planted=planted, toe_rest=False)
    return fr
for lab, off in (("rest", {}), ("LF +0.15", {"LF": (0.15, 0, 0, True)}), ("LF +0.20", {"LF": (0.20, 0, 0, True)}), ("LF -0.25", {"LF": (-0.25, 0, 0, True)}),
                 ("LF -0.30 RF +0.15", {"LF": (-0.30, 0, 0, True), "RF": (0.15, 0, 0, True)}), ("LH +0.3", {"LH": (0.3, 0, 0, True)}), ("LH -0.1", {"LH": (-0.1, 0, 0, True)}),
                 ("LF swing fwd", {"LF": (0.15, 0.06, 10, False)}), ("LF swing mid", {"LF": (0.0, 0.10, 28, False)}), ("LF swing back", {"LF": (-0.2, 0.06, 20, False)})):
    fr = fr_(off); K, so = mo.pose_frame(name, fr); m = legqa.measure(name)
    print(f"{lab:20s} st {legqa.max_stretch(m)[0]:.3f} {legqa.max_stretch(m)[1]:18s} drop {inf['motion']['last_drop']} sole LF {so['LF']['z']-inf['motion']['sole0']['LF']:+.3f} bad {legqa.check(m)}\n    ",
          {k: v for k, v in m["ang"].items() if abs(v) > 2})
