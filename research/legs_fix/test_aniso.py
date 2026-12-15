import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector, Matrix
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
inf = ns.INFO[name]
for an in ((1.2, 1, 1), (1.05, 1, 1), (0.9, 1, 1), (1, 0.95, 1), (1, 1, 0.95)):
    inf["aniso"] = an; homes, _ = mo.setup(name)
    fr = dict(P={}, body=(0.0, 0.0, 0.0), dz=0.0, feet={f: dict(T=homes[f], yaw=0.0, flex=0.0, toe=0.0, planted=True, toe_rest=False) for f in mo.HOOVES})
    mo._apply(name, fr); m = legqa.measure(name)
    fr["feet"]["LH"]["T"] = (homes["LH"][0] + 0.25, homes["LH"][1], homes["LH"][2]); mo._apply(name, fr); m2 = legqa.measure(name)
    print(an, "rest", {k: v for k, v in m["seg"].items() if abs(v - 1) > 0.003}, "| LH fwd .25", {k: v for k, v in m2["seg"].items() if abs(v - 1) > 0.003}, inf["motion"].get("last_drop"))
