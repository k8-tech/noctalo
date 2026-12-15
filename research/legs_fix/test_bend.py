"""Front IK chain bend direction (elbow flip) with / without a pre-bend of the MCH IK bones; hind cannon stretch under drop / offsets."""
import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
ns.apply_pose(rig, {"_ik": True})
def run(tag):
    out = []
    for up, back, flex in ((0.0, 0.0, 0), (0.08, 0.0, 25), (0.12, -0.10, 30), (0.10, 0.15, 30), (0.05, 0.25, 10), (0.0, 0.2, 0), (0.0, -0.2, 0), (0.15, 0.05, 40)):
        for g in mo.HOOVES: pb[mo.IK[g]].location = (0, 0, 0); ns._rot(rig, mo.IK[g], 0, 0, 0)
        pb[mo.IK["LF"]].location = Vector((0, back, up)); ns._rot(rig, mo.IK["LF"], flex, 0, 0)
        pb[mo.IK["LH"]].location = Vector((0, back, up)); ns._rot(rig, mo.IK["LH"], flex * 0.6, 0, 0)
        bpy.context.view_layer.update(); m = legqa.measure(name)
        out.append(f"up{up} back{back} flex{flex}: st {legqa.max_stretch(m)[0]:.3f} {legqa.max_stretch(m)[1]} elbow {m['ang']['elbow.L']:.0f} carpus {m['ang']['carpus.L']:.0f} stifle {m['ang']['stifle.L']:.0f} hock {m['ang']['hock.L']:.0f} hfet {m['ang']['h_fetlock.L']:.0f}")
    print("==", tag); print("\n".join(out))
run("no pre-bend")
for s_ in "LR":
    for b in ("MCH-forearm_ik", "MCH-forearm_ik2"): ns._rot(rig, f"{b}.{s_}", -8, 0, 0)
run("pre-bend forearm -8")
for d in (0.0, 0.03, 0.06):
    for g in mo.HOOVES: pb[mo.IK[g]].location = (0, 0, 0); ns._rot(rig, mo.IK[g], 0, 0, 0)
    pb["torso"].location = (0, 0, -d); bpy.context.view_layer.update(); m = legqa.measure(name)
    print("drop", d, "st", legqa.max_stretch(m), {k: v for k, v in m["ang"].items() if k.endswith("L")})
