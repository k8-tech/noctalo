import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
ns.apply_pose(rig, {"_ik": True}); bpy.context.view_layer.update()
for back in (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3):
    for d in (0.0, 0.02, 0.04):
        for g in mo.HOOVES: pb[mo.IK[g]].location = (0, 0, 0)
        pb[mo.IK["LH"]].location = Vector((0, back, 0)); pb["torso"].location = (0, 0, -d); bpy.context.view_layer.update(); m = legqa.measure(name)
        S = pb["DEF-thigh.L"].head; F = pb["MCH-thigh_ik2_target.L"].head
        print(f"hind back {back:+.1f} drop {d}: hip-fet {(S-F).length:.3f} st {m['seg']['h_cannon.L']:.3f} tib {m['seg']['tibia.L']:.3f} stifle {m['ang']['stifle.L']:.0f} hock {m['ang']['hock.L']:.0f} hfet {m['ang']['h_fetlock.L']:.0f}")
