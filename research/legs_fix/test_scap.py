import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
ns.apply_pose(rig, {"_ik": True}); bpy.context.view_layer.update()
print([b.name for b in pb if "shoulder" in b.name and ".L" in b.name])
S0 = pb["DEF-upper_arm.L"].head.copy()
for a in (-12, -6, 6, 12):
    ns._rot(rig, "shoulder.L", a, 0, 0); bpy.context.view_layer.update(); m = legqa.measure(name)
    print("shoulder rx", a, "joint moved", tuple(round(x, 3) for x in pb["DEF-upper_arm.L"].head - S0), "st", legqa.max_stretch(m), "elbow", m["ang"]["elbow.L"], "carpus", m["ang"]["carpus.L"])
