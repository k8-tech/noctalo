import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
ns.apply_pose(rig, {"_ik": True})
for lab, loc, rot in (("yaw20", (0, 0, 0), (0, 0, 20)), ("yaw-20", (0, 0, 0), (0, 0, -20)), ("lat_out.08", (0.08, 0, 0), (0, 0, 0)), ("lat_in.08", (-0.08, 0, 0), (0, 0, 0)),
                      ("fwd.2", (0, -0.2, 0), (0, 0, 0)), ("fwd.3", (0, -0.3, 0), (0, 0, 0)), ("fwd.2 drop.02", (0, -0.2, 0.02), (0, 0, 0)), ("flex10", (0, 0, 0), (10, 0, 0)), ("flex-10", (0, 0, 0), (-10, 0, 0))):
    for g in mo.HOOVES: pb[mo.IK[g]].location = (0, 0, 0); ns._rot(rig, mo.IK[g], 0, 0, 0)
    pb[mo.IK["LH"]].location = Vector(loc); ns._rot(rig, mo.IK["LH"], *rot); bpy.context.view_layer.update(); m = legqa.measure(name)
    print(lab, {k: v for k, v in m["seg"].items() if abs(v - 1) > 0.003}, {k: v for k, v in m["ang"].items() if k.endswith("L") and k[:1] in "sh"})
