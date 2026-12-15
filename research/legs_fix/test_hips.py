import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]; pb = rig.pose.bones
for P in ({"_ik": True}, {"_ik": True, "hips": (3, 0, 0)}, {"_ik": True, "hips": (0, 6, 0)}, {"_ik": True, "hips": (0, -6, 0)}, {"_ik": True, "torso": (2, 0, 0)}, {"_ik": True, "torso": (-2, 0, 0)}):
    ns.apply_pose(rig, P); pb["torso"].location = (0, 0, -0.02); bpy.context.view_layer.update(); m = legqa.measure(name)
    print(P, {k: v for k, v in m["seg"].items() if abs(v - 1) > 0.003}, {k: v for k, v in m["ang"].items() if k[:1] in "sh"})
print("thigh_ik2 parent", pb["MCH-thigh_ik2.L"].parent.name, "| thigh_ik parent", pb["MCH-thigh_ik.L"].parent.name, "| lower_leg_ik3 parent", pb["MCH-lower_leg_ik3.L"].parent.name)
