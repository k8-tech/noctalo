"""Sign check of legqa angles (FK) and the IK stretch experiment: pull each IK foot control away from the body, measure bone ratios
with IK_Stretch = 1 (rig default) and 0, and with MCH ik_stretch 0.1 (default) and 0."""
import sys; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector
ns.reset(); ns.HAIR_MODE = "particles" if hasattr(ns, "HAIR_MODE") else None
name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]
def show(tag):
    bpy.context.view_layer.update(); m = legqa.measure(name); st, b = legqa.max_stretch(m)
    print(f"{tag:42s} max stretch {st:.3f} ({b}) seg", {k: v for k, v in m["seg"].items() if abs(v - 1) > 0.005}, "\n   ang", {k: v for k, v in m["ang"].items() if abs(v) > 1})
ns.apply_pose(rig, {}); show("FK rest")
ns.apply_pose(rig, {"forefoot_fk.L": (30, 0, 0), "hind_foot_fk.L": (-30, 0, 0), "forearm_fk.R": (-30, 0, 0), "lower_leg_fk.R": (30, 0, 0)}); show("FK carpusL+30 hockL-30 elbowR-30 stifleR+30")
ns.apply_pose(rig, {"_ik": True}); show("IK rest")
for st_val in (1.0, 0.0):
    for n in ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R"): rig.pose.bones[n]["IK_Stretch"] = st_val
    rig.update_tag()
    for dist in (0.10, 0.25, 0.45):
        for f in mo.HOOVES: rig.pose.bones[mo.IK[f]].location = (0, 0, 0)
        # body frame -> armature: the horse faces -Y; pull fore feet forward (-Y) and hind feet back (+Y), and all down (-Z)
        rig.pose.bones[mo.IK["LF"]].location = Vector((0, -dist, 0)); rig.pose.bones[mo.IK["LH"]].location = Vector((0, dist, 0))
        rig.pose.bones[mo.IK["RF"]].location = Vector((0, 0, -dist * 0.3)); rig.pose.bones[mo.IK["RH"]].location = Vector((0, 0, -dist * 0.3))
        show(f"IK_Stretch={st_val} pull {dist}")
for p in rig.pose.bones:
    if p.ik_stretch > 0 and ("leg" in p.name or "arm" in p.name or "foot" in p.name or "thigh" in p.name): p.ik_stretch = 0.0
rig.update_tag(); show("IK_Stretch=0 + ik_stretch=0 pull 0.45")
