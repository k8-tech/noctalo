"""Inspect the leg chains of the rigged horse: custom properties of the limb parent bones, ik_stretch of every leg pose bone,
IK constraints (use_stretch, chain_count), bone lengths. Run: .venv/bin/python research/legs_fix/inspect_rig.py"""
import sys, os; sys.path.insert(0, "src")
import nocta_synth as ns, bpy
ns.reset()
me, rig = ns.load_rig_horse("horse")
pb = rig.pose.bones
print("== limb parent custom props")
for n in ("upper_arm_parent.L", "upper_arm_parent.R", "thigh_parent.L", "thigh_parent.R"):
    print(n, {k: (pb[n][k] if not hasattr(pb[n][k], "to_dict") else "<grp>") for k in pb[n].keys()})
print("== bones with ik_stretch > 0, IK constraints, stretch-to / limit-distance / scale constraints")
for p in pb:
    if p.ik_stretch > 0: print("ik_stretch", p.name, p.ik_stretch)
    for c in p.constraints:
        if c.type == "IK": print("IK", p.name, "target", c.subtarget, "pole", c.pole_subtarget, "chain", c.chain_count, "use_stretch", c.use_stretch, "infl", c.influence)
        if c.type in ("STRETCH_TO", "LIMIT_DISTANCE", "MAINTAIN_VOLUME", "COPY_SCALE", "TRANSFORM"): print(c.type, p.name, "->", getattr(c, "subtarget", ""), "infl", round(c.influence, 3))
print("== leg deform bones (rest length, parent, bbone segments)")
for p in pb:
    if p.name.startswith("DEF-") and any(s in p.name for s in ("arm", "fore", "toe", "thigh", "leg", "foot", "shoulder", "scap", "hoof")):
        print(p.name, round(p.bone.length, 4), p.parent.name if p.parent else None, p.bone.bbone_segments, "inherit_scale", p.bone.inherit_scale)
# drivers that read IK_Stretch
ad = rig.animation_data
if ad:
    for d in ad.drivers:
        for v in d.driver.variables:
            for t in v.targets:
                if t.data_path and "Stretch" in t.data_path: print("driver", d.data_path, "<-", t.data_path)
print("rig scale", tuple(rig.scale))
print("== stretch drivers: expression + Limit Scale settings")
for d in rig.animation_data.drivers:
    if "ik_stretch" in d.data_path or "ik2_stretch" in d.data_path:
        b = d.data_path.split('"')[1]; c = pb[b].constraints["Limit Scale"]
        print(d.data_path, "expr:", d.driver.expression, "type", d.driver.type, "| limit y", c.use_max_y, c.max_y, c.use_min_y, c.min_y, "| parent", pb[b].parent.name)
for p in pb:
    if "ik" in p.name and any(s in p.name for s in ("thigh", "upper_arm", "lower_leg", "forearm", "foot", "fore")):
        cs = [(c.type, getattr(c, "subtarget", ""), getattr(c, "use_stretch", None), getattr(c, "chain_count", None)) for c in p.constraints]
        print("IKBONE", p.name, "ik_stretch", p.ik_stretch, "lock", tuple(p.lock_ik_x for _ in [0]), cs)
