import sys; sys.path.insert(0, "src")
import nocta_synth as ns, bpy
ns.reset(); me, rig = ns.load_rig_horse("horse"); pb = rig.pose.bones
for p in pb:
    if any(s in p.name for s in ("forefoot", "f_toe", "hind_foot", "r_toe", "f_hoof", "r_hoof")) and p.name.endswith(".L"):
        cs = [(c.type, getattr(c, "subtarget", ""), round(c.influence, 2), c.mute) for c in p.constraints]
        print(p.name, "parent", p.parent.name if p.parent else None, "len", round(p.bone.length, 4), "inh_scale", p.bone.inherit_scale, cs)
for d in rig.animation_data.drivers:
    if ("forefoot" in d.data_path or "hind_foot" in d.data_path) and ".L" in d.data_path:
        print("DRV", d.data_path, d.driver.type, d.driver.expression, [(v.name, [t.data_path for t in v.targets]) for v in d.driver.variables])
