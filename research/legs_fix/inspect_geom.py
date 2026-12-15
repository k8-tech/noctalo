import sys; sys.path.insert(0, "src")
import nocta_synth as ns, bpy
ns.reset(); me, rig = ns.load_rig_horse("horse"); B = rig.data.bones
r = lambda v: tuple(round(x, 3) for x in v)
for s in ("L",):
    for n in ("ORG-shoulder", "ORG-upper_arm", "ORG-forearm", "ORG-forefoot", "ORG-f_toe", "ORG-f_hoof", "forefoot_ik", "f_toe_ik", "forefoot_heel_ik", "MCH-upper_arm_ik2_target", "MCH-upper_arm_ik_target", "upper_arm_ik_target", "MCH-forefoot_track",
              "ORG-thigh", "ORG-lower_leg", "ORG-hind_foot", "ORG-r_toe", "ORG-r_hoof", "hind_foot_ik", "r_toe_ik", "hind_foot_heel_ik", "MCH-thigh_ik2_target", "MCH-thigh_ik_target", "thigh_ik_target", "MCH-hind_foot_ik3"):
        b = B.get(f"{n}.{s}")
        if b: print(f"{n:28s} head {r(b.head_local)} tail {r(b.tail_local)} len {b.length:.3f} parent {b.parent.name if b.parent else None}")
pb = rig.pose.bones
for n in ("MCH-upper_arm_ik2_target.L", "MCH-upper_arm_ik_target.L", "MCH-thigh_ik2_target.L", "MCH-thigh_ik_target.L", "MCH-forearm_ik2.L", "MCH-forearm_ik.L", "MCH-lower_leg_ik.L", "MCH-lower_leg_ik2.L", "MCH-hind_foot_ik3.L"):
    print(n, "parent", pb[n].parent.name if pb[n].parent else None, [(c.type, getattr(c, "subtarget", ""), getattr(c, "pole_subtarget", ""), round(c.influence, 2)) for c in pb[n].constraints])
