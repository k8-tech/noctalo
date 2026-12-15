import sys; sys.path.insert(0, "src")
import nocta_synth as ns, bpy
ns.reset(); me, rig = ns.load_rig_horse("horse"); pb = rig.pose.bones
b = rig.data.bones["torso"]; print("torso head", tuple(b.head_local), "tail", tuple(b.tail_local)); print(b.matrix_local.to_3x3())
S0 = pb["DEF-upper_arm.L"].head.copy(); pb["torso"].location = (0, 0, -0.1); bpy.context.view_layer.update(); print("shoulder moved by", tuple(pb["DEF-upper_arm.L"].head - S0))
print("hip moved", tuple(pb["DEF-thigh.L"].head))
for n in ("MCH-forefoot_ik.parent.L",): print([ (t.subtarget, round(t.weight,2)) for t in pb[n].constraints[0].targets])
