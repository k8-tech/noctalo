import sys, os, math; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nocta_synth as ns, bpy, numpy as np
sc = ns.reset(); ns.set_resolution(480, 360)
ns.build_horse_rig("horse", scale=1.0, coat="bay")
rig = bpy.data.objects["horse_rig"]
def kp(P):
    K = ns.pose_horse_rig("horse", P, (0, 0), 0.0)
    return {k: np.array(v) for k, v in K.items()}
def show(tag, P):
    K = kp(P); print(tag, {k: K[k].round(2).tolist() for k in ("nose", "neck", "withers", "l_shoulder", "l_carpus", "l_front_hoof", "l_stifle", "l_hock", "l_hind_hoof", "tail_base", "tail_tip")})
print([b.name for b in rig.pose.bones if "fk" in b.name or b.name in ("torso","chest","hips","neck","head","tail_master.001")])
show("rest", {})
show("neck+40", {"neck": (40, 0, 0)}); show("head+40", {"head": (40, 0, 0)}); show("neckrz+40", {"neck": (0, 0, 40)}); show("neckry+40", {"neck": (0, 40, 0)})
show("arm+30", {"upper_arm_fk.L": (30, 0, 0)}); show("armry+30", {"upper_arm_fk.L": (0, 30, 0)}); show("armrz+30", {"upper_arm_fk.L": (0, 0, 30)})
show("thigh+30", {"thigh_fk.L": (30, 0, 0)}); show("torso+20", {"torso": (20, 0, 0)}); show("hips+20", {"hips": (20, 0, 0)})
show("tail+30", {"tail_master.001": (30, 0, 0)}); show("tailrz+30", {"tail_master.001": (0, 0, 30)})
