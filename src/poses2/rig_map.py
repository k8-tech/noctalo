"""Перевод углов моего скелета (horse_skel) в позу Blender-рига (nocta_synth.pose_dict: контрол -> (rx, ry, rz) градусы + _roll, _belly).
Соответствия проверены пробой рига (rig_probe.py): углы идут 1:1 от нейтральной стойки, знаки ниже."""
import numpy as np

# усиление: хвост в риге — цепочка из ~4 звеньев, одна команда rx даёт ~4x поворота
TAIL_GAIN = 1.0 / 4.0
NECK_DOWN_SPLIT = 0.25     # доля опускания шеи, которую отдаём основанию шеи (spine_fk.006), как в собственной позе «ест» модели


def to_rig(P, meta):
    g = lambda k: float(P.get(k, 0.0))
    R = {}
    for s in "LR":
        out = -1.0 if s == "L" else 1.0                           # «в сторону от корпуса» = ry с этим знаком
        R[f"upper_arm_fk.{s}"] = (-g(f"F{s}.sh_p"), out * g(f"F{s}.sh_a"), 0)
        R[f"forearm_fk.{s}"] = (-g(f"F{s}.el"), 0, 0)
        R[f"forefoot_fk.{s}"] = (g(f"F{s}.ca"), 0, 0)
        R[f"f_toe_fk.{s}"] = (g(f"F{s}.fe"), 0, 0)
        R[f"thigh_fk.{s}"] = (-g(f"H{s}.hip_p"), out * g(f"H{s}.hip_a"), 0)
        R[f"lower_leg_fk.{s}"] = (g(f"H{s}.st"), 0, 0)
        R[f"hind_foot_fk.{s}"] = (-g(f"H{s}.ho"), 0, 0)
        R[f"r_toe_fk.{s}"] = (g(f"H{s}.hf"), 0, 0)
    neck = -(g("n1_p") + g("n2_p"))                               # + = вниз
    sp = neck * NECK_DOWN_SPLIT if neck > 0 else 0.0
    R["spine_fk.006"] = (sp, 0, 0)
    R["neck"] = (neck - sp, 0, g("n1_y") + g("n2_y"))
    R["head"] = (-g("h_p"), g("h_r"), g("h_y"))
    R["torso"] = (-g("pitch"), 0, 0)
    tp = g("t0_p") + g("t1_p") + g("t2_p"); ty = g("t0_y") + g("t1_y") + g("t2_y")
    R["tail_master.001"] = (-tp * TAIL_GAIN, 0, -ty * TAIL_GAIN)
    roll = g("roll")
    R["_roll"] = -roll
    R["_belly"] = 1.0 if (meta.mode == "body" and abs(roll) < 45) else 0.0
    return R
