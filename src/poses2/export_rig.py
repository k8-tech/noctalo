"""python -m poses2.export_rig docs/poses2_reports/dataset_3000.json docs/poses2_reports/rig_poses_3000.json
Переводит принятые кадры сэмплера в позы Blender-рига (формат nocta_synth.pose_dict: контрол -> [rx,ry,rz], _roll, _belly).
Применять: ns.pose_horse_rig(name, {k: tuple(v) if isinstance(v, list) else v for k, v in rec["rig_pose"].items()}, loc, yaw)"""
import sys, json
from . import base_poses as bp
from .rig_map import to_rig

def main(src, dst):
    out = []
    for i, r in enumerate(json.load(open(src))):
        m = bp.POSES[r["other"] if r["other"] and r["t"] > 0.5 else r["base"]][1]       # режим посадки берёт ближайшая база
        rp = {k: (list(v) if isinstance(v, tuple) else v) for k, v in to_rig(r["dofs"], m).items()}
        out.append(dict(id=i, group=r["group"], base=r["base"], other=r["other"], t=r["t"], mirrored=r["mirrored"], yaw=r["yaw"], rig_pose=rp))
    json.dump(out, open(dst, "w"), ensure_ascii=False); print(len(out), "->", dst)

if __name__ == "__main__": main(*sys.argv[1:3])
