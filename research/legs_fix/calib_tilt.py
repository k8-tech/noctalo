"""Calibrate the pastern (toe IK control) tilt that keeps the leg natural when a planted hoof is ahead of / behind its home:
for each fore-aft hoof offset dx scan the toe control rx and report stretch, carpus / hock, fetlock angles."""
import sys, math; sys.path.insert(0, "src")
import nocta_synth as ns, bpy, legqa, motion as mo
from mathutils import Vector
ns.reset(); name = ns.build_horse_rig("horse"); rig = bpy.data.objects[ns.INFO[name]["rig"]]
ns.apply_pose(rig, {"_ik": True}); bpy.context.view_layer.update()
for f, j, joint, fet in (("LF", "DEF-upper_arm.L", "carpus.L", "f_fetlock.L"), ("LH", "DEF-thigh.L", "hock.L", "h_fetlock.L")):
    print("==", f)
    for dx in (-0.35, -0.25, -0.15, 0.0, 0.15, 0.25, 0.35):          # + = forward (armature -Y)
        rows = []
        for rx in range(-40, 41, 4):
            for g in mo.HOOVES: rig.pose.bones[mo.IK[g]].location = (0, 0, 0); ns._rot(rig, mo.TOE[g], 0, 0, 0)
            rig.pose.bones[mo.IK[f]].location = Vector((0, -dx, 0)); ns._rot(rig, mo.TOE[f], rx, 0, 0)
            bpy.context.view_layer.update(); m = legqa.measure(name)
            seg = [k for k in m["seg"] if k.endswith(".L")]; st = max(abs(m["seg"][k] - 1) for k in seg)
            ks = [k for k in m["ang"] if k.endswith(".L") and ((k[:1] in "ecf") if f[1] == "F" else (k[:1] in "sh"))]
            rows.append((rx, round(st, 3), {k: m["ang"][k] for k in ks}))
        ok = [r for r in rows if r[1] < 0.005]
        best = min(ok, key=lambda r: abs(r[2][joint])) if ok else None
        print(f"dx {dx:+.2f}: valid rx {[r[0] for r in ok]}  best {best}")
