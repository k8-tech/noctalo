"""Build-only smoke test of the presets (no render): python stalltest.py [ids]. Builds each preset several times, makes the camera, fittings and
zone, and prints the footprint, size, zone and object count. Catches errors in seconds instead of after a render."""
import sys, os, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, nocta_synth as ns, variety as vr, stalls as sl
ids = [int(a) for a in sys.argv[1:]] or list(range(1, sl.N_PRESETS + 1))
for pid in ids:
    for seed in range(3):
        rng = random.Random(pid * 100 + seed); spec = vr.camera_spec(rng); ns.set_resolution(*vr.ASPECTS[spec["aspect"]]); sc = ns.reset()
        t = time.time(); st = sl.build(sc, rng, pid); cam = st.camera(sc, rng, spec); d = st.populate(sc, rng, [(0, 0, 1.0)]); z = st.zone_polygon(cam)
        print(f"{pid:2d} {st.name:<28} {st.sx}x{st.sy} H={st.H:.1f} zone_h={st.zone_h:.1f} mount={spec['mount']:<6} lens={spec['lens']:<7} zone_pts={len(z):2d} objs={len(bpy.data.objects):4d} {time.time() - t:.1f}s")
