"""python -m poses2.show_library [out.png]  — по одному кадру на каждую базовую позу + статус проверок."""
import sys
from . import horse_skel as hs, base_poses as bp, render


def main(out="library.png", az=-35.0):
    fr = []
    for i, n in enumerate(bp.ORDER, 1):
        d, m = bp.POSES[n]
        f, P, root, info = hs.solve(d, m)
        bad = hs.check(f, P, m, info)
        fr.append((f, f"{i}. {n}  [{m.group}]", not bad, ",".join(bad)))
        print(f"{i:2d} {n:24s} {'OK' if not bad else bad}  root_z={root[2]:.2f} resid={info['ik_resid']:.3f} shift={info['shift']:.2f}")
    render.sheet(fr, out, cols=6, az=az)


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
