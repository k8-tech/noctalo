import sys, numpy as np
from . import horse_skel as hs, base_poses as bp
names = sys.argv[1:] or [n for n in bp.ORDER]
for n in names:
    d, m = bp.POSES[n]; f, P, root, info = hs.solve(d, m); bad = hs.check(f, P, m, info)
    if not bad: continue
    low = np.minimum(f.A[:,2], f.B[:,2]) - hs.RAD
    pen = [(hs.NAMES[i], round(float(low[i]),2)) for i in range(hs.N) if low[i] < -0.02 and not hs.NAMES[i].startswith('tail')]
    si = [(a,b,round(x,2)) for a,b,x in hs.self_intersections(f)]
    sup = [f.legpts[l][hs.PT_IDX[c[0]]][:2].round(2).tolist() for l,c in m.contacts.items() if c[1]=='stance']
    print(n, bad, "\n  floor:", pen, "\n  inter:", si, "\n  com:", f.com[:2].round(2), "sup:", sup, "resid", round(info['ik_resid'],3))
