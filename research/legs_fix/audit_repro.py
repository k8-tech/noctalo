"""Does the geometry-only audit (out/v11m_legaudit) reproduce the frames of datasets/noctalo22_v11m? Median 2D keypoint error, frames 0/10/20."""
import json, glob, numpy as np, sys
res = {}
for f in sorted(glob.glob('out/v11m_legaudit/chunk_*/dry_seq_*.json')):
    d = json.load(open(f)); sid = f"seq_{d['series']:03d}"; errs = []
    for k in (0, 10, 20):
        t = glob.glob(f'datasets/noctalo22_v11m/truth/*/{sid}_f{k:03d}.json')
        if not t or k >= len(d['frames']): continue
        T = json.load(open(t[0])); P = {p['name']: (p['x'], p['y']) for p in T['points']}
        errs.append(np.median([np.hypot(P[n][0] - v[0], P[n][1] - v[1]) for n, v in d['frames'][k]['kp2d'].items() if n in P]))
    res[sid] = round(float(np.max(errs)), 2) if errs else None
json.dump(res, open('research/legs_fix/audit_repro.json', 'w'), indent=1)
print(res); print("exact (<0.5 px):", sum(1 for v in res.values() if v is not None and v < 0.5), "of", len(res))
