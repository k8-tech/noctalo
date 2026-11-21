"""python -m poses2.make_report [outdir] [n_dataset]  — таблица ограничений, лист библиотеки, лист разброса, датасет и статистика."""
import sys, os, json, random
from . import horse_skel as hs, base_poses as bp, sampler, render


def limits_md():
    L = ["| Сустав | DOF | Направление «+» | min° | max° | σ шума° |", "|---|---|---|---|---|---|"]
    for j, k, d, lo, hi, sg in hs.LIMITS_TABLE: L.append(f"| {j} | `{k}` | {d} | {lo} | {hi} | {sg} |")
    L.append(f"| корпус: тангаж | `pitch` | + = нос вверх | {hs.BODY_LIM['pitch'][0]:.0f} | {hs.BODY_LIM['pitch'][1]:.0f} | {hs.BODY_SIGMA['feet']['pitch']} (на ногах) / {hs.BODY_SIGMA['body']['pitch']} (лёжа) |")
    L.append(f"| корпус: крен | `roll` | + = левый бок вверх (лежит на правом) | {hs.BODY_LIM['roll'][0]:.0f} | {hs.BODY_LIM['roll'][1]:.0f} | {hs.BODY_SIGMA['feet']['roll']} / {hs.BODY_SIGMA['body']['roll']} |")
    L.append(f"\nСвязка: для задних ног `ho − st` ∈ [{hs.COUPLE_HO_ST[0]:.0f}, {hs.COUPLE_HO_ST[1]:.0f}]° (стифл и скакательный сгибаются согласованно).")
    return "\n".join(L)


def main(out="docs/poses2_reports", n=3000):
    os.makedirs(out, exist_ok=True)
    open(f"{out}/joint_limits.md", "w").write(limits_md() + "\n")
    fr = []
    for i, nme in enumerate(bp.ORDER, 1):
        d, m = bp.POSES[nme]; f, P, root, info = hs.solve(d, m); bad = hs.check(f, P, m, info)
        fr.append((f, f"{i}. {m.label}", not bad, ",".join(bad)))
    render.sheet(fr, f"{out}/library_{len(fr)}.png", cols=6)
    # разброс вокруг одной позы: 12 принятых кадров, сколько отброшено - считаем
    rng = random.Random(7); got, rej = [], 0
    while len(got) < 12:
        f, m, bad, rec = sampler.sample_one(rng, base="stand_rest_hind", p_interp=0.0, yaw=0.0)
        if bad: rej += 1
        else: got.append((f, f"отклонение {len(got)+1}", True, ""))
    render.sheet(got, f"{out}/variation_stand_rest_hind.png", cols=4)
    print("variation: rejected while collecting 12:", rej)
    acc, st = sampler.generate(n, seed=1)
    json.dump([r for _, r in acc], open(f"{out}/dataset_{n}.json", "w"))
    json.dump(st, open(f"{out}/stats_{n}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["docs/poses2_reports"]), *( [int(sys.argv[2])] if len(sys.argv) > 2 else []))
