"""Библиотека базовых поз лошади. Каждая поза: углы суставов (см. LIMITS_TABLE) + метаданные посадки (Meta).
Группы для распределения датасета: stand / eat / lie / trans (названия долей вынесены в sampler.DIST)."""
from .horse_skel import Meta, LEGS

ST = lambda *ls: {l: ("hoof", "stance") for l in ls}
ALL4 = ST("FL", "FR", "HL", "HR")


def fr(side, **k): return {f"F{side}.{n}": v for n, v in k.items()}      # передняя нога
def hd(side, **k): return {f"H{side}.{n}": v for n, v in k.items()}      # задняя нога
def both(f, **k): return {**f("L", **k), **f("R", **k)}


POSES = {}            # name -> (dofs, Meta)
ORDER = []


def add(name, group, dofs, mode="feet", contacts=None, air_ok=(), static=True, com_tol=0.0, label=""):
    POSES[name] = (dict(dofs), Meta(name, group, mode, contacts if contacts is not None else (ALL4 if mode == "feet" else {}),
                                    air_ok, static, com_tol))
    POSES[name][1].label = label or name
    ORDER.append(name)


# ═════════════ СТОИТ ═════════════
add("stand_straight", "stand", {}, label="стоит прямо")
add("stand_rest_hind", "stand", {**hd("R", hip_p=16, st=24, ho=28, hf=34, hip_a=-3), **hd("L", hip_a=-6), "roll": 3.0},
    contacts={**ST("FL", "FR", "HL"), "HR": ("hoof", "touch")}, label="отдых на трёх ногах")
add("stand_head_left", "stand", {"n1_y": 28, "n2_y": 26, "h_y": 14, "n1_p": -6, "h_r": -8}, label="голова влево")
add("stand_head_right", "stand", {"n1_y": -28, "n2_y": -26, "h_y": -14, "n1_p": -6, "h_r": 8}, label="голова вправо")
add("stand_head_high", "stand", {"n1_p": 22, "n2_p": 22, "h_p": 24, "t0_p": -40, **both(fr, sh_p=-3)}, label="голова высоко")
add("stand_head_chest", "stand", {"n1_p": -30, "n2_p": -22, "h_p": 26, "h_r": 0}, label="голова у груди")
add("sniff_floor", "stand", {"n1_p": -95, "n2_p": -6, "h_p": 34, "pitch": -4, **fr("L", sh_p=14), **fr("R", sh_p=-6)}, label="нюхает пол")
add("scratch", "stand", {"n1_y": 42, "n2_y": 40, "h_y": 12, "n1_p": -30, "n2_p": -8, "h_p": 5,
                         **hd("L", hip_p=62, hip_a=14, st=68, ho=88, hf=55), "roll": -2},
    contacts=ST("FL", "FR", "HR"), air_ok=("HL",), label="чешется: голова к боку, нога к голове")
add("look_back_belly", "stand", {"n1_y": 50, "n2_y": 48, "h_y": 34, "n1_p": -22, "n2_p": -6, "h_p": 10, "h_r": -10, "roll": -3}, label="оглядывается на живот")
add("shake_head", "stand", {"n1_p": 10, "n2_p": 24, "h_p": 32, "h_r": 26, "n1_y": 14, "h_y": -22}, label="трясёт головой")
add("tail_swish", "stand", {"t0_p": -48, "t0_y": 42, "t1_y": 34, "t1_p": -16, "t2_y": 28, "t2_p": -10, "n1_y": 8, "n2_y": 10, "h_y": 10}, label="машет хвостом")
add("sleep_standing", "stand", {"n1_p": -52, "n2_p": -16, "h_p": 4, "h_r": 6, "pitch": -2, "roll": 3,
                                **hd("R", hip_p=14, st=22, ho=26, hf=36, hip_a=-3), **hd("L", hip_a=-6)},
    contacts={**ST("FL", "FR", "HL"), "HR": ("hoof", "touch")}, label="спит стоя")

# ═════════════ ЕСТ / ПЬЁТ ═════════════
add("eat_floor", "eat", {"n1_p": -95, "n2_p": 0, "h_p": 36, "pitch": -4, **fr("L", sh_p=22, el=2), **fr("R", sh_p=-4)}, label="ест с пола")
add("eat_feeder", "eat", {"n1_p": -38, "n2_p": -8, "h_p": 24, "pitch": 1, "t0_y": 6}, label="ест из кормушки")
add("drink", "eat", {"n1_p": -78, "n2_p": -10, "h_p": 24, "pitch": -2, **fr("L", sh_p=10), **fr("R", sh_p=-8), "t0_y": -8}, label="пьёт")

# ═════════════ СТОИТ / ЕСТ: добавлено в v0.10 (разнообразие стоячих поз, без лёжа) ═════════════
add("look_over_shoulder", "stand", {"n1_y": 50, "n2_y": 46, "h_y": 28, "n1_p": 8, "n2_p": 6, "h_p": 10, "roll": -2}, label="оглядывается назад через плечо")
add("doze_head_low", "stand", {**hd("L", hip_p=16, st=24, ho=28, hf=34, hip_a=-3), **hd("R", hip_a=-6), "roll": -3, "n1_p": -60, "n2_p": -14, "h_p": 0},
    contacts={**ST("FL", "FR", "HR"), "HL": ("hoof", "touch")}, label="дремлет: задняя нога на зацепе, голова низко")
add("stand_wide_front", "stand", {**fr("L", sh_a=8, sh_p=6), **fr("R", sh_a=8, sh_p=-4), "n1_p": -14, "n2_p": -4}, label="передние ноги широко")
add("stand_nose_forward", "stand", {"n1_p": -6, "n2_p": -16, "h_p": 34, **fr("L", sh_p=6), "pitch": -1}, label="тянет нос вперёд (к стене / двери)")
add("stand_alert_tail_up", "stand", {"n1_p": 22, "n2_p": 20, "h_p": 26, "n1_y": -20, "n2_y": -18, "h_y": -14, "t0_p": -50}, label="насторожилась, хвост поднят")
add("groom_foreleg", "stand", {"n1_p": -70, "n2_p": -20, "h_p": 10, "n1_y": 30, "n2_y": 26, "h_y": 20, **fr("L", sh_p=8)}, label="чешет зубами переднюю ногу")
add("eat_hay_net", "eat", {"n1_p": -4, "n2_p": 4, "h_p": 30, "n1_y": 14, "n2_y": 12, "h_y": 8}, label="ест из сенной сетки")
add("eat_corner_feeder", "eat", {"n1_p": -40, "n2_p": -10, "h_p": 22, "n1_y": -26, "n2_y": -22, "h_y": -10, **fr("R", sh_p=10)}, label="ест из угловой кормушки")

# ═════════════ ЛЁЖА ═════════════
# Sternal recumbency (v0.10): a real horse never lies symmetric "frog-style". The body leans ~12 deg onto one hip (roll), both
# hind legs fold to the same, upper side: the upper hind leg lies along the belly with its hoof near the elbow, the lower one is folded
# under the belly. Forelegs fold under the chest with the carpi flexed. Mirroring (sampler) gives the other hip.
SIT_F = {**both(fr, sh_p=-15, sh_a=8, el=88, ca=125, fe=55)}
SIT_H = {**hd("L", hip_p=62, hip_a=16, st=100, ho=112, hf=10), **hd("R", hip_p=50, hip_a=-15, st=100, ho=112, hf=30)}
SR = 12.0                                                    # lean onto the right hip (+roll lifts the left side)
add("lie_chest_head_up", "lie", {**SIT_F, **SIT_H, "roll": SR, "n1_p": 4, "n2_p": 4, "t0_p": -4}, mode="body", label="на груди, голова поднята")
add("lie_chest_head_down", "lie", {**SIT_F, **SIT_H, "roll": SR, "n1_p": -48, "n2_p": -10, "h_p": 12}, mode="body", label="на груди, голова опущена")
add("lie_chest_legs_tucked", "lie", {**SIT_F, **SIT_H, "roll": SR, "n1_p": -10, "n2_p": -4, "h_p": 4, "n1_y": 10}, mode="body", label="на груди, ноги поджаты")
add("lie_chest_legs_stretched", "lie", {**both(fr, sh_p=70, sh_a=6, el=-4, ca=0, fe=14), **SIT_H, "roll": SR - 4, "n1_p": 0, "n2_p": 0, "h_p": 0},
    mode="body", air_ok=("FL", "FR"), label="на груди, ноги вытянуты")
# Lateral recumbency (v0.10): flat on the right side, the legs relaxed and slightly flexed, the lower legs on the ground, the upper legs
# resting just above them (roll < 90 tips the back up a little so the hooves come down to the floor), the head flat on the ground.
SIDE_L = {**fr("R", sh_p=8, sh_a=4, el=22, ca=26, fe=12), **fr("L", sh_p=24, sh_a=-15, el=40, ca=55, fe=20),
          **hd("R", hip_p=0, hip_a=4, st=22, ho=26, hf=12), **hd("L", hip_p=18, hip_a=-15, st=45, ho=52, hf=18)}
add("lie_side_flat", "lie", {**SIDE_L, "roll": 82, "n1_y": -34, "n2_y": -22, "h_y": -8, "n1_p": -8, "t0_p": 0},
    mode="body", air_ok=LEGS, label="на боку, плоско")
add("lie_side_head_up", "lie", {**SIDE_L, **fr("R", sh_p=8, sh_a=2, el=22, ca=26, fe=12), **hd("R", hip_p=0, hip_a=2, st=22, ho=26, hf=12),
                                "roll": 74, "n1_y": 12, "n2_y": 14, "n1_p": 6, "n2_p": 4}, mode="body", air_ok=LEGS, label="на боку, голова поднята")
add("sleep_lying", "lie", {**SIT_F, **SIT_H, "roll": SR, "n1_p": -70, "n2_p": -12, "h_p": 16, "n1_y": 12}, mode="body", label="спит лёжа, морда на подстилке")

# ═════════════ ПЕРЕХОДЫ И ДВИЖЕНИЯ ═════════════
SW_F = dict(sh_p=34, el=58, ca=70, fe=28); SW_H = dict(hip_p=30, st=44, ho=52, hf=22)
add("walk_1", "trans", {**hd("L", **SW_H), **fr("L", sh_p=14), **fr("R", sh_p=-12), **hd("R", hip_p=-12), "n1_p": -4, "h_r": 3},
    contacts=ST("FL", "FR", "HR"), air_ok=("HL",), static=False, com_tol=0.10, label="шаг, фаза 1")
add("walk_2", "trans", {**fr("L", **SW_F), **hd("L", hip_p=14, st=4), **hd("R", hip_p=-18), **fr("R", sh_p=-10), "n1_p": 0},
    contacts=ST("FR", "HL", "HR"), air_ok=("FL",), static=False, com_tol=0.10, label="шаг, фаза 2")
add("walk_3", "trans", {**hd("R", **SW_H), **fr("L", sh_p=12), **hd("L", hip_p=-12), **fr("R", sh_p=12), "n1_p": -6, "roll": 2},
    contacts=ST("FL", "FR", "HL"), air_ok=("HR",), static=False, com_tol=0.10, label="шаг, фаза 3")
add("walk_4", "trans", {**fr("R", **SW_F), **hd("R", hip_p=14, st=4), **hd("L", hip_p=-18), **fr("L", sh_p=-10), "n1_p": 0},
    contacts=ST("FL", "HL", "HR"), air_ok=("FR",), static=False, com_tol=0.10, label="шаг, фаза 4")
add("turn_1", "trans", {"n1_y": 30, "n2_y": 26, "h_y": 12, **fr("L", sh_a=26, sh_p=22, el=34, ca=40, fe=12), **hd("R", hip_a=-8), "roll": -2},
    contacts=ST("FR", "HL", "HR"), air_ok=("FL",), static=False, com_tol=0.10, label="разворот, фаза 1")
add("turn_2", "trans", {"n1_y": 34, "n2_y": 30, "h_y": 14, **fr("L", sh_a=22, sh_p=10), **fr("R", sh_a=-6, sh_p=28, el=44, ca=50, fe=14),
                        **hd("R", hip_p=-10, hip_a=12), "roll": -3},
    contacts=ST("FL", "HL", "HR"), air_ok=("FR",), static=False, com_tol=0.10, label="разворот, фаза 2")
add("back_1", "trans", {**fr("L", sh_p=-18, el=22, ca=40, fe=20), "n1_p": 6, "h_p": 8, "t0_p": -20},
    contacts=ST("FR", "HL", "HR"), air_ok=("FL",), static=False, com_tol=0.10, label="пятится, фаза 1")
add("back_2", "trans", {**hd("R", hip_p=-24, st=20, ho=26, hf=14), **fr("R", sh_p=10), "n1_p": 6, "h_p": 8, "t0_p": -20},
    contacts=ST("FL", "FR", "HL"), air_ok=("HR",), static=False, com_tol=0.10, label="пятится, фаза 2")
add("paw", "trans", {**fr("R", sh_p=44, el=70, ca=100, fe=20), "n1_p": -46, "n2_p": -10, "h_p": 12, "pitch": -2},
    contacts=ST("FL", "HL", "HR"), air_ok=("FR",), static=False, com_tol=0.10, label="копает передней ногой")
add("kick", "trans", {**hd("L", hip_p=-55, st=-8, ho=-2, hf=-6), "pitch": -14, "n1_p": -18, "n2_p": -6, "t0_p": -60, **both(fr, sh_p=6)},
    contacts=ST("FL", "FR", "HR"), air_ok=("HL",), static=False, com_tol=0.12, label="лягается задней")
add("rear", "trans", {"pitch": 52, **both(fr, sh_p=48, el=84, ca=112, fe=40), **both(hd, hip_p=-48, st=14, ho=20, hf=10),
                      "n1_p": 12, "n2_p": 22, "h_p": 12, "t0_p": -70},
    contacts=ST("HL", "HR"), air_ok=("FL", "FR"), static=False, com_tol=0.15, label="поднимается на дыбы")
add("lie_down_1", "trans", {"pitch": -22, **both(hd, hip_p=22), **both(fr, sh_p=20, el=10, ca=150, fe=90), "n1_p": -35, "n2_p": -6, "h_p": 22},
    contacts={"FL": ("carpus", "stance"), "FR": ("carpus", "stance"), **ST("HL", "HR")}, air_ok=("FL", "FR"), static=False, com_tol=0.12, label="ложится, фаза 1")
add("lie_down_2", "trans", {"pitch": -14, **both(fr, sh_p=24, el=14, ca=150, fe=90), **both(hd, hip_p=26, st=52, ho=58, hf=10), "n1_p": -30, "n2_p": -6, "h_p": 18},
    contacts={"FL": ("carpus", "stance"), "FR": ("carpus", "stance"), **ST("HL", "HR")}, air_ok=("FL", "FR"), static=False, com_tol=0.12, label="ложится, фаза 2")
add("lie_down_3", "trans", {"pitch": -6, **SIT_F, **SIT_H, "roll": SR / 2, "n1_p": -20, "n2_p": -4}, mode="body", label="ложится, фаза 3")
add("roll_1", "trans", {**both(fr, sh_p=64, sh_a=12, el=70, ca=90, fe=30), **both(hd, hip_p=26, hip_a=12, st=40, ho=46, hf=20), "roll": 10, "n1_y": -20, "n2_y": -16, "h_y": -6}, mode="body", air_ok=LEGS, label="катается, фаза 1")
add("roll_2", "trans", {**both(fr, sh_p=18, el=40, ca=50, fe=20), **both(hd, hip_p=22, st=36, ho=40, hf=18), "roll": 130, "n1_y": -22, "n2_y": -14},
    mode="body", air_ok=LEGS, label="катается, фаза 2")
add("roll_back", "trans", {**both(fr, sh_p=28, sh_a=12, el=60, ca=80, fe=30), **both(hd, hip_p=30, hip_a=10, st=50, ho=56, hf=24), "roll": 180, "n1_y": 8, "n2_y": 6},
    mode="body", air_ok=LEGS, label="катается, на спине")
add("roll_3", "trans", {**SIDE_L, "roll": -120, "n1_y": 24, "n2_y": 18}, mode="body", air_ok=LEGS, label="катается, фаза 4")
add("get_up_1", "trans", {**both(fr, sh_p=70, sh_a=6, el=-4, ca=0, fe=14), **hd("L", hip_p=40, hip_a=24, st=66, ho=74, hf=26), **hd("R", hip_p=34, hip_a=20, st=60, ho=68, hf=24),
                          "pitch": 8, "roll": 6, "n1_p": 8, "n2_p": 6, "h_p": 6},
    mode="body", label="встаёт, фаза 1")
add("get_up_2", "trans", {"pitch": 16, **both(fr, sh_p=62, el=-6, ca=0, fe=20), **both(hd, hip_p=2, st=44, ho=50, hf=10), "n1_p": 12, "n2_p": 8, "h_p": 8},
    contacts=ST("FL", "FR", "HL", "HR"), static=False, com_tol=0.15, label="встаёт, фаза 2")
add("get_up_3", "trans", {"pitch": 6, **both(fr, sh_p=24, el=-2, ca=0, fe=6), **both(hd, hip_p=14, st=26, ho=30, hf=6), "n1_p": 4, "n2_p": 4},
    contacts=ST("FL", "FR", "HL", "HR"), static=False, com_tol=0.15, label="встаёт, фаза 3")

# ═════════════ НЕСТАБИЛЬНОСТЬ / ДИСКОМФОРТ (класс unstable, Martin-Cirera 2024) ═════════════
# Group "unstable" is not in sampler.DIST, so the unplanned sampler never draws these; make_plan 0.9 asks for them by name (behaviour quotas).
# A single still of weight shifting looks much like resting: the per-frame behaviour label says what the pose was built as.
add("point_front", "unstable", {**fr("L", sh_p=20, el=-2, ca=0, fe=-8), **both(hd, hip_p=6), "pitch": 1.0, "n1_p": -8},
    contacts={**ST("FR", "HL", "HR"), "FL": ("hoof", "touch")}, label="выставляет переднюю ногу вперёд (pointing)")
add("rocked_back", "unstable", {**both(fr, sh_p=18, el=-4, ca=0, fe=-10), **both(hd, hip_p=14, st=10, ho=12), "pitch": 2.5, "n1_p": -12, "n2_p": -4},
    label="передние ноги вперёд, вес назад на задние")
add("shift_hind", "unstable", {**hd("L", hip_p=14, st=22, ho=26, hf=30, hip_a=-3), **hd("R", hip_a=-5), **fr("R", sh_p=8), "roll": -3.0, "n1_p": -12},
    contacts={**ST("FL", "FR", "HR"), "HL": ("hoof", "touch")}, label="переносит вес между задними ногами")
add("step_in_place", "unstable", {**fr("R", sh_p=10, el=24, ca=34, fe=14), **hd("L", hip_p=4), "n1_p": -6},
    contacts=ST("FL", "HL", "HR"), air_ok=("FR",), static=False, com_tol=0.10, label="переступает на месте")
add("camped_under", "unstable", {**both(hd, hip_p=11, st=6, ho=8), **both(fr, sh_p=-2), "pitch": -1.0, "n1_p": -18, "n2_p": -6},
    label="задние ноги подведены под корпус")
add("look_flank_shift", "unstable", {"n1_y": 46, "n2_y": 44, "h_y": 28, "n1_p": -20, "n2_p": -6, "h_p": 8, "roll": -2,
                                     **hd("R", hip_p=14, st=20, ho=24, hf=30, hip_a=-3)},
    contacts={**ST("FL", "FR", "HL"), "HR": ("hoof", "touch")}, label="смотрит на бок и переносит вес")

# ═════════════ ПО РЕАЛЬНЫМ КАДРАМ (только режим --natural) ═════════════
# Не входят в ORDER, поэтому обычная выборка поз и доли датасета не меняются; берутся только по имени (base=...).
def real(name, group, dofs, label):
    POSES[name] = (dict(dofs), Meta(name, group, "feet", ALL4, (), True, 0.05)); POSES[name][1].label = label


real("graze_stride", "eat", {"n1_p": -95, "n2_p": -4, "h_p": 34, "pitch": -4, **fr("L", sh_p=24, el=2), **fr("R", sh_p=-10), **hd("L", hip_p=-8), **hd("R", hip_p=8)}, "ест с пола, ноги вразножку")
real("head_low", "stand", {"n1_p": -48, "n2_p": -14, "h_p": -8, **hd("L", hip_p=-5)}, "голова опущена")
real("stride_stand", "stand", {**fr("L", sh_p=16), **fr("R", sh_p=-9), **hd("L", hip_p=-10), **hd("R", hip_p=9), "n1_p": -8, "n1_y": 10, "h_y": 8}, "стоит, ноги вразножку")
real("over_front", "stand", {"n1_p": -18, "n2_p": -6, "h_p": 12}, "тянет голову через переднюю стенку")
real("over_front_turn", "stand", {"n1_p": -14, "n2_p": 0, "h_p": 14, "n1_y": 18, "n2_y": 16, "h_y": 14}, "смотрит в проход")
# v0.10: the poses taken from real frames also join the general sampler (more variety in standing / grazing)
for _n in ("graze_stride", "head_low", "stride_stand", "over_front", "over_front_turn"): ORDER.append(_n)

# соседи для интерполяции (рёбра графа переходов); внутри группы соседями считаются все позы группы
CHAINS = [["stand_straight", "sniff_floor", "lie_down_1", "lie_down_2", "lie_down_3", "lie_chest_legs_tucked"],
          ["lie_chest_legs_tucked", "lie_chest_legs_stretched", "get_up_1", "get_up_2", "get_up_3", "stand_straight"],
          ["lie_chest_legs_tucked", "roll_1", "lie_side_flat", "roll_2", "roll_back", "roll_3", "lie_side_flat"],
          ["walk_1", "walk_2", "walk_3", "walk_4", "walk_1"], ["stand_straight", "walk_1"], ["stand_straight", "turn_1", "turn_2"],
          ["stand_straight", "back_1", "back_2"], ["stand_straight", "paw"], ["stand_straight", "kick"], ["stand_straight", "rear"]]


def mirror(dofs, meta):
    """Зеркальная поза (левая <-> правая сторона)."""
    sw = lambda s: s.replace("L.", "R.", 1) if s[:2] in ("FL", "HL") else s.replace("R.", "L.", 1) if s[:2] in ("FR", "HR") else s
    flip = ("n1_y", "n2_y", "h_y", "h_r", "t0_y", "t1_y", "t2_y", "roll")
    d = {(sw(k) if "." in k else k): (-v if k in flip else v) for k, v in dofs.items()}
    swl = lambda l: l[0] + ("R" if l[1] == "L" else "L")
    m = Meta(meta.name, meta.group, meta.mode, {swl(l): c for l, c in meta.contacts.items()}, [swl(l) for l in meta.air_ok], meta.static, meta.com_tol, meta.balance)
    m.label = meta.label
    return d, m
