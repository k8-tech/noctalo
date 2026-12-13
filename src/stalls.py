"""Stall presets for the NOCTALO-22 generator (0.7): 25 scene templates in which the horse stands.
Switched on in gen.py with `--features all,stalls` (share of preset scenes in the dataset: `--stall-share`, forced preset: `--stall-preset N|all`).
A preset is a declarative dict (PRESETS); every number written as a tuple (lo, hi) is drawn at random for each frame, a list is a random choice,
W([...]) a weighted choice. So the same preset gives different sizes, colours, wear, heights, bar pitch, objects. Everything is procedural, no
downloaded files. The old scene builder (square stall, variety.populate) is untouched and stays the default.
Footprint: rectangle, rectangle with a cut (chamfered) corner, with a niche (feeder alcove) or with a skewed side wall; every edge is a wall of its
own kind (solid, wooden lower part + grille, welded mesh, tarpaulin, rails, nothing), the door edge has an opening with a door leaf.
Coordinates: stall centre at the origin, the aisle side (door) at -y, polygon counter-clockwise (inward normal = left of the direction)."""
import os, math, random
import numpy as np
import bpy, bmesh
from mathutils import Vector
import nocta_synth as ns, variety as vr
from variety import Mat, nd, noise, voronoi, smooth, mixc, math_, jitter, rgb, world_coords, dirt, simple, cyl, _obj

# ---------------------------------------------------------------- declarative helpers
class W(list):
    """Weighted choice: W([(item, weight), ...])."""

def rv(x, rng):
    """Resolve a preset value: (lo, hi) of two numbers -> uniform; list -> choice; W -> weighted choice; dict -> resolved recursively."""
    if isinstance(x, W): return rv(rng.choices([a for a, _ in x], weights=[w for _, w in x])[0], rng)
    if isinstance(x, tuple) and len(x) == 2 and all(isinstance(a, (int, float)) for a in x): return round(rng.uniform(*x), 3)
    if isinstance(x, list): return rv(rng.choice(x), rng)
    if isinstance(x, dict): return {k: rv(v, rng) for k, v in x.items()}
    return x

def S(style, top="H"): return dict(kind="solid", style=style, top=top)
def G(style, h1, top, pitch=(0.07, 0.10), r=(0.009, 0.014)): return dict(kind="lowgrille", style=style, h1=h1, top=top, pitch=pitch, r=r)
def MESH(top, pitch=(0.05, 0.07), kick=(0.3, 0.8), style="planks"): return dict(kind="mesh", style=style, top=top, pitch=pitch, kick=kick)
def TARP(top): return dict(kind="tarp", style="tarp", top=top)
def LOWTARP(h1, top, style="metal"): return dict(kind="lowtarp", style=style, h1=h1, top=top)
def RAILS(top, n=(2, 3)): return dict(kind="rails", top=top, n=n)
NOWALL = dict(kind="none", top=0.0)

PLANKS = ["planks", "planks_weathered", "painted_boards"]
HARD = ["concrete", "brick", "plaster"]
FLOOR_BED = W([("shavings", 3), ("shavings_hay", 2), ("sawdust", 1.2), ("straw", 1), ("pellets", 1.5), ("rubber_mats", 0.8), ("straw_shavings", 1), ("hay_straw", 0.7)])

PRESETS = {
 # ---- ordinary box in a stable with an aisle
 1: dict(name="aisle_box_bars", group="aisle", sx=(3.2, 3.8), sy=(3.2, 3.8), H=(3.0, 3.8), nb="LR", ceil="flat",
         front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), side=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), back=S(HARD + PLANKS),
         door=dict(kind="swing", leaf="grille", w=(1.1, 1.4)), floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 2: dict(name="aisle_box_solid_planks", group="aisle", sx=(3.0, 3.6), sy=(3.2, 4.0), H=(2.8, 3.6), nb="LR", ceil="flat",
         front=S(PLANKS, (2.1, 2.4)), side=S(PLANKS, (2.1, 2.4)), back=S(PLANKS),
         door=dict(kind="swing", leaf="solid", w=(1.1, 1.3)), floor=W([("sawdust", 2), ("straw", 2), ("shavings", 2), ("pellets", 1)]), lamps="bulb", cams=(0, 1)),
 3: dict(name="aisle_box_beams_concrete", group="aisle", sx=(3.4, 4.2), sy=(3.4, 4.4), H=(3.2, 4.0), nb="LR", ceil="beams",
         front=G("concrete", (1.2, 1.6), (2.2, 2.4), (0.08, 0.11)), side=G("concrete", (1.2, 1.6), (2.2, 2.4), (0.08, 0.11)), back=S(["concrete", "brick"]),
         door=dict(kind="slide", leaf="grille", w=(1.2, 1.5)), floor=FLOOR_BED, lamps="industrial", cams=(0, 2)),
 4: dict(name="aisle_box_metal_panels", group="aisle", sx=(3.0, 3.6), sy=(3.0, 3.8), H=(2.8, 3.6), nb="LR", ceil="metal",
         front=G("metal", (1.1, 1.4), (2.1, 2.3), (0.07, 0.10)), side=S("metal", (2.0, 2.4)), back=S(["metal", "concrete"]),
         door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=W([("rubber_mats", 3), ("shavings", 1)]), lamps="tube", cams=(0, 1)),
 5: dict(name="aisle_box_welded_mesh", group="aisle", sx=(3.2, 4.0), sy=(3.2, 4.0), H=(3.0, 3.8), nb="LR", ceil="beams",
         front=MESH((2.0, 2.3)), side=MESH((2.0, 2.4)), back=S(HARD + PLANKS),
         door=dict(kind="swing", leaf="mesh", w=(1.1, 1.3)), floor=W([("pellets", 3), ("shavings", 1), ("rubber_mats", 1)]), lamps="industrial", cams=(0, 1)),
 6: dict(name="aisle_box_brick_sliding", group="aisle", sx=(3.2, 4.0), sy=(3.4, 4.2), H=(3.0, 3.8), nb="L", ceil="flat",
         front=S("brick", (2.1, 2.3)), side=S(["brick", "plaster"], (2.0, 2.3)), back=S(["brick", "plaster"]),
         door=dict(kind="slide", leaf="solid", w=(1.2, 1.5), open=(0.0, 0.45)), floor=W([("straw", 3), ("straw_shavings", 2), ("hay_straw", 1)]), lamps="bulb", cams=(0, 1)),
 7: dict(name="aisle_box_low_rail_wide_bars", group="aisle", sx=(3.2, 4.0), sy=(3.2, 4.0), H=(3.0, 3.8), nb="LR", ceil=["flat", "beams"],
         front=G(PLANKS, (0.7, 0.95), (2.0, 2.3), (0.12, 0.16), (0.014, 0.02)), side=G(PLANKS, (0.7, 0.95), (2.0, 2.3), (0.12, 0.16), (0.014, 0.02)),
         back=S(PLANKS + HARD), door=dict(kind="swing", leaf="grille", w=(1.1, 1.4)), floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 # ---- door with open top (Dutch door)
 8: dict(name="dutch_door_open_top", group="dutch", sx=(3.0, 3.8), sy=(3.2, 4.0), H=(3.0, 3.8), nb="LR", ceil="flat",
         front=S(PLANKS, (2.2, 2.4)), side=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), back=S(PLANKS + HARD),
         door=dict(kind="swing", leaf="dutch", w=(1.1, 1.4), hl=(1.1, 1.4)), floor=FLOOR_BED, lamps="bulb", cams=(0, 1)),
 9: dict(name="dutch_door_window_out", group="dutch", sx=(3.2, 4.0), sy=(3.4, 4.2), H=(3.0, 3.8), nb="LR", ceil=["flat", "beams"],
         front=S(PLANKS, (2.2, 2.4)), side=S(PLANKS, (2.1, 2.4)), back=S(HARD, "H"),
         door=dict(kind="swing", leaf="dutch", w=(1.1, 1.4), hl=(1.1, 1.4), open_leaf=0.6), window=dict(role="back", w=(1.0, 1.6), h=(0.8, 1.2), sill=(1.4, 2.0), bars=0.7),
         floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 # ---- double (wide) stall; the size range is the one given in the task (up to 4.5 x 5 m)
 10: dict(name="double_wide_bars", group="double", sx=(4.2, 4.5), sy=(4.4, 5.0), H=(3.2, 4.0), nb="LR", ceil="beams",
          front=G(PLANKS, (1.1, 1.4), (2.1, 2.3)), side=G(PLANKS, (1.1, 1.4), (2.1, 2.3)), back=S(HARD + PLANKS),
          door=dict(kind="slide", leaf="grille", w=(2.0, 2.4)), floor=FLOOR_BED, lamps="industrial", cams=(1, 2)),
 11: dict(name="double_brick_sliding", group="double", sx=(4.2, 4.5), sy=(4.4, 5.0), H=(3.2, 4.0), nb="R", ceil="metal",
          front=S("brick", (2.2, 2.5)), side=S(["brick", "concrete"], (2.2, 2.5)), back=S(HARD),
          door=dict(kind="slide", leaf="solid", w=(2.0, 2.4), open=(0.0, 0.5)), floor=W([("hay_straw", 2), ("straw_shavings", 2), ("straw", 1)]), lamps="industrial", cams=(1, 2)),
 # ---- stall with a paddock (open exit to the outside)
 12: dict(name="paddock_exit_back", group="paddock", sx=(3.4, 4.2), sy=(3.4, 4.4), H=(3.0, 3.6), nb="LR", ceil="flat", outdoor=["grass", "dirt", "gravel"],
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), side=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), back=S(PLANKS + HARD),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), exit=dict(role="back", w=(1.8, 2.8), top=(2.2, 2.6), leaf="none"), fence=True,
          floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 13: dict(name="paddock_exit_gate", group="paddock", sx=(3.6, 4.5), sy=(3.4, 4.6), H=(2.8, 3.4), nb="", ceil="flat", outdoor=["grass", "dirt", "gravel"],
          front=S(PLANKS, "H"), side=S(PLANKS, "H"), back=S(PLANKS, "H"),
          door=dict(kind="swing", leaf="solid", w=(1.1, 1.3)), exit=dict(role="right", w=(1.8, 2.6), top=(2.2, 2.5), leaf="gate"), fence=True,
          floor=FLOOR_BED, lamps="bulb", cams=(0, 1, 2), shell="lean"),
 # ---- summer shelter (roof on posts)
 14: dict(name="summer_shelter_open_front", group="shelter", sx=(3.5, 4.5), sy=(3.0, 4.2), H=(2.5, 3.2), nb="", ceil="roof", outdoor=["dirt", "gravel", "grass"], shell="open",
          front=NOWALL, side=S(PLANKS, (1.2, 1.7)), back=S(PLANKS, (1.9, 2.5)), door=None,
          floor=W([("straw", 3), ("hay_straw", 1), ("shavings", 2)]), lamps="bulb", cams=(0, 1, 2)),
 15: dict(name="summer_shelter_rails", group="shelter", sx=(3.4, 4.5), sy=(3.4, 4.5), H=(2.6, 3.4), nb="", ceil="roof", outdoor=["dirt", "gravel", "grass"], shell="open",
          front=RAILS((1.2, 1.5), (2, 4)), side=RAILS((1.2, 1.5), (2, 4)), back=S(PLANKS, (1.9, 2.5)), door=dict(kind="swing", leaf="rails", w=(1.2, 1.6)),
          floor=W([("straw", 3), ("dirt", 2), ("sawdust", 1)]), lamps="bulb", cams=(0, 1, 2)),
 # ---- portable stable (metal frame and tarpaulin)
 16: dict(name="portable_tarp_walls", group="portable", sx=(3.0, 3.8), sy=(3.0, 4.2), H=(2.5, 2.9), nb="", ceil="tarp", outdoor=["grass", "dirt", "gravel"], shell="open",
          front=G("metal", (0.9, 1.1), (1.9, 2.1), (0.07, 0.10)), side=TARP((2.0, 2.4)), back=TARP((2.0, 2.4)),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=W([("rubber_mats", 3), ("straw", 2), ("shavings", 1)]), lamps="bulb", cams=(0, 1, 2)),
 17: dict(name="portable_metal_and_tarp", group="portable", sx=(3.0, 3.8), sy=(3.0, 4.2), H=(2.6, 3.0), nb="", ceil="tarp", outdoor=["grass", "dirt", "gravel"], shell="open",
          front=LOWTARP((1.1, 1.4), (2.1, 2.4)), side=LOWTARP((1.1, 1.4), (2.1, 2.4)), back=LOWTARP((1.1, 1.4), (2.1, 2.4)),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=W([("rubber_mats", 3), ("shavings", 1), ("straw", 1)]), lamps="bulb", cams=(0, 1, 2)),
 # ---- stall with a window to the outside
 18: dict(name="window_out_barred", group="window", sx=(3.2, 3.8), sy=(3.2, 4.0), H=(3.0, 3.8), nb="LR", ceil="flat",
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), side=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), back=S(["brick", "plaster", "concrete"], "H"),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), window=dict(role="back", w=(0.9, 1.4), h=(0.7, 1.1), sill=(1.5, 2.0), bars=1.0),
          floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 19: dict(name="window_out_large", group="window", sx=(3.6, 4.4), sy=(3.4, 4.4), H=(3.2, 4.0), nb="L", ceil="beams",
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), side=G("concrete", (1.2, 1.6), (2.2, 2.4)), back=S(["concrete", "brick"], "H"),
          door=dict(kind="slide", leaf="grille", w=(1.2, 1.5)), window=dict(role="back", w=(1.6, 2.2), h=(1.0, 1.4), sill=(1.0, 1.6), bars=0.3),
          floor=FLOOR_BED, lamps="industrial", cams=(0, 1)),
 # ---- corner stall (end of a row)
 20: dict(name="corner_end_stall", group="corner", sx=(3.2, 4.0), sy=(3.2, 4.0), H=(3.0, 3.8), nb="L", ceil="flat",
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), left=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), right=S(["brick", "concrete", "plaster"], "H"), back=S(["brick", "concrete", "plaster"], "H"),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), window=dict(role="right", w=(0.9, 1.5), h=(0.7, 1.1), sill=(1.4, 2.0), bars=0.7),
          floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 21: dict(name="corner_cut_chamfer", group="corner", sx=(3.4, 4.2), sy=(3.4, 4.4), H=(3.0, 3.8), nb="L", ceil="flat", shape=dict(kind="chamfer", c=(0.6, 1.1)),
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), left=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), right=S(HARD, "H"), back=S(HARD, "H"), cut=S(["concrete", "brick"], "H"),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=FLOOR_BED, lamps="tube", cams=(0, 1)),
 # ---- irregular footprints
 22: dict(name="feeder_niche", group="irregular", sx=(3.2, 4.0), sy=(3.2, 4.0), H=(3.0, 3.8), nb="LR", ceil="flat", shape=dict(kind="niche", w=(0.8, 1.2), d=(0.4, 0.7), u=(-0.25, 0.25)),
          front=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), side=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), back=S(PLANKS + HARD, "H"),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=FLOOR_BED, lamps="bulb", cams=(0, 1)),
 23: dict(name="skewed_side_wall", group="irregular", sx=(3.4, 4.4), sy=(3.4, 4.6), H=(2.8, 3.6), nb="L", ceil="flat", shape=dict(kind="skew", off=(0.4, 0.9)),
          front=S(PLANKS, (2.1, 2.4)), left=G(PLANKS, (1.0, 1.4), (2.1, 2.3)), right=S(PLANKS, (2.1, 2.4)), back=S(PLANKS, "H"),
          door=dict(kind="swing", leaf="solid", w=(1.1, 1.3)), floor=FLOOR_BED, lamps="bulb", cams=(0, 1)),
 # ---- materials and wear
 24: dict(name="concrete_rubber_metal_roof", group="materials", sx=(3.0, 4.0), sy=(3.2, 4.2), H=(2.8, 3.6), nb="LR", ceil="metal", dirty=(0.1, 0.5),
          front=G("concrete", (1.2, 1.5), (2.1, 2.3)), side=S("concrete", (2.1, 2.4)), back=S("concrete", "H"),
          door=dict(kind="swing", leaf="grille", w=(1.1, 1.3)), floor=W([("rubber_mats", 1)]), thick_bed=(0.0, 0.015), lamps="tube", cams=(1, 2)),
 25: dict(name="old_barn_worn_mixed", group="materials", sx=(3.4, 4.5), sy=(3.4, 4.8), H=(3.2, 4.0), nb="LR", ceil="beams", dirty=(0.7, 1.0),
          front=G(["planks_weathered", "wood_and_plaster"], (0.9, 1.5), (2.0, 2.3), (0.08, 0.13), (0.01, 0.02)), side=G(["planks_weathered", "wood_and_plaster"], (0.9, 1.5), (2.0, 2.3), (0.08, 0.13), (0.01, 0.02)),
          back=S(["planks_weathered", "wood_and_plaster", "brick"], "H"), door=dict(kind="swing", leaf=["solid", "grille"], w=(1.1, 1.4)),
          floor=W([("straw_shavings", 2), ("hay_straw", 2), ("straw", 1)]), thick_bed=(0.03, 0.06), manure=(3, 6), lamps="bulb", cams=(0, 2)),
}
N_PRESETS = len(PRESETS)
THICK = {"brick": 0.2, "concrete": 0.15, "plaster": 0.12, "wood_and_plaster": 0.1, "metal": 0.04}

# ---------------------------------------------------------------- extra materials (the old FLOORS dict is left as it is)
def floor_pellets(M, co, rng):
    """Wood pellets: tiny dark cylinders; lighter, swollen and fluffy where it is wet."""
    nt = M.nt; base = jitter(rng, rng.choice([(0.36, 0.26, 0.15), (0.44, 0.32, 0.19), (0.30, 0.22, 0.13)]), .08)
    d = voronoi(nt, co, rng.uniform(70, 110), "F1", "Distance"); pel = math_(nt, 'SUBTRACT', 1.0, smooth(nt, d, 0.2, 0.5))
    col = mixc(nt, pel, (0.05, 0.04, 0.03), jitter(rng, base, .12, 1.0))
    fluff = smooth(nt, noise(nt, co, rng.uniform(2, 4), 3, 0.5, 0.3), 0.5, 0.7)
    col = mixc(nt, math_(nt, 'MULTIPLY', fluff, 0.6), col, (0.6, 0.48, 0.32))
    return col, pel, 0.85, 0.9

def floor_dirt(M, co, rng):
    nt = M.nt; a = jitter(rng, rng.choice([(0.26, 0.19, 0.12), (0.34, 0.26, 0.17), (0.2, 0.15, 0.1)]), .08)
    n1 = noise(nt, co, rng.uniform(1.5, 3), 4, 0.6, 0.4); n2 = noise(nt, co, rng.uniform(30, 60), 3, 0.7)
    col = mixc(nt, math_(nt, 'MULTIPLY', n1, 0.8), jitter(rng, a, .1, 0.7), jitter(rng, a, .1, 1.3)); col = mixc(nt, math_(nt, 'MULTIPLY', n2, 0.3), col, (0.1, 0.08, 0.05), 'MULTIPLY')
    return col, n2, 0.95, 0.7

def floor_gravel(M, co, rng):
    nt = M.nt; g = rng.uniform(0.3, 0.5); st = voronoi(nt, co, rng.uniform(25, 45), "F1", "Distance")
    cell = math_(nt, 'SUBTRACT', 1.0, smooth(nt, st, 0.1, 0.55)); n1 = noise(nt, co, 60, 2, 0.6)
    col = mixc(nt, n1, jitter(rng, (g, g * .97, g * .9), .15, 0.8), jitter(rng, (g, g * .97, g * .9), .15, 1.3)); col = mixc(nt, math_(nt, 'MULTIPLY', cell, 0.5), (0.05, 0.05, 0.05), col)
    return col, cell, 0.9, 1.0

def floor_grass(M, co, rng):
    nt = M.nt; gr = jitter(rng, rng.choice([(0.12, 0.25, 0.06), (0.2, 0.3, 0.08), (0.28, 0.3, 0.1)]), .1)
    n1 = noise(nt, co, rng.uniform(2, 4), 4, 0.6, 0.4); blade = noise(nt, co, 120, 2, 0.7)
    col = mixc(nt, math_(nt, 'MULTIPLY', n1, 0.9), jitter(rng, gr, .1, 0.6), jitter(rng, gr, .1, 1.3)); col = mixc(nt, smooth(nt, noise(nt, co, 1.2, 2, 0.5, 0.3), 0.5, 0.75), col, (0.35, 0.27, 0.14))
    col = mixc(nt, math_(nt, 'MULTIPLY', blade, 0.3), col, (0.05, 0.08, 0.02), 'MULTIPLY')
    return col, blade, 0.95, 0.8

ALL_FLOORS = dict(vr.FLOORS, pellets=floor_pellets, dirt=floor_dirt, gravel=floor_gravel, grass=floor_grass)

def floor_mat(style, rng, dirty):
    M = Mat("floor_" + style); co = world_coords(M.nt, "floor", rng); col, bump, rough, bs = ALL_FLOORS[style](M, co, rng); M.base_rough = rough
    col = dirt(M, col, co, rng, "floor", dirty)
    if vr.REAL_SCENE(): col = vr.muted(M.nt, col, rng, 0.55, 0.85)
    return M.finish(col, rough=M.rough, bump=bump, bump_strength=bs, spec=0.2)

def tarp_material(rng, dirty):
    """Tarpaulin / canvas: weave bump, broad creases, dirt near the ground, a tinted base colour."""
    M = Mat("tarp"); nt = M.nt; co = world_coords(nt, "wallx", rng)
    base = jitter(rng, rng.choice([(0.07, 0.2, 0.1), (0.05, 0.14, 0.38), (0.55, 0.5, 0.36), (0.62, 0.62, 0.6), (0.12, 0.16, 0.1), (0.5, 0.12, 0.05)]), .1)
    fold = noise(nt, co, rng.uniform(2, 4), 3, 0.6, 0.5); weave = noise(nt, co, 220, 1, 0.5)
    col = mixc(nt, math_(nt, 'MULTIPLY', fold, 0.5), jitter(rng, base, .1, 0.8), jitter(rng, base, .1, 1.15))
    col = dirt(M, col, co, rng, "wall", dirty)
    return M.finish(col, rough=0.75, bump=math_(nt, 'ADD', math_(nt, 'MULTIPLY', weave, 0.4), math_(nt, 'MULTIPLY', fold, 0.6)), bump_strength=0.35)

def wmat(style, axis, rng, dirty):
    return tarp_material(rng, dirty) if style == "tarp" else vr.wall_material("w_" + style, style, axis, rng, dirty)

# ---------------------------------------------------------------- geometry helpers
def seg_geom(a, b):
    d = Vector((b[0] - a[0], b[1] - a[1])); L = d.length; t = d / L
    return L, t, Vector((-t.y, t.x)), math.atan2(t.y, t.x)

def wbox(a, b, s0, s1, z0, z1, thick, m, off=0.0, name="wall"):
    """Box along the edge a->b between positions s0..s1 and heights z0..z1; off shifts it along the inward normal (negative: outside)."""
    L, t, n, ang = seg_geom(a, b); c = Vector(a) + t * ((s0 + s1) / 2) + n * off
    o = ns.box(name, (max(s1 - s0, 1e-3), thick, max(z1 - z0, 1e-3)), (c.x, c.y, (z0 + z1) / 2), m); o.rotation_euler = (0, 0, ang); return o

def slabs(L, top, holes):
    """Rectangles (s0, s1, z0, z1) that cover [0, L] x [0, top] except the holes [(s0, s1, z0, z1)]."""
    cuts = sorted({0.0, L} | {min(max(h[0], 0), L) for h in holes} | {min(max(h[1], 0), L) for h in holes}); out = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1e-3: continue
        mid = (a + b) / 2; hs = [h for h in holes if h[0] <= mid <= h[1]]
        if not hs: out.append((a, b, 0.0, top)); continue
        h = hs[0]
        if h[2] > 0.01: out.append((a, b, 0.0, min(h[2], top)))
        if h[3] < top - 0.01: out.append((a, b, h[3], top))
    return out

def bars(a, b, s0, s1, z0, z1, m, pitch, r, rails=(0.0, 1.0), name="bars", rail_w=0.04):
    """Vertical bars between s0 and s1 along any edge direction (array modifier), plus horizontal rails at fractions of the height."""
    if s1 - s0 < 0.05 or z1 - z0 < 0.05: return
    L, t, n, ang = seg_geom(a, b); cnt = max(2, int((s1 - s0) / pitch)); step = (s1 - s0) / cnt; h = z1 - z0
    me = bpy.data.meshes.new("bar"); bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r, radius2=r, depth=h); bm.to_mesh(me); bm.free()
    o = ns.link(bpy.data.objects.new(name, me)); o.data.materials.append(m)
    p0 = Vector(a) + t * (s0 + step / 2); o.location = (p0.x, p0.y, z0 + h / 2)
    ar = o.modifiers.new("arr", 'ARRAY'); ar.count = cnt; ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (t.x * step, t.y * step, 0)
    for f in rails: wbox(a, b, s0, s1, z0 + min(max(f, 0.015 / h), 1 - 0.015 / h) * h - 0.0175, z0 + min(max(f, 0.015 / h), 1 - 0.015 / h) * h + 0.0175, rail_w, m, name="rail")

def mesh_panel(a, b, s0, s1, z0, z1, m, pitch, r):
    """Welded wire mesh: vertical and horizontal thin rods (two array modifiers) in a rail frame."""
    if s1 - s0 < 0.05 or z1 - z0 < 0.05: return
    bars(a, b, s0, s1, z0, z1, m, pitch, r, rails=(0.0, 1.0), name="mesh_v", rail_w=0.035)
    L, t, n, ang = seg_geom(a, b); cnt = max(2, int((z1 - z0) / pitch)); step = (z1 - z0) / cnt
    o = wbox(a, b, s0, s1, z0 + step / 2 - r, z0 + step / 2 + r, 2 * r, m, off=0.004, name="mesh_h")
    ar = o.modifiers.new("arr", 'ARRAY'); ar.count = cnt; ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (0, 0, step)

def post(x, y, z0, z1, m, w=0.1, round_=False):
    if round_: return cyl("post", w / 2, w / 2, z1 - z0, m, (x, y, (z0 + z1) / 2), seg=10)
    return ns.box("post", (w, w, z1 - z0), (x, y, (z0 + z1) / 2), m)

def metal_mat(rng, rough=0.4): return simple("metal", rng.choice([(0.55, 0.57, 0.6), (0.62, 0.64, 0.66), (0.03, 0.03, 0.035), (0.08, 0.16, 0.1), (0.7, 0.7, 0.68)]), rough, 0.9)

# ---------------------------------------------------------------- the stall object
class Stall:
    """A built preset: footprint, edges, heights, camera rules, fit test, zone polygon, fittings. Fields are what gen.py needs."""
    def __init__(self): self.info = {}

    # ---- footprint
    def edge_pt(self, i, along, off=0.0):
        e = self.edges[i]; L, t, n, ang = seg_geom(e["a"], e["b"]); p = Vector(e["a"]) + t * along + n * off; return (p.x, p.y), (n.x, n.y), ang
    def fits(self, xy, margin=0.22):
        """True if all (x, y) points (horse body and hair) are inside the core polygon with the given margin."""
        if xy is None: return True
        d = np.min([(xy - np.array(a)) @ np.array(n) for a, n in self.core_edges], axis=0); return bool(d.min() >= margin)
    def spot(self, rng, avoid, margin, r, tries=40):
        for _ in range(tries):
            p = (rng.uniform(self.cx - self.hx + margin, self.cx + self.hx - margin), rng.uniform(self.cy - self.hy + margin, self.cy + self.hy - margin))
            if self.fits(np.array([p]), margin) and all(math.hypot(p[0] - ax, p[1] - ay) > ar + r for ax, ay, ar in avoid): return p
        return None
    def limits(self, m):
        """Horse centre range like the old square stall: (lim_x, lim_y) around the core centre."""
        return max(0.1, self.hx - m - 0.3), max(0.1, self.hy - m - 0.3)

    # ---- zone (drawn "by the floor and the walls", spec section 4)
    def zone_polygon(self, cam):
        pts = []
        for z in (0.0, self.zone_h):
            for e in self.edges:
                for k in range(13):
                    f = k / 12; uv = ns.project(cam, (e["a"][0] + (e["b"][0] - e["a"][0]) * f, e["a"][1] + (e["b"][1] - e["a"][1]) * f, z))
                    if uv: pts.append((min(max(uv[0], 0), ns.W - 1), min(max(uv[1], 0), ns.H - 1)))
        pts = sorted(set(pts)); cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo = []
        for p in pts:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
            lo.append(p)
        up = []
        for p in reversed(pts):
            while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
            up.append(p)
        return lo[:-1] + up[:-1]

    # ---- camera by the rules of spec section 7 (above the centre / in a corner / on a side wall; height, tilt), limited by this ceiling
    def cctv_pose(self, rng, spec):
        """CCTV profile (camera fixed to the building, not aimed at the horse): in a corner or above a wall (front / side / back), 2.5-3.5 m high
        (under the ceiling), looking down into the stall at a floor point drawn around the stall centre; slight roll. The horse is placed
        independently, so it can be small, at the far wall or at the edge of the frame. Fills spec (mount, wall, height, aim, roll)."""
        U = rng.uniform; cx, cy, hx, hy = self.cx, self.cy, self.hx, self.hy; zmax = self.H - self.cam_clear
        if spec.get("ring_az") is not None: return self.ring_pose(rng, spec)
        z = min(U(*spec.get("height_range", (2.5, 3.5))), zmax); mount = spec.get("cctv_mount") or rng.choices(["corner", "wall"], [0.45, 0.55])[0]
        e = U(0.05, 0.25)                                         # inset from the wall line (outside the wall the camera could see the back of a solid wall)
        if mount == "corner":
            vx, vy = rng.choice(self.corners); sx_, sy_ = (1 if vx > cx else -1), (1 if vy > cy else -1); p = (vx - sx_ * e, vy - sy_ * e, z); wall = "corner"
        else:
            wall = spec.get("cctv_wall") or rng.choices(["front", "side", "back"], [0.4, 0.35, 0.25])[0]; t = U(-0.7, 0.7)
            if wall == "front": p = (cx + t * hx, cy - hy + e, z)
            elif wall == "back": p = (cx + t * hx, cy + hy - e, z)
            else: sd = rng.choice((-1, 1)); p = (cx + sd * (hx - e), cy + t * hy, z)
        # aim: a floor point around the stall centre, pushed towards (u < 0) or away from (u > 0) the camera; never the horse.
        # Real reference (real/images day_stable1): camera above the near wall, near wall at the bottom edge, far wall in the upper third.
        u = U(-0.15, 0.45); ox, oy = U(-0.3, 0.3) * hx, U(-0.3, 0.3) * hy
        tg = (cx + ox + (cx - p[0]) * u, cy + oy + (cy - p[1]) * u, U(0.0, 0.6)); roll = rng.gauss(0, 2.0)
        spec.update(mount=mount if mount == "corner" else "wall", cctv_wall=wall, height=round(z, 2), aim=[round(x, 2) for x in tg], roll=round(roll, 2), aim_u=round(u, 2))
        return p, tg, roll

    def ring_pose(self, rng, spec):
        """v0.11m: camera on a ring around the box. spec["ring_az"] = azimuth (degrees, from the box centre) of the mount; the mount sits on
        the wall line in that direction (walls and corners alike), inset 8-20 cm, 2.4-3.5 m high (under the ceiling), pitched down at the box
        centre (a floor point 0.2-0.6 m high) with a small random yaw / pitch jitter (spec["ring_jit"] = (yaw, pitch) maximum, degrees)."""
        U = rng.uniform; cx, cy = self.cx, self.cy; zmax = self.H - self.cam_clear
        a = math.radians(spec["ring_az"]); d = (math.cos(a), math.sin(a)); tmin = None
        for e in self.edges:                                       # first wall crossed by the ray from the centre
            ax_, ay_ = e["a"]; bx_, by_ = e["b"]; ex, ey = bx_ - ax_, by_ - ay_; den = d[0] * ey - d[1] * ex
            if abs(den) < 1e-9: continue
            t = ((ax_ - cx) * ey - (ay_ - cy) * ex) / den; u = ((ax_ - cx) * d[1] - (ay_ - cy) * d[0]) / den
            if t > 0 and -1e-6 <= u <= 1 + 1e-6 and (tmin is None or t < tmin): tmin = t
        tmin = tmin or min(self.hx, self.hy); inset = U(0.08, 0.2)
        z = min(U(*spec.get("height_range", (2.4, 3.5))), zmax); p = (cx + (tmin - inset) * d[0], cy + (tmin - inset) * d[1], z)
        tg = (cx + U(-0.25, 0.25), cy + U(-0.25, 0.25), U(0.2, 0.6))
        jy, jp = spec.get("ring_jit", (4.0, 3.0)); vx, vy, vz = tg[0] - p[0], tg[1] - p[1], tg[2] - p[2]; L = math.sqrt(vx * vx + vy * vy + vz * vz)
        az = math.atan2(vy, vx) + math.radians(U(-jy, jy)); el = math.atan2(vz, math.hypot(vx, vy)) + math.radians(U(-jp, jp))
        tg = (p[0] + L * math.cos(el) * math.cos(az), p[1] + L * math.cos(el) * math.sin(az), p[2] + L * math.sin(el)); roll = rng.gauss(0, 1.5)
        spec.update(mount="ring", cctv_wall="ring", height=round(z, 2), aim=[round(x, 2) for x in tg], roll=round(roll, 2), cam_xyz=[round(x, 3) for x in p],
                    pitch_deg=round(math.degrees(el), 1), wall_dist=round(tmin, 2))
        return p, tg, roll

    def zone_mask_rays(self, cam, step=4, margin=-0.12, dilate=7):
        """v0.11m zone mask by ray casting (replaces the clamped convex hull of zone_polygon, which cut frame corners and parts of the box
        under the barrel lens): a pixel is in the zone if its viewing ray passes through the stall volume (core polygon grown by -margin,
        floor to zone_h). Exact for the cctv lens model; other lenses fall back to zone_polygon. Returns a uint8 HxW array (0 / 255)."""
        cd = cam.data
        if cam.get("lens_model") != "cctv":
            from PIL import Image as _I, ImageDraw as _D
            m = _I.new("L", (ns.W, ns.H), 0); _D.Draw(m).polygon(self.zone_polygon(cam), fill=255); return np.asarray(m).copy()
        cc = cam["cctv"]; c1, c2, c3, c4 = cc["coeffs"]; sw = cd.sensor_width; sh = sw * ns.H / ns.W
        xs = np.arange(0, ns.W, step) + step / 2; ys = np.arange(0, ns.H, step) + step / 2; px, py = np.meshgrid(xs, ys)
        mx = (px / ns.W - 0.5) * sw; my = (0.5 - py / ns.H) * sh; r = np.hypot(mx, my); phi = np.arctan2(my, mx)
        th = c1 * r + c2 * r ** 2 + c3 * r ** 3 + c4 * r ** 4; ok = r <= cc["r_max"]
        dc = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), -np.cos(th)], -1)
        R = np.array(cam.matrix_world.to_3x3()); dw = dc @ R.T; o = np.array(cam.location)
        dz = dw[..., 2]; down = dz < -1e-4; dzs = np.where(down, dz, -1.0)
        t0 = np.clip((self.zone_h - o[2]) / dzs, 0, None); t1 = (0.0 - o[2]) / dzs; inside = np.zeros(px.shape, bool)
        A = np.array([a for a, n in self.core_edges]); N = np.array([n for a, n in self.core_edges])
        for k in range(25):
            t = t0 + (t1 - t0) * k / 24; x = o[0] + dw[..., 0] * t; y = o[1] + dw[..., 1] * t
            d = np.min((x[..., None] - A[:, 0]) * N[:, 0] + (y[..., None] - A[:, 1]) * N[:, 1], axis=-1)
            inside |= d >= margin
        inside &= ok & down
        import cv2
        m = cv2.resize(inside.astype(np.uint8) * 255, (ns.W, ns.H), interpolation=cv2.INTER_LINEAR); m = (m > 127).astype(np.uint8) * 255
        if dilate: m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
        return m

    def camera(self, sc, rng, spec):
        if spec.get("profile") == "cctv":
            p, tg, roll = self.cctv_pose(rng, spec); return vr.lens_camera(sc, p, tg, spec, roll_deg=roll)
        if spec["mount"] not in self.mounts: spec["mount"] = rng.choice(self.mounts)
        zmax = self.H - self.cam_clear; cx, cy, hx, hy = self.cx, self.cy, self.hx, self.hy; mount = spec["mount"]
        if mount == "center":
            z = min(rng.uniform(2.6, 3.5), zmax); p = (cx + rng.uniform(-.3, .3), cy + rng.uniform(-.3, .3), z)
            tilt = math.radians(rng.uniform(3, 20)); a = rng.uniform(0, 2 * math.pi); dz = z - 0.4
            tg = (p[0] + math.tan(tilt) * dz * math.cos(a), p[1] + math.tan(tilt) * dz * math.sin(a), 0.4)
        elif mount == "corner":
            vx, vy = rng.choice(self.corners); sx_, sy_ = (1 if vx > cx else -1), (1 if vy > cy else -1); z = min(rng.uniform(2.4, 3.2), zmax)
            p = (vx - sx_ * 0.2, vy - sy_ * 0.2, z); tg = (cx - sx_ * rng.uniform(0.0, .45) * hx, cy - sy_ * rng.uniform(0.0, .45) * hy, rng.uniform(0.2, 0.9))
        else:
            side = rng.choice((-1, 1)); z = min(rng.uniform(2.2, 3.5), zmax); tgt = rng.uniform(-.25, .25); h = rng.uniform(0.3, 1.0)
            if rng.random() < 0.5: p = (cx + rng.uniform(-.5, .5) * hx, cy + side * (hy - 0.12), z); tg = (cx + tgt * hx, cy - side * rng.uniform(0, .5) * hy, h)
            else: p = (cx + side * (hx - 0.12), cy + rng.uniform(-.5, .5) * hy, z); tg = (cx - side * rng.uniform(0, .5) * hx, cy + tgt * hy, h)
        if spec["lens"] == "wide": return ns.make_camera(sc, p, tg, model="rectilinear", fov_deg=spec["fov"])
        return ns.make_camera(sc, p, tg, lens_mm=spec["f"], model="equisolid")

    # ---- fittings and loose objects, like variety.populate() but on the walls of this footprint
    def populate(self, sc, rng, avoid):
        d = {}; used = {}
        cand = [i for i, e in enumerate(self.edges) if e["mount"] and e["L"] > 1.0]
        def slot(width):
            for _ in range(20):
                if not cand: return None
                i = rng.choice(cand); L = self.edges[i]["L"]; lo, hi = self.edges[i]["free"]; lo = max(lo, width / 2 + .25); hi = min(hi, L - width / 2 - .25)
                if hi <= lo: continue
                a = rng.uniform(lo, hi)
                if all(abs(a - b) > (width + w2) / 2 + .1 for b, w2 in used.get(i, [])): used.setdefault(i, []).append((a, width)); return i, a
            return None
        def at(i, a, off):
            p, n, ang = self.edge_pt(i, a, off); return p, n, math.atan2(-n[0], n[1])
        if rng.random() < 0.55 and (sl := slot(0.5)):
            p, n, yaw = at(*sl, 0.08); vr.make_waterer((p[0], p[1], rng.uniform(.65, .95)), yaw, rng); d["waterer"] = True
        if rng.random() < (0.25 if vr.REAL_SCENE() else 0.55) and os.environ.get("NOCTA_NATURAL") != "1" and (sl := slot(0.6)):
            p, n, yaw = at(*sl, 0.22); vr.make_net_hay((p[0], p[1], rng.uniform(1.2, 1.7)), rng, n); d["hay_net"] = True
        if rng.random() < 0.35 and (sl := slot(1.2)) and self.edges[sl[0]]["solid"]:
            p, n, yaw = at(*sl, 0.0); vr.make_blanket((p[0], p[1], rng.uniform(1.0, 1.3)), yaw, rng); d["wall_rug"] = True
        if rng.random() < 0.4 and (sl := slot(0.4)) and self.edges[sl[0]]["solid"]:
            p, n, yaw = at(*sl, 0.0); vr.make_halter((p[0], p[1], rng.uniform(1.4, 1.75)), yaw, rng); d["halter"] = True
        if rng.random() < 0.5 and (sl := slot(0.9)):
            p, n, yaw = at(*sl, 0.18); vr.make_bucket("trough", (p[0], p[1], rng.uniform(0.7, 1.0)), rng, wall=(n, p)); d["buckets"] = d.get("buckets", []) + ["trough"]
        if rng.random() < 0.3 and (sl := slot(0.4)):
            p, n, yaw = at(*sl, 0.18); vr.make_bucket("hanging_pail", (p[0], p[1], rng.uniform(0.8, 1.2)), rng); d["buckets"] = d.get("buckets", []) + ["hanging_pail"]
        for kind in ("pail", "tub"):
            if rng.random() < (0.5 if kind == "pail" else 0.35) and (p := self.spot(rng, avoid, 0.4, 0.4)):
                vr.make_bucket(kind, (p[0], p[1], 0.14 if kind == "pail" else 0.09), rng); d["buckets"] = d.get("buckets", []) + [kind]
        if rng.random() < (0.2 if vr.REAL_SCENE() else 0.5) and os.environ.get("NOCTA_NATURAL") != "1" and (p := self.spot(rng, avoid, 0.5, 0.6)): vr.make_hay_pile(p, rng); d["hay_pile"] = True
        mn = self.P0.get("manure"); nm = rng.randint(*mn) if mn else rng.choice([0, 0, 1, 2, 3])
        for _ in range(nm):
            if (p := self.spot(rng, avoid, 0.3, 0.45)): vr.make_manure(p, rng); d["manure"] = d.get("manure", 0) + 1
        if self.niche is not None:                                # feeder trough in the alcove
            c, dd = self.niche; vr.make_bucket("trough", (c[0], c[1] + dd * 0.35, rng.uniform(0.55, 0.75)), rng, wall=((0, -1), (c[0], c[1] + dd)))
            d["niche_trough"] = True
        d["room"] = self.room; return d

    def describe(self):
        return self.info

# ---------------------------------------------------------------- building
def make_polygon(P, hx, hy, rng):
    """Footprint edges [(role, a, b)] counter-clockwise from the door side, core rectangle edges (convex part where the horse stands)."""
    sh = P.get("shape") or dict(kind="rect"); k = sh["kind"]
    A, B, C, D = (-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy); E = []; niche = None
    if k == "chamfer":
        c = min(sh["c"], hx * 0.5, hy * 0.5); E = [("front", A, B), ("right", B, (hx, hy - c)), ("cut", (hx, hy - c), (hx - c, hy)), ("back", (hx - c, hy), D), ("left", D, A)]
    elif k == "skew":
        o = sh["off"]; C2 = (hx - o, hy); E = [("front", A, B), ("right", B, C2), ("back", C2, D), ("left", D, A)]
    elif k == "niche":
        w, d, u = sh["w"], sh["d"], sh["u"] * hx; xa, xb = u + w / 2, u - w / 2
        E = [("front", A, B), ("right", B, C), ("back", C, (xa, hy)), ("niche_r", (xa, hy), (xa, hy + d)), ("niche_b", (xa, hy + d), (xb, hy + d)), ("niche_l", (xb, hy + d), (xb, hy)), ("back", (xb, hy), D), ("left", D, A)]
        niche = ((u, hy), d)
    else: E = [("front", A, B), ("right", B, C), ("back", C, D), ("left", D, A)]
    core = {"chamfer": [A, B, (hx, hy - min(sh.get("c", 0), hx * .5, hy * .5)), (hx - min(sh.get("c", 0), hx * .5, hy * .5), hy), D],
            "skew": [A, B, (hx - sh.get("off", 0), hy), D]}.get(k, [A, B, C, D])
    return E, core, niche

def build(sc, rng, pid, dirty_override=None):
    """Build preset `pid` into the scene `sc` (call after ns.reset()). Returns the Stall; gen.py then makes the camera, adds horses and distractors."""
    if pid == 26:                                              # the box modelled on the real camera frames (natural mode)
        import refstall; return refstall.build(sc, rng)
    P0 = PRESETS[pid]; P = {k: rv(v, rng) for k, v in P0.items() if k not in ("name", "group")}
    st = Stall(); st.P = P; st.P0 = P0; st.pid = pid; st.name = P0["name"]; st.group = P0["group"]
    if vr.REAL_SCENE():                                         # v0.10: the templates are on the small side of real boxes (3.6-4.5 m), which made the
        k = rng.uniform(1.05, 1.3)                              # horse ~1.5x too large in CCTV frames: scale the footprint up, capped at 5.6 m
        P["sx"], P["sy"] = min(P["sx"] * k, 5.6), min(P["sy"] * k, 5.6)
    sx, sy, H = P["sx"], P["sy"], P["H"]; hx, hy = sx / 2, sy / 2; st.hx, st.hy, st.cx, st.cy, st.H = hx, hy, 0.0, 0.0, H
    dirty = P.get("dirty", rng.uniform(0.15, 1.0)); dirty = round(dirty if not isinstance(dirty, tuple) else rng.uniform(*dirty), 2)
    if os.environ.get("NOCTA_NATURAL") == "1": dirty = min(dirty, 0.25)
    shell = P.get("shell", "barn"); nb = P.get("nb", ""); outdoor_floor = P.get("outdoor", "concrete")
    E, core, niche = make_polygon(P, hx, hy, rng); st.niche = niche
    st.core_edges = []                                                                   # inward normals of the core polygon (convex)
    for a, b in zip(core, core[1:] + core[:1]): L, t, n, ang = seg_geom(a, b); st.core_edges.append((a, (n.x, n.y)))
    st.corners = [c for c in core]; st.mounts = ["center", "corner", "wall"]
    base_role = lambda r: "back" if r.startswith("niche") else r
    side_spec = P.get("side")
    specs = {}
    for r in ("front", "back", "left", "right", "cut"):
        sp = P.get(r) or (side_spec if r in ("left", "right") else None) or (P.get("back") if r == "cut" else None)
        specs[r] = dict(sp) if sp else dict(NOWALL)
    if side_spec and "left" not in P: specs["left"] = dict(side_spec)
    if side_spec and "right" not in P: specs["right"] = dict(side_spec)
    def top_of(sp, default):
        t = sp.get("top", default); return H if t == "H" else min(float(t), H)
    # ---- holes: door opening, exit, window
    holes = {}; door = P.get("door"); ex = P.get("exit"); win = P.get("window"); dinfo = None; winfo = None
    def edge_of(role):
        return next(e for e in E if e[0] == role)
    for kind, spec in (("door", door), ("exit", ex)):
        if not spec: continue
        role = spec.get("role", "front"); _, a, b = edge_of(role); L = seg_geom(a, b)[0]; w = min(spec["w"], L - 0.5)
        s0 = L / 2 - w / 2 + (spec.get("along", rng.uniform(-.25, .25)) if kind == "door" else rng.uniform(-.15, .15) * (L - w)); s0 = min(max(s0, 0.2), L - 0.2 - w)
        sp_ = specs[base_role(role)]; h1 = sp_.get("h1", 0.0); top_w = top_of(sp_, 2.3)
        dtop = spec.get("top") or (rng.uniform(2.0, 2.2) if kind == "door" else 2.3); dtop = min(max(dtop, h1 + 0.3), top_w if top_w > 1.5 else dtop, H - 0.1)
        holes.setdefault(role, []).append((s0, s0 + w, 0.0, dtop)); spec["_s"] = (s0, s0 + w, dtop); spec["_role"] = role
    if win:
        role = win["role"]; _, a, b = edge_of(role); L = seg_geom(a, b)[0]; w, h, sill = win["w"], win["h"], win["sill"]
        sp_ = specs[role]; top_w = top_of(sp_, H); sill = min(sill, top_w - h - 0.15); s0 = L / 2 - w / 2 + rng.uniform(-.2, .2) * (L - w); s0 = min(max(s0, 0.3), L - 0.3 - w)
        holes.setdefault(role, []).append((s0, s0 + w, sill, sill + h)); win["_s"] = (s0, s0 + w, sill, sill + h)
    # ---- materials shared by the stall (one style per role, as in a real building)
    axis_of = lambda a, b: "x" if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else "y"
    bm_ = metal_mat(rng); rail_m = bm_; tube = simple("tube", rng.choice([(0.45, 0.47, 0.5), (0.03, 0.03, 0.035), (0.2, 0.3, 0.2)]), 0.45, 0.9)
    wood_frame = simple("frame_wood", rng.choice([(0.25, 0.12, 0.05), (0.45, 0.3, 0.15), (0.05, 0.05, 0.05), (0.15, 0.2, 0.12)]), 0.65)
    st.edges = []; mats = {}
    def mat_for(spec, a, b, key):
        k = (spec.get("style") if isinstance(spec.get("style"), str) else None, axis_of(a, b), key)
        if k not in mats: mats[k] = wmat(spec.get("style", "planks"), k[1], rng, dirty)
        return mats[k]
    # ---- the walls
    for idx, (role, a, b) in enumerate(E):
        br = base_role(role); sp = specs[br]; L, t, n, ang = seg_geom(a, b); kind = sp["kind"]; th = THICK.get(sp.get("style"), 0.06)
        top = top_of(sp, 1.3) if kind != "none" else 0.0; hl = holes.get(role, []); free = (0.0, L)
        if role in ("niche_r", "niche_b", "niche_l"): top = min(top, 2.4)
        m = mat_for(sp, a, b, "main") if kind in ("solid", "lowgrille", "mesh", "lowtarp", "tarp") else None
        sc_ = dict(role=role, a=a, b=b, L=L, kind=kind, mount=kind in ("solid", "lowgrille", "mesh") and not hl and not role.startswith("niche"), solid=kind == "solid" and not hl, free=free, top=top)
        st.edges.append(sc_)
        if kind == "solid" or kind == "tarp":
            for s0, s1, z0, z1 in slabs(L, top, hl): wbox(a, b, s0, s1, z0, z1, 0.02 if kind == "tarp" else th, m, off=-(0.01 if kind == "tarp" else th / 2) + 0.0, name="wall")
            if kind == "tarp":                                                       # tube frame: posts and a top rail
                npost = max(2, int(L / 1.6) + 1)
                for k in range(npost): p = Vector(a) + t * (L * k / (npost - 1)); post(p.x, p.y, 0, top + 0.02, tube, 0.06, True)
                wbox(a, b, 0, L, top - 0.02, top + 0.03, 0.06, tube, name="tube_rail"); wbox(a, b, 0, L, 0.0, 0.05, 0.06, tube, name="tube_base")
        elif kind == "lowgrille" or kind == "lowtarp":
            h1 = sp["h1"]; h1 = min(h1, top - 0.3)
            lo_holes = [(h[0], h[1], 0.0, h[3]) for h in hl]
            for s0, s1, z0, z1 in slabs(L, h1, lo_holes): wbox(a, b, s0, s1, z0, z1, th, m, off=-th / 2, name="wall_low")
            ranges = [(0.0, L)]
            if hl:
                s0, s1, dt = hl[0][0], hl[0][1], hl[0][3]; ranges = [(0.0, s0), (s1, L)]
            if kind == "lowgrille":
                pit, r = sp["pitch"], sp["r"]
                for s0, s1 in ranges: bars(a, b, s0, s1, h1, top, bm_, pit, r, rails=((0.0, 0.5, 1.0) if (top - h1) > 0.9 and rng.random() < 0.4 else (0.0, 1.0)))
                if hl and top - hl[0][3] > 0.1: bars(a, b, hl[0][0], hl[0][1], hl[0][3], top, bm_, sp["pitch"], sp["r"], rails=(0.0, 1.0))
            else:
                tm = tarp_material(rng, dirty)
                for s0, s1 in ranges: wbox(a, b, s0, s1, h1, top, 0.02, tm, off=-0.01, name="tarp")
                if hl and top - hl[0][3] > 0.1: wbox(a, b, hl[0][0], hl[0][1], hl[0][3], top, 0.02, tm, off=-0.01, name="tarp")
                npost = max(2, int(L / 1.6) + 1)
                for k in range(npost): p = Vector(a) + t * (L * k / (npost - 1)); post(p.x, p.y, 0, top + 0.02, tube, 0.06, True)
                wbox(a, b, 0, L, top - 0.02, top + 0.03, 0.06, tube, name="tube_rail")
        elif kind == "mesh":
            kick = min(sp["kick"], top - 0.5); pit = sp["pitch"]; r = rng.uniform(0.0028, 0.0038)
            for s0, s1, z0, z1 in slabs(L, kick, [(h[0], h[1], 0.0, h[3]) for h in hl]): wbox(a, b, s0, s1, z0, z1, th, m, off=-th / 2, name="kick")
            ranges = [(0.0, L)] if not hl else [(0.0, hl[0][0]), (hl[0][1], L)]
            for s0, s1 in ranges: mesh_panel(a, b, s0, s1, kick, top, bm_, pit, r)
            if hl and top - hl[0][3] > 0.1: mesh_panel(a, b, hl[0][0], hl[0][1], hl[0][3], top, bm_, pit, r)
            npost = max(2, int(L / 2.0) + 1)
            for k in range(npost): p = Vector(a) + t * (L * k / (npost - 1)); post(p.x, p.y, 0, top, tube, 0.05)
        elif kind == "rails":
            npost = max(2, int(L / 1.8) + 1); nr = int(sp["n"]); rm = rng.choice([wood_frame, tube])
            for k in range(npost): p = Vector(a) + t * (L * k / (npost - 1)); post(p.x, p.y, 0, top + 0.1, wood_frame, 0.12)
            for k in range(nr):
                z = top * (0.35 + 0.65 * k / max(nr - 1, 1)); ranges = [(0.0, L)] if not hl else [(0.0, hl[0][0]), (hl[0][1], L)]
                for s0, s1 in ranges: wbox(a, b, s0, s1, z - 0.05, z + 0.05, 0.05, rm, name="pole")
        sc_["free"] = (0.0, L) if not hl else ((0.0, hl[0][0]) if hl[0][0] > L - hl[0][1] else (hl[0][1], L))
    # ---- door leaf / exit
    for kind, spec in (("door", door), ("exit", ex)):
        if not spec: continue
        role = spec["_role"]; _, a, b = edge_of(role); s0, s1, dtop = spec["_s"]; build_door(a, b, s0, s1, dtop, spec, kind, rng, dirty, wood_frame, bm_, tube, specs[base_role(role)])
        st.edges[[e[0] for e in E].index(role)]["mount"] = False
    # ---- window frame (and bars) in the wall
    if win:
        role = win["role"]; i = [e[0] for e in E].index(role); _, a, b = E[i]; s0, s1, z0, z1 = win["_s"]; L, t, n, ang = seg_geom(a, b)
        c = Vector(a) + t * ((s0 + s1) / 2); thw = THICK.get(specs[role].get("style"), 0.06)
        vr.window_frame_and_bars(c.x - n.x * thw / 2, c.y - n.y * thw / 2, (z0 + z1) / 2, s1 - s0, z1 - z0, (n.x, n.y), ang, rng)
        if rng.random() < win.get("bars", 0.5): bars(a, b, s0, s1, z0, z1, bm_, 0.1, 0.012, rails=(0.0, 1.0))
        st.room = dict(height=H, ceiling=P["ceil"] is not None, window=dict(wall=role, w=round(s1 - s0, 2), h=round(z1 - z0, 2), sill=round(z0, 2), center=(c.x - n.x * thw / 2, c.y - n.y * thw / 2, (z0 + z1) / 2),
                                                                      normal=(n.x, n.y), yaw=ang))
        winfo = dict(role=role, w=round(s1 - s0, 2), h=round(z1 - z0, 2), sill=round(z0, 2), bars=True)
        st.edges[i]["mount"] = False
    elif ex:
        role = ex["_role"]; _, a, b = edge_of(role); s0, s1, dt = ex["_s"]; L, t, n, ang = seg_geom(a, b); c = Vector(a) + t * ((s0 + s1) / 2)
        st.room = dict(height=H, ceiling=P["ceil"] is not None, window=dict(wall=role, w=round(s1 - s0, 2), h=round(dt, 2), sill=0.0, center=(c.x, c.y, dt / 2), normal=(n.x, n.y), yaw=ang))
    else: st.room = dict(height=H, ceiling=P["ceil"] is not None, window={})
    # ---- floor of the stall (bedding), the ground, the building around
    bed = P.get("thick_bed"); bed = bed if bed is not None else (0.0 if P["floor"] == "rubber_mats" else rng.uniform(0.0, 0.05))
    fstyle = P["floor"]; fdirt = dirty
    natural = os.environ.get("NOCTA_NATURAL") == "1"
    if (natural or vr.REAL_SCENE()) and P["floor"] != "rubber_mats":   # relief bedding (bedding.py) over a plain floor (v0.10: also the CCTV profile)
        import bedding
        kinds = list(bedding.KINDS); bkind = os.environ.get("NOCTA_BEDDING") or rng.choices(kinds, weights=[bedding.KINDS[k] for k in kinds])[0]
        fstyle = "dirt"; bed = 0.0; bedding.build(rng, bkind, hx, hy); st.bedding = bkind
    fm = floor_mat(fstyle, rng, fdirt); bmf = bmesh.new(); vs = [bmf.verts.new((x, y, 0)) for _, (x, y), _ in [(0, e["a"], 0) for e in st.edges]]
    bmf.faces.new(vs); fo = _obj("floor", bmf, fm, (0, 0, bed)); so = fo.modifiers.new("s", 'SOLIDIFY'); so.thickness = 0.1 + bed; so.offset = -1
    ground = floor_mat(outdoor_floor if outdoor_floor != "concrete" else "dirt", rng, 0.5) if outdoor_floor != "concrete" else None
    R = 40.0; ns.box("outdoors", (2 * R, 2 * R, 0.1), (0, 0, -0.11), ground or floor_mat("dirt", rng, 0.5))
    yf = -hy - rv((2.2, 3.2), rng); xl = -3 * hx if "L" in nb else -hx; xr = 3 * hx if "R" in nb else hx; info_shell = None
    if shell == "barn":
        ai = Mat("aisle"); co = world_coords(ai.nt, "floor", rng); col, bump, rough, bs = vr.wall_concrete(ai, co, rng)
        am = ai.finish(dirt(ai, col, co, rng, "floor", 0.5), rough=0.85, bump=bump, bump_strength=bs)
        ns.box("aisle", (xr - xl + 0.4, hy + 0.1 - yf + 0.2, 0.1), ((xl + xr) / 2, (yf + hy) / 2, -0.07), am)
        sst = rng.choice(["concrete", "brick", "plaster", "planks", "painted_boards"]); sm = {a: wmat(sst, a, rng, dirty) for a in "xy"}; T = 0.2
        back_st = specs["back"].get("style") or sst
        if P.get("exit", {}).get("role") != "back":
            bmx = wmat(back_st if back_st in vr.WALLS else sst, "x", rng, dirty)
            if xl < -hx: wbox((xl, hy), (-hx, hy), 0, -hx - xl, 0, H, T, bmx, off=T / 2, name="back_run")
            if xr > hx: wbox((hx, hy), (xr, hy), 0, xr - hx, 0, H, T, bmx, off=T / 2, name="back_run")
        else:
            if xl < -hx: wbox((xl, hy), (-hx, hy), 0, -hx - xl, 0, H, T, sm["x"], off=T / 2, name="back_run")
            if xr > hx: wbox((hx, hy), (xr, hy), 0, xr - hx, 0, H, T, sm["x"], off=T / 2, name="back_run")
        wbox((xl, yf), (xr, yf), 0, xr - xl, 0, H, T, sm["x"], off=-T / 2, name="aisle_far_wall")
        for sgn, xe, has in ((-1, xl, "L" in nb), (1, xr, "R" in nb)):
            y0, y1 = (yf, hy) if has else (yf, -hy)
            wbox((xe, y0), (xe, y1), 0, y1 - y0, 0, H, T, sm["y"], off=0.0, name="end_wall")
        # neighbouring stalls behind the side walls: own bedding, front panel with a door, far wall = the end wall
        for sgn, has in ((-1, "L" in nb), (1, "R" in nb)):
            if not has: continue
            cxn = sgn * 2 * hx; fm2 = floor_mat(rng.choices(list(vr.FLOORS), weights=[vr.FLOOR_W[k] for k in vr.FLOORS])[0], rng, dirty)
            ns.box("nb_floor", (2 * hx, 2 * hy, 0.1), (cxn, 0, -0.05 + 0.003), fm2)
            a, b = ((sgn * hx, -hy), (sgn * 3 * hx, -hy)) if sgn > 0 else ((-3 * hx, -hy), (-hx, -hy)); sp = specs["front"]
            Ln = seg_geom(a, b)[0]; m2 = mat_for(sp, a, b, "nb") if sp["kind"] in ("solid", "lowgrille", "mesh") else None; thn = 0.06
            if sp["kind"] == "lowgrille":
                wbox(a, b, 0, Ln, 0, min(sp["h1"], 1.4), thn, m2, off=-thn / 2, name="nb_front"); bars(a, b, 0, Ln, min(sp["h1"], 1.4), top_of(sp, 2.2), bm_, 0.09, 0.012)
            elif sp["kind"] == "mesh": mesh_panel(a, b, 0, Ln, 0.4, top_of(sp, 2.2), bm_, sp["pitch"], 0.003)
            else: wbox(a, b, 0, Ln, 0, top_of(sp, 2.2), thn, m2 or wmat("planks", "x", rng, dirty), off=-thn / 2, name="nb_front")
        st.neigh = [(sgn * 2 * hx, 0.0) for sgn, has in ((-1, "L" in nb), (1, "R" in nb)) if has]
        shell_info = dict(aisle_w=round(-hy - yf, 2), shell_style=sst, width=round(xr - xl, 1))
        roofx = (xl, xr); roofy = (yf, hy + 0.1)
        for k in range(rng.choice([0, 1, 1, 2, 3])):                                       # aisle: bales, barrel, buckets, a wheelbarrow-sized box
            px, py = rng.uniform(xl + .6, xr - .6), rng.uniform(yf + 0.5, yf + 1.1)
            if rng.random() < 0.6: ns.box("bale", (0.9, 0.45, 0.35), (px, py, 0.18), vr.hay_material(rng)).rotation_euler = (0, 0, rng.uniform(0, 3.14))
            else: cyl("barrel", 0.28, 0.28, 0.85, simple("barrel_m", rng.choice([(0.05, 0.1, 0.4), (0.1, 0.25, 0.1), (0.3, 0.3, 0.3)]), 0.5, 0.5), (px, py, 0.42))
    else:
        st.neigh = []; shell_info = dict(shell=shell); roofx = (-hx - 0.6, hx + 0.6); roofy = (-hy - rv((0.4, 1.4), rng), hy + 0.5)
        if shell == "lean": roofx = (-hx - 0.1, hx + 1.0); roofy = (-hy - 0.3, hy + 0.1)
        if shell == "open" or P["ceil"] == "tarp":
            for (px, py) in ((roofx[0] + 0.1, roofy[0] + 0.1), (roofx[1] - 0.1, roofy[0] + 0.1), (roofx[0] + 0.1, roofy[1] - 0.1), (roofx[1] - 0.1, roofy[1] - 0.1)): post(px, py, 0, H, tube if P["ceil"] == "tarp" else wood_frame, 0.07 if P["ceil"] == "tarp" else 0.15, P["ceil"] == "tarp")
    if P.get("fence"):                                                                  # paddock fence beyond the exit
        role = (P.get("exit") or {}).get("role", "back"); fw = rng.uniform(3.5, 6.0); fm_ = rng.choice([wood_frame, tube])
        ctr = {"back": (0, hy + fw), "right": (hx + fw, 0), "left": (-hx - fw, 0)}[role]; alongx = role == "back"
        for k in range(-4, 5):
            px, py = (ctr[0] + k * 2.0, ctr[1]) if alongx else (ctr[0], ctr[1] + k * 2.0); post(px, py, 0, 1.35, wood_frame, 0.12)
        for z in (0.5, 0.9, 1.3): ns.box("fence_rail", (18.0, 0.07, 0.1) if alongx else (0.07, 18.0, 0.1), (ctr[0], ctr[1], z), fm_)
    # ---- ceiling and fixtures
    build_ceiling(P["ceil"], roofx if shell != "barn" or True else None, roofy, H, rng, dirty, st, tube, wood_frame)
    st.cam_clear = 0.3 if P["ceil"] == "beams" else 0.15
    # ---- bookkeeping for gen.py and the meta file
    st.zone_h = float(min(max(min([e["top"] for e in st.edges if e["kind"] != "none"] or [1.3]), 1.3), 2.2))
    st.sx, st.sy = round(sx, 2), round(sy, 2); st.mounts = P.get("mounts", st.mounts)
    st.n_cams = rng.randint(P0["cams"][0], P0["cams"][-1]) if P0.get("cams") and P["ceil"] in ("flat", "beams", "metal") else 0
    st.size = max(sx, sy)
    for _ in range(st.n_cams):                                                          # dummy surveillance cameras on the ceiling / posts
        px, py = rng.uniform(roofx[0] + .4, roofx[1] - .4), rng.uniform(roofy[0] + .4, roofy[1] - .4); z = H - 0.08
        ns.box("cam_body", (0.11, 0.06, 0.06), (px, py, z), simple("camb", (0.85, 0.85, 0.85), 0.4)); cyl("cam_lens", 0.025, 0.025, 0.04, simple("caml", (0.02, 0.02, 0.03), 0.2), (px, py + 0.04, z), (math.pi / 2, 0, 0), seg=10)
    st.info = dict(preset=pid, name=st.name, group=st.group, sx=st.sx, sy=st.sy, H=round(H, 2), shape=(P.get("shape") or dict(kind="rect"))["kind"], zone_h=round(st.zone_h, 2),
                   walls={e["role"]: dict(kind=e["kind"], top=round(e["top"], 2)) for e in st.edges}, wall_styles={r: specs[r].get("style") for r in specs if specs[r]["kind"] != "none"},
                   door=None if not door else dict(kind=door["kind"], leaf=door["leaf"], w=round(door["_s"][1] - door["_s"][0], 2), side=door["_role"]),
                   exit=None if not ex else dict(role=ex["_role"], leaf=ex["leaf"]), window=winfo, ceiling=P["ceil"], floor=fstyle, bedding_cm=round(bed * 100, 1), dirt=dirty,
                   outdoors=outdoor_floor, neighbours=len(st.neigh), lamps=P.get("lamps"), dummy_cams=st.n_cams, mounts=st.mounts, **shell_info)
    return st

def build_door(a, b, s0, s1, dtop, spec, kind, rng, dirty, frame_m, bm_, tube, wall_spec):
    """Door leaf in the opening s0..s1 of edge a->b. leaf: solid, grille (solid lower part + bars), dutch (lower leaf only, upper opening, upper leaf
    swung open), mesh, rails, gate (exit with a barred gate), none (exit: posts only). kind swing (in the wall plane) or slide (hung outside the wall)."""
    L, t, n, ang = seg_geom(a, b); wd = s1 - s0; leaf = spec["leaf"]; slide = spec.get("kind") == "slide"; off = -0.09 if slide else -0.02
    wood = wmat(rng.choice(PLANKS), "x" if abs(t.x) > abs(t.y) else "y", rng, rng.uniform(0.2, 0.7)); th = 0.045
    for sx_ in (s0, s1): wbox(a, b, sx_ - 0.04, sx_ + 0.04, 0.0, dtop + 0.03, 0.09, frame_m, off=-0.01, name="door_post")
    wbox(a, b, s0 - 0.04, s1 + 0.04, dtop, dtop + 0.07, 0.09, frame_m, off=-0.01, name="door_top")
    if leaf == "none": return
    hl = min(spec.get("hl", rng.uniform(1.2, 1.5)), dtop - 0.3); sl = (s0 + 0.04, s1 - 0.04)
    if slide:
        fr = spec.get("open", 0.0); shift = fr * wd; sl = (s0 - 0.05 + shift, s1 + 0.05 + shift)
        wbox(a, b, s0 - 0.1, s1 + wd + 0.1, dtop + 0.1, dtop + 0.15, 0.05, bm_, off=-0.13, name="door_rail")
        for q in (0.15, 0.85): wbox(a, b, sl[0] + (sl[1] - sl[0]) * q - 0.04, sl[0] + (sl[1] - sl[0]) * q + 0.04, dtop + 0.02, dtop + 0.1, 0.05, tube, off=-0.11, name="door_roller")
    if leaf in ("solid",): wbox(a, b, sl[0], sl[1], 0.04, dtop, th, wood, off=off, name="door_leaf")
    elif leaf == "grille":
        wbox(a, b, sl[0], sl[1], 0.04, hl, th, wood, off=off, name="door_leaf_low")
        wbox(a, b, sl[0], sl[1], hl, hl + 0.06, 0.06, frame_m, off=off, name="door_mid"); bars(a, b, sl[0], sl[1], hl + 0.06, dtop, bm_, 0.09, 0.011, rails=(1.0,))
        wbox(a, b, sl[0], sl[1], hl + 0.06, hl + 0.09, 0.05, bm_, off=off - 0.0, name="door_bar_rail")
    elif leaf == "dutch":
        wbox(a, b, sl[0], sl[1], 0.04, hl, th, wood, off=off, name="door_leaf_low"); wbox(a, b, sl[0], sl[1], hl, hl + 0.06, 0.07, frame_m, off=off, name="door_ledge")
        up = wbox(a, b, s0 + 0.04, s0 + 0.04 + 0.55 * wd, hl + 0.1, dtop - 0.03, th, wood, off=0.0, name="door_leaf_up")      # upper leaf: folded back on the wall or swung open outwards
        if spec.get("open_leaf", 0.0) > 0:
            c = Vector(a) + t * (s0 + 0.04); up.rotation_euler = (0, 0, ang + math.pi / 2); up.location = (c.x - n.x * 0.28, c.y - n.y * 0.28, (hl + 0.1 + dtop - 0.03) / 2)
    elif leaf == "mesh":
        mesh_panel(a, b, sl[0], sl[1], 0.3, dtop, bm_, 0.06, 0.003); wbox(a, b, sl[0], sl[1], 0.04, 0.3, th, wood, off=off, name="door_kick")
    elif leaf == "rails":
        for z in (0.5, 0.9, 1.3): wbox(a, b, sl[0], sl[1], z - 0.05, z + 0.05, 0.05, tube, off=off, name="gate_pole")
    elif leaf == "gate":
        bars(a, b, sl[0], sl[1], 0.1, 1.25, bm_, 0.12, 0.014, rails=(0.0, 0.5, 1.0), name="gate");
    if leaf in ("solid", "grille", "dutch"):
        wbox(a, b, sl[1] - 0.2, sl[1] - 0.15, 0.9, 1.12, 0.05, bm_, off=off + 0.04, name="door_handle")

def build_ceiling(kind, rx, ry, H, rng, dirty, st, tube, wood_frame):
    """Ceiling or roof over the rectangle rx x ry at height H (bottom). beams: open rafters under a deck; flat: plaster or boards; metal: profiled sheet
    on purlins; roof: sloped corrugated sheet on posts (summer shelter); tarp: sagging cloth roof (portable stable). Lamps and the fixtures sit on it."""
    cx, cy = (rx[0] + rx[1]) / 2, (ry[0] + ry[1]) / 2; Lx, Ly = rx[1] - rx[0], ry[1] - ry[0]
    if kind is None: return
    if kind == "flat":
        m = wmat(rng.choice(["plaster", "planks_weathered", "plywood"]), "x", rng, dirty); ns.box("ceiling", (Lx, Ly, 0.12), (cx, cy, H + 0.06), m)
    elif kind == "beams":
        deck = wmat(rng.choice(["planks_weathered", "planks", "plywood"]), "x", rng, dirty); ns.box("deck", (Lx, Ly, 0.1), (cx, cy, H + 0.05 + 0.2), deck)
        bm = simple("beam", rng.choice([(0.25, 0.14, 0.07), (0.35, 0.22, 0.12), (0.18, 0.1, 0.05)]), 0.8); sp = rng.uniform(0.8, 1.4); k = int(Lx / sp)
        o = ns.box("beam", (0.12, Ly, 0.22), (rx[0] + sp / 2, cy, H + 0.1), bm); ar = o.modifiers.new("arr", 'ARRAY'); ar.count = max(k, 1); ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (sp, 0, 0)
        ns.box("ridge", (Lx, 0.15, 0.25), (cx, cy, H + 0.1), bm)
    elif kind == "metal":
        m = wmat("metal", "x", rng, dirty); ns.box("ceiling_metal", (Lx, Ly, 0.03), (cx, cy, H + 0.015), m); pm = simple("purlin", (0.35, 0.35, 0.38), 0.5, 0.8)
        o = ns.box("rib", (0.04, Ly, 0.035), (rx[0] + 0.1, cy, H - 0.012), pm); ar = o.modifiers.new("arr", 'ARRAY'); ar.count = max(int(Lx / 0.15), 1); ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (0.15, 0, 0)
        o = ns.box("purlin", (Lx, 0.08, 0.1), (cx, ry[0] + 0.5, H - 0.07), pm); ar = o.modifiers.new("arr", 'ARRAY'); ar.count = max(int(Ly / 1.5), 1); ar.use_relative_offset = False; ar.use_constant_offset = True; ar.constant_offset_displace = (0, 1.5, 0)
    elif kind == "roof":
        m = wmat("metal", "x", rng, dirty); tilt = math.radians(rng.uniform(6, 14)); Lr = (Ly + 0.3) / math.cos(tilt)
        o = ns.box("roof", (Lx + 0.3, Lr, 0.04), (cx, cy, H + 0.02 + Lr / 2 * math.sin(tilt)), m); o.rotation_euler = (tilt, 0, 0)
    elif kind == "tarp":
        tm = tarp_material(rng, dirty); tilt = math.radians(rng.uniform(4, 14)); Lr = (Ly + 0.4) / math.cos(tilt)
        o = ns.box("tarp_roof", (Lx + 0.4, Lr, 0.015), (cx, cy, H + 0.03 + Lr / 2 * math.sin(tilt)), tm); o.rotation_euler = (tilt, 0, 0)
        for k in range(3): wbox((rx[0], ry[0] + (k + .5) * Ly / 3), (rx[1], ry[0] + (k + .5) * Ly / 3), 0, Lx, H - 0.02, H + 0.02, 0.05, tube, name="roof_tube")
    lamps = st.P.get("lamps")
    if lamps and kind in ("flat", "beams", "metal", "roof", "tarp"):
        zl = H - (0.25 if kind == "beams" else 0.06)
        for k in range(rng.choice([1, 2, 2, 3])):
            px, py = rng.uniform(rx[0] + .6, rx[1] - .6) if kind != "beams" else cx + rng.uniform(-1.5, 1.5), rng.uniform(ry[0] + .6, ry[1] - .6)
            if lamps == "tube": o = ns.box("lamp_tube", (1.2, 0.08, 0.05), (px, py, zl), simple("tube_l", (0.95, 0.97, 1.0), 0.3, 0, 1.0)); o.rotation_euler = (0, 0, rng.choice([0, math.pi / 2]))
            elif lamps == "bulb": ns.sphere("lamp_bulb", 0.05, (px, py, zl - 0.05), simple("bulb_l", (1.0, 0.85, 0.6), 0.3, 0, 1.0)); cyl("lamp_cage", 0.07, 0.07, 0.14, simple("cage", (0.3, 0.3, 0.3), 0.5, 0.8), (px, py, zl - 0.05), seg=8, caps=False)
            else: cyl("lamp_shade", 0.06, 0.22, 0.14, simple("shade", (0.3, 0.35, 0.3), 0.5, 0.7), (px, py, zl - 0.07), seg=16); ns.sphere("lamp_b", 0.04, (px, py, zl - 0.12), simple("ind_l", (1, 1, 0.9), 0.3, 0, 1.0))
