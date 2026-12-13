"""Test series (stage 3): 5 series x 20 frames at 5 fps, each = one scene, one camera, one horse, frames in a row like from a video.
segments = [(clip, from, to, frames)]: the clip of nocta_synth.CLIPS between the fractions `from` and `to` of its length is spread over `frames` frames
(clips that are shorter than the series are slowed down a little, e.g. walk 1.7 s over 14 frames). Consecutive segments join smoothly (get_up starts
from the chest pose, lie_down ends on the chest, eat / head_shake start and end standing)."""
FPS = 5; NFRAMES = 20
SERIES = [
    dict(id=1, stall=1,  light="day_overcast",    coat="bay",            mount="wall",   lens="wide",    aspect="4:3",  segments=[("eat", 0, 1, 14), ("head_shake", 0, 1, 6)], edge=False,
         what="standing, eats from the floor, then shakes its head"),
    dict(id=2, stall=8,  light="night_ir_medium", coat="black",          mount="corner", lens="fisheye", aspect="4:3",  segments=[("lie_down", 0, 1, 14), ("lying_sternal", 0, 0.4, 6)], edge=False,
         what="night IR: lies down and stays on the chest"),
    dict(id=3, stall=12, light="art_led",         coat="chestnut_light", mount="center", lens="fisheye", aspect="16:9", segments=[("lying_sternal", 0, 0.3, 6), ("get_up", 0, 1, 14)], edge=False,
         what="artificial light: lies on the chest, then gets up"),
    dict(id=4, stall=20, light="night_ir_strong", coat="grey_dapple",    mount="wall",   lens="wide",    aspect="16:9", segments=[("roll", 0, 1, 20)], edge=False,
         what="night IR: rolls on the floor"),
    dict(id=5, stall=22, light="day_sun_hard",    coat="bay",            mount="center", lens="wide",    aspect="4:3",  segments=[("walk", 0, 1, 20)], edge=True,
         what="day: walks around the stall and partly leaves the frame at the edge"),
    # v0.10, CCTV profile (run with --cctv 1): fixed barrel-lens camera high on the wall, realistic box, no lying
    dict(id=6, stall=26, light="day_overcast",    coat="chestnut_light", cctv_mount="wall",   lens="cctv", aspect="16:9", segments=[("walk", 0, 1, 10), ("eat", 0, 1, 10)], edge=False,
         what="CCTV day: walks a few steps, then eats from the floor"),
    dict(id=7, stall=26, light="night_ir_medium", coat="bay",            cctv_mount="corner", lens="cctv", aspect="16:9", segments=[("stand", 0, 0.5, 5), ("flank_watch", 0, 1, 9), ("paw", 0, 1, 6)], edge=False,
         what="CCTV night IR: stands, looks at its flank, then paws (discomfort / unstable)"),
]
def frame_plan(spec):
    """-> list of (clip, fraction of the clip, frame index) for the series."""
    out = []
    for clip, a, b, n in spec["segments"]:
        for k in range(n): out.append((clip, a + (b - a) * k / max(n - 1, 1)))
    assert len(out) == spec.get("nframes", NFRAMES), spec["id"]
    return out

def segment_of(spec, f):
    """Index of the segment that frame f belongs to."""
    n = 0
    for i, (_c, _a, _b, k) in enumerate(spec["segments"]):
        n += k
        if f < n: return i
    return len(spec["segments"]) - 1
