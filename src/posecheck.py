"""Sanity check of the head and neck of a posed natural horse (3D key points of the rig), against "broken neck" looks.
measure(K) -> dict of angles in degrees; bad(K) -> list of the rules that are broken (empty = the pose looks natural).
Rules were set on the library poses: roll = tilt of the ear line; turn = heading of the neck against the body; twist = heading of the head
against the neck; flex = SIGNED bend at the poll between the neck (withers -> ears) and the head (ears -> nose): positive = the nose goes down/in as in a real
horse, near zero or negative = the nose sticks up past the neck line (the head looks broken). tail = how far the tail is lifted from hanging straight down."""
import math
from mathutils import Vector

LIMITS = dict(roll=(0, 14), turn=(0, 50), twist=(0, 22), flex=(18, 118), tail=(0, 38))

def measure(K):
    ears = (K["l_ear"] + K["r_ear"]) / 2; neck = ears - K["withers"]; head = K["nose"] - ears; body = K["withers"] - K["croup"]; e = K["l_ear"] - K["r_ear"]
    flat = lambda v: Vector((v.x, v.y, 0))
    def between(a, b): return math.degrees(a.angle(b)) if a.length > 1e-4 and b.length > 1e-4 else 0.0
    roll = abs(math.degrees(math.atan2(e.z, flat(e).length)))
    turn = between(flat(body), flat(neck))
    side = Vector((-flat(neck).y, flat(neck).x, 0)).normalized()              # horizontal normal of the vertical plane through the neck
    twist = math.degrees(math.asin(min(1.0, abs(head.normalized().dot(side)))))
    u = Vector((side.y, -side.x, 0))                                           # forward in that plane
    flex = math.degrees(math.atan2(neck.z, neck.dot(u)) - math.atan2(head.z, head.dot(u))); flex = (flex + 180) % 360 - 180
    t = K["tail_tip"] - K["tail_base"]
    tail = math.degrees(math.atan2(flat(t).length, -t.z))                       # angle of the tail from hanging straight down
    return dict(roll=roll, turn=turn, twist=twist, flex=flex, tail=tail)

def bad(K):
    m = measure(K); return [k for k, (lo, hi) in LIMITS.items() if not lo <= m[k] <= hi]
