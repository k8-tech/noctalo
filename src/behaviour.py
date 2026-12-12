"""Behaviour classes of the time budget (aligned with Martin-Cirera et al. 2024) and the mapping of every base pose and clip to one class.
No bpy: used by gen.py (per-frame label in the meta files), make_plan.py (quotas) and the packaging scripts.

Classes: feeding (eating, drinking, foraging/sniffing the floor), resting (standing still, incl. standing sleep and alert standing),
lying (sternal, lateral, rolling on the ground), moving (walking, turning, backing), unstable (weight shifting, pointing a front leg,
rocking back, small steps on the spot, looking at the flank, pawing), other (transitions lie down / get up, kicking, rearing, scratching,
head shaking). The mapping is our own reading of the class definitions, not taken from the paper's code; change it here if needed."""

CLASSES = ("feeding", "resting", "lying", "moving", "unstable", "other")

BASE = {
    # poses2 stand group
    "stand_straight": "resting", "stand_rest_hind": "resting", "stand_head_left": "resting", "stand_head_right": "resting",
    "stand_head_high": "resting", "stand_head_chest": "resting", "sleep_standing": "resting", "tail_swish": "resting",
    "sniff_floor": "feeding", "look_back_belly": "unstable", "scratch": "other", "shake_head": "other",
    # eat
    "eat_floor": "feeding", "eat_feeder": "feeding", "drink": "feeding",
    # lie
    "lie_chest_head_up": "lying", "lie_chest_head_down": "lying", "lie_chest_legs_tucked": "lying", "lie_chest_legs_stretched": "lying",
    "lie_side_flat": "lying", "lie_side_head_up": "lying", "sleep_lying": "lying",
    # trans
    "walk_1": "moving", "walk_2": "moving", "walk_3": "moving", "walk_4": "moving", "turn_1": "moving", "turn_2": "moving",
    "back_1": "moving", "back_2": "moving", "paw": "unstable", "kick": "other", "rear": "other",
    "lie_down_1": "other", "lie_down_2": "other", "lie_down_3": "other", "get_up_1": "other", "get_up_2": "other", "get_up_3": "other",
    "roll_1": "lying", "roll_2": "lying", "roll_back": "lying", "roll_3": "lying",
    # unstable (0.9)
    "point_front": "unstable", "rocked_back": "unstable", "shift_hind": "unstable", "step_in_place": "unstable",
    "camped_under": "unstable", "look_flank_shift": "unstable",
    # v0.10 standing / eating
    "look_over_shoulder": "resting", "doze_head_low": "resting", "stand_wide_front": "resting", "stand_nose_forward": "resting",
    "stand_alert_tail_up": "resting", "groom_foreleg": "other", "eat_hay_net": "feeding", "eat_corner_feeder": "feeding",
    # natural-mode poses (in the general sampler since v0.10)
    "graze_stride": "feeding", "head_low": "resting", "stride_stand": "resting", "over_front": "resting", "over_front_turn": "resting",
}

CLIP = {"stand": "resting", "eat": "feeding", "drink": "feeding", "walk": "moving", "lie_down": "other", "lying_sternal": "lying",
        "lying_lateral": "lying", "roll": "lying", "get_up": "other", "head_shake": "other", "tail_swish": "resting", "paw": "unstable",
        "kick": "other", "flank_watch": "unstable"}

LYING_SUB = {"lie_side_flat": "lateral", "lie_side_head_up": "lateral", "lying_lateral": "lateral", "roll": "lateral", "roll_1": "lateral",
             "roll_2": "lateral", "roll_back": "lateral", "roll_3": "lateral"}            # everything else that is lying is sternal

# clips of each class, for still snapshots of a clip (make_plan)
CLIPS_OF = {c: [k for k, v in CLIP.items() if v == c] for c in CLASSES}
BASES_OF = {c: [k for k, v in BASE.items() if v == c] for c in CLASSES}


def of_pose(info):
    """Class of a still from gen.py's pose info (CUR_POSE / pose_info): base pose or clip. Interpolated poses keep the class of the base
    (sampler: the frame's group is the base's group). Returns (class, lying_sub or None)."""
    if not info: return None, None
    key = info.get("base") or info.get("clip")
    cls = BASE.get(key) if info.get("base") else CLIP.get(key)
    return cls, (LYING_SUB.get(key, "sternal") if cls == "lying" else None)


def of_clip(clip):
    return CLIP.get(clip)
