"""Expert-made sub-goal breakdowns for RLBench demonstrations (proposal: "expert-made task break-downs").

A demo's keyframes (hvla.rlbench.keyframes, PerAct's heuristic) are split into SEGMENTS at gripper-state
changes: each segment ends with a gripper change (grasp or release), and keyframes after the last change
form a final segment. Each segment gets a sub-goal phrase from a per-task TEMPLATE filled with arguments
parsed from the episode's own variation description (RLBench's language). push_buttons has a single
gripper closure, so its presses are split by keyframes instead (2 keyframes per button, see
data/rlbench_task_survey.txt).

breakdown(task, description, demo, keyframes) -> list of (sub-goal phrase, [keyframe indices]) or raises
BreakdownMismatch when the demo's segment count does not fit the template. Mismatching episodes are reported
and excluded from planner supervision, never forced. The templates are listed here in full for review.
Python 3.8 compatible.
"""
import re
from typing import List, Tuple

import numpy as np


class BreakdownMismatch(Exception):
    pass


def _after(desc, pattern, default=""):
    m = re.search(pattern, desc)
    return m.group(1) if m else default


# task -> (regex extracting the argument {x} from the variation description, sub-goal phrases, repeat?)
# repeat=True: the phrase pair repeats once per pick-and-place cycle found in the demo.
TEMPLATES = {
    "close_jar": (r"close the (\w+) jar", ["pick up the lid", "put the lid on the {x} jar"], False),
    "insert_onto_square_peg": (r"on the (\w+) spoke", ["pick up the square ring", "put the ring on the {x} spoke"], False),
    "light_bulb_in": (r"screw in the (\w+) light bulb", ["pick up the {x} light bulb", "screw the bulb into the lamp"], False),
    "meat_off_grill": (r"take the (\w+) off", ["pick up the {x}", "put it down next to the grill"], False),
    "open_drawer": (r"open the (\w+) drawer", ["grasp the {x} drawer handle", "pull the drawer open"], False),
    "place_cups": (None, ["pick up a cup", "place the cup on the cup holder"], True),
    "place_shape_in_shape_sorter": (r"put the (\w+) in", ["pick up the {x}", "insert it into the shape sorter"], False),
    "place_wine_at_rack_location": (r"to the (\w+) of the rack", ["pick up the wine bottle", "place the bottle at the {x} of the rack"], False),
    "put_groceries_in_cupboard": (r"put the (\w+) in", ["pick up the {x}", "put it in the cupboard"], False),
    "put_item_in_drawer": (r"in the (\w+) drawer", ["grasp the {x} drawer handle", "pull the drawer open",
                                                    "pick up the item", "put the item in the drawer"], False),
    "put_money_in_safe": (r"on the (\w+) shelf", ["pick up the money", "put it on the {x} shelf of the safe"], False),
    "reach_and_drag": (r"onto the (\w+) target", ["pick up the stick", "drag the cube onto the {x} target"], False),
    "slide_block_to_color_target": (r"to (\w+) target", ["slide the block to the {x} target"], False),
    "stack_blocks": (r"stack \d+ (\w+) blocks", ["pick up a {x} block", "place it on the stack"], True),
    "stack_cups": (r"on top of the (\w+) cup", ["pick up another cup", "put it into the {x} cup"], True),
    "sweep_to_dustpan_of_size": (r"to the (\w+) dustpan", ["pick up the broom", "sweep the dirt into the {x} dustpan"], False),
    "turn_tap": (r"turn (\w+) tap", ["grasp the {x} tap", "turn the tap"], False),
    # push_buttons is handled separately (one phrase per button named in the description)
}


def template_phrases(task: str, description: str, n_segments: int) -> List[str]:
    pattern, phrases, repeat = TEMPLATES[task]
    x = _after(description, pattern) if pattern else ""
    out = [p.format(x=x) for p in phrases]
    return out * (n_segments // len(out)) if repeat else out


def segments(demo, keyframes: List[int]) -> List[List[int]]:
    """Split keyframes at gripper-state changes (a keyframe where the gripper differs from the previous step
    ends its segment); trailing keyframes after the last change form the final segment."""
    segs, cur = [], []
    for k in keyframes:
        cur.append(k)
        if demo[k].gripper_open != demo[k - 1].gripper_open:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return segs


def breakdown(task: str, description: str, demo, keyframes: List[int]) -> List[Tuple[str, List[int]]]:
    if task == "push_buttons":
        colours = re.findall(r"push the (\w+) button", description)
        kfs = [k for k in keyframes if k > 0]
        per = len(kfs) // max(1, len(colours))
        if per < 1 or per * len(colours) != len(kfs):
            raise BreakdownMismatch(f"{task}: {len(kfs)} keyframes for {len(colours)} buttons")
        return [(f"push the {c} button", kfs[i * per:(i + 1) * per]) for i, c in enumerate(colours)]
    segs = segments(demo, keyframes)
    phrases = template_phrases(task, description, len(segs))
    # Rule: keyframes after the LAST gripper change (e.g. retreating after releasing a bulb, or the slide
    # itself after slide_block's initial gripper closure) continue the preceding sub-goal.
    last_has_change = demo[segs[-1][-1]].gripper_open != demo[segs[-1][-1] - 1].gripper_open
    if len(segs) == len(phrases) + 1 and len(segs) > 1 and not last_has_change:
        segs = segs[:-2] + [segs[-2] + segs[-1]]
    if len(phrases) != len(segs):
        raise BreakdownMismatch(f"{task}: {len(segs)} segments vs template {phrases}")
    return list(zip(phrases, segs))
