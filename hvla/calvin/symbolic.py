"""Symbolic CALVIN state in the official condition vocabulary + the official task model.

CALVIN's own long-horizon evaluation (calvin_agent/evaluation/multistep_sequences.py) describes
a scene by a condition dict, e.g.
    {"led": 1, "lightbulb": 0, "slider": "left", "drawer": "closed",
     "red_block": "table", "blue_block": "slider_right", "pink_block": "slider_left", "grasped": 0}
and each of the 34 tasks by (precondition, effect) pairs over that dict. We use exactly that
model (imported, not copied) for the plan-accuracy metrics (sequence / action validity) and for
composing feasible planner-training chains (approved decision A3).

What this module adds is `symbolic_state(info, surfaces)`: reading that dict off a live env
(`env.get_info()`), using the same contact semantics as the official task oracle
(calvin_env/envs/tasks.py): table `base_link` = table top, `plank_link` = slider shelf,
`drawer_link` = drawer, robot contact = grasp, block-on-block contact = stack. Where contacts
are unavailable (right after a state reset), the scene's own surface regions are used.
Validated against the 1000 official initial conditions: see hvla/calvin/test_symbolic.py.

Python 3.8 compatible; importing the official task model needs the WSL 'calvin' env.
"""
from typing import Dict, List, Optional, Sequence, Tuple

BLOCKS = {"block_red": "red_block", "block_blue": "blue_block", "block_pink": "pink_block"}
# thresholds from the official initial-state construction (evaluation/utils.py:
# slider left -> 0.28, right -> 0.0; drawer open -> 0.22, closed -> 0.0): use midpoints
SLIDER_LEFT_MIN = 0.14
DRAWER_OPEN_MIN = 0.11
TABLE_LINKS = {"base_link": "table", "plank_link": "slider", "drawer_link": "drawer"}


def _official():
    from calvin_agent.evaluation import multistep_sequences as ms  # official task model
    return ms


def all_tasks() -> List[str]:
    return list(_official().tasks.keys())


def task_phrase(task: str) -> str:
    """Canonical sub-goal phrase for a CALVIN task id (the planner's output vocabulary).

    Deterministic humanisation of the official task id ("lift_red_block_slider" ->
    "lift red block slider"). Deliberately NOT a CALVIN annotation sentence: training
    annotations often contain 'then', which would be ambiguous inside compound instructions,
    and validation sentences must never be used for training.
    """
    return task.replace("_", " ")


def phrase_to_task(phrase: str) -> Optional[str]:
    p = " ".join(phrase.strip().lower().split())
    for t in all_tasks():
        if task_phrase(t) == p:
            return t
    return None


def _in_region(xy, region) -> bool:
    (x0, y0, _), (x1, y1, _) = region
    return min(x0, x1) <= xy[0] <= max(x0, x1) and min(y0, y1) <= xy[1] <= max(y0, y1)


def _region_distance(xy, region) -> float:
    (x0, y0, _), (x1, y1, _) = region
    dx = max(min(x0, x1) - xy[0], 0.0, xy[0] - max(x0, x1))
    dy = max(min(y0, y1) - xy[1], 0.0, xy[1] - max(y0, y1))
    return (dx * dx + dy * dy) ** 0.5


def symbolic_state(info: Dict, surfaces: Dict) -> Tuple[Dict, Dict]:
    """Return (state, provenance) for an env.get_info() dict.

    state      : official condition dict (led, lightbulb, slider, drawer, <color>_block, grasped)
    provenance : per block, "contacts" or "region" (which evidence decided its location)
    """
    si = info["scene_info"]
    table = si["fixed_objects"]["table"]
    table_uid = int(table["uid"])
    link_name = {int(v): k for k, v in table["links"].items()}
    robot_uid = int(info["robot_info"]["uid"])
    uid_of = {name: int(o["uid"]) for name, o in si["movable_objects"].items()}
    block_of_uid = {u: n for n, u in uid_of.items()}

    state = {
        "led": int(si["lights"]["led"]["logical_state"]),
        "lightbulb": int(si["lights"]["lightbulb"]["logical_state"]),
        "slider": "left" if float(si["doors"]["base__slide"]["current_state"]) > SLIDER_LEFT_MIN else "right",
        "drawer": "open" if float(si["doors"]["base__drawer"]["current_state"]) > DRAWER_OPEN_MIN else "closed",
        "grasped": 0,
    }
    prov = {}
    support, on_block, robot = {}, {}, {}
    for name, o in si["movable_objects"].items():
        if name not in BLOCKS:
            continue
        links, blocks, rob = set(), set(), False
        for c in o["contacts"]:
            other_uid, other_link = int(c[2]), int(c[4])
            if other_uid == table_uid:
                links.add(TABLE_LINKS.get(link_name.get(other_link, ""), "other"))
            elif other_uid == robot_uid:
                rob = True
            elif other_uid in block_of_uid:
                blocks.add(block_of_uid[other_uid])
        support[name], on_block[name], robot[name] = links, blocks, rob

    for name, key in BLOCKS.items():
        o = si["movable_objects"][name]
        pos = [float(v) for v in o["current_pos"]]
        links, blocks, rob = support[name], on_block[name], robot[name]
        loc = None
        if links or blocks or rob:
            prov[key] = "contacts"
            if rob and not links and not blocks:
                loc = "grasped"
            elif blocks and not links:
                loc = "stacked_top"
            elif "drawer" in links:
                loc = "drawer"
            elif "slider" in links:
                loc = min(("slider_left", "slider_right"), key=lambda r: _region_distance(pos, surfaces[r]))
            elif "table" in links:
                loc = "table"
        if loc is None:  # no usable contacts: fall back to the scene's surface regions
            prov[key] = "region"
            for r in ("slider_left", "slider_right", "table"):
                if _in_region(pos, surfaces[r]):
                    loc = r
                    break
            if loc is None:
                loc = min(("slider_left", "slider_right", "table"), key=lambda r: _region_distance(pos, surfaces[r]))
        state[key] = loc
    # a block on the table that another block rests on is the stack's bottom
    for name, key in BLOCKS.items():
        if state[key] == "stacked_top":
            for other in on_block[name]:
                okey = BLOCKS.get(other)
                if okey and state[okey] == "table":
                    state[okey] = "stacked_bottom"
    state["grasped"] = int(any(state[k] == "grasped" for k in BLOCKS.values()))
    return state, prov


def executable(state: Dict, task: str) -> bool:
    """True if `task`'s official precondition holds in `state` (CALVIN symbolic model)."""
    ms = _official()
    return task in ms.tasks and len(ms.valid_task(state, ms.tasks[task])) > 0


def apply(state: Dict, task: str) -> Optional[Dict]:
    """Successor state after `task` (first matching official effect), or None if not executable."""
    ms = _official()
    nxt = ms.valid_task(state, ms.tasks[task]) if task in ms.tasks else []
    return nxt[0] if nxt else None


def check_plan(state: Dict, plan: Sequence[str]) -> List[bool]:
    """Simulate a plan symbolically; per step True if its precondition held when reached.
    Non-executable steps are skipped (state unchanged), so later steps are still judged."""
    ok = []
    for t in plan:
        nxt = apply(state, t)
        ok.append(nxt is not None)
        if nxt is not None:
            state = nxt
    return ok
