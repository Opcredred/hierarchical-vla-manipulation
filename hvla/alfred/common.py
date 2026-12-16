"""ALFRED definitions shared by rendering, data, training and evaluation (Python 3.8 compatible).

  ACTIONS        ALFRED's 12 low-level actions (the `discrete_action.action` names in traj_data.json, accepted by
                 ThorEnv.va_interact); the last 7 need an interaction mask
  subgoal_phrase planner/executor sub-goal text = the PDDL high-level action with its arguments, verbatim
                 (EXPERIMENT_PLAN 2.1), e.g. "GotoLocation dresser", "PutObject alarmclock box"
  expert_plan    the trajectory's PDDL plan as phrases (ALFRED's terminal NoOp dropped)
  make_env       ThorEnv on the CURRENT $DISPLAY. ALFRED's default x_display='0' (gen/constants.py) would force
                 DISPLAY=:0, which is WSLg on the laptop but not Colab's Xvfb :99
  decompress_mask ALFRED's run-length mask format -> 300x300 {0,1} array (row-major, as gen/utils/image_util.py)
  lang_text      the language input of the planner / flat baseline in setting D19 'g' (goal only: task_desc) or 's'
                 (step-by-step: task_desc + the annotation's high_descs); the executor always gets the PDDL sub-goal
"""
import os

import numpy as np

ACTIONS = ["MoveAhead_25", "RotateLeft_90", "RotateRight_90", "LookUp_15", "LookDown_15",
           "PickupObject", "PutObject", "OpenObject", "CloseObject", "ToggleObjectOn", "ToggleObjectOff", "SliceObject"]
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}
INTERACT = set(ACTIONS[5:])
NO_ACTION = len(ACTIONS)          # "previous action" input at t = 0
SCREEN = 300                      # ALFRED's DETECTION_SCREEN_WIDTH/HEIGHT
MASK_GRID = 16                    # mask head resolution = DINOv2 patch grid at 224 px


def subgoal_phrase(high_pddl_entry):
    da = high_pddl_entry["discrete_action"] if "discrete_action" in high_pddl_entry else high_pddl_entry
    return " ".join([da["action"]] + list(da["args"]))


def expert_plan(high_pddl):
    return [subgoal_phrase(h) for h in high_pddl
            if (h["discrete_action"]["action"] if "discrete_action" in h else h["action"]) != "NoOp"]


def make_env():
    from env.thor_env import ThorEnv
    return ThorEnv(x_display=os.environ.get("DISPLAY", ":0").lstrip(":"))


def decompress_mask(rle):
    m = np.zeros(SCREEN * SCREEN, dtype=np.uint8)
    for start, n in rle:
        m[start:start + n] = 1
    return m.reshape(SCREEN, SCREEN)


def mask_to_grid(mask):
    """300x300 {0,1} -> MASK_GRID x MASK_GRID fraction of each cell covered (area average)."""
    from PIL import Image
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize((MASK_GRID, MASK_GRID), Image.BOX)
    return np.asarray(im, np.float32) / 255.0


LANGS = ("g", "s")


def lang_text(goal, steps, lang):
    """D19 language settings (both reported, separately): 'g' = the goal (task_desc) only; 's' = the goal followed
    by the annotation's step-by-step instructions (high_descs), e.g. "Put a clean mug on the table. Steps: Turn
    left ... Put the mug on the table." Whitespace is normalised; nothing else is changed."""
    g = " ".join(str(goal).split())
    if lang == "g":
        return g
    if lang != "s":
        raise ValueError(lang)
    return g + " Steps: " + " ".join(" ".join(str(x).split()) for x in steps)
