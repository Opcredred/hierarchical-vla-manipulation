"""ALFRED-specific code (AI2-THOR 2.1.0, WSL env 'alfred').

render.py    re-render expert trajectories (one RGB frame before every low-level action + final frame)
             using the same calls as ALFRED's official gen/scripts/augment_trajectories.py (decision A6)
subgoals.py  expert breakdowns from ALFRED's high-level PDDL plans -> canonical sub-goal phrases
"""
