"""CALVIN-specific code (runs inside the WSL 'calvin' env unless noted).

sim.py       build the official CALVIN PyBullet env for a split/scene (GPU EGL rendering)
symbolic.py  symbolic scene state (CALVIN's own condition vocabulary) from env.get_info(),
             plus thin wrappers around the official task pre/post-condition model
             (calvin_agent.evaluation.multistep_sequences.tasks) and canonical sub-goal phrases
"""
