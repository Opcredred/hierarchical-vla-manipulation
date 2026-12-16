"""Dev tool: can one process hold CALVIN envs for two different scenes? (force-exits)"""
import os, sys, traceback
try:
    from hvla.calvin import sim
    meta = "/mnt/d/VLA-/data/calvin/fetch_state/meta/task_ABC_D/training"
    e1 = sim.make_env(meta, scene="calvin_scene_B", use_egl=False); print("env B OK", flush=True)
    e2 = sim.make_env(meta, scene="calvin_scene_C", use_egl=False); print("env C OK", flush=True)
except Exception:
    traceback.print_exc()
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
