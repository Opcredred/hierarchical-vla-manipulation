"""Dev tool: reproduce the ABC scene-swap env construction failure with a full traceback (force-exits).
Run (WSL 'calvin'): HYDRA_FULL_ERROR=1 bash scripts/wsl_calvin_env.sh -m hvla.tools.debug_abc_env"""
import os
import sys
import traceback

try:
    from omegaconf import OmegaConf
    from hvla.calvin import sim
    meta = "/mnt/d/VLA-/data/calvin/fetch_state/meta/task_ABC_D/training"
    raw = OmegaConf.load(meta + "/.hydra/merged_config.yaml")
    print("merged scene name:", raw.env.scene_cfg.get("name"), "| data_path:", raw.env.scene_cfg.get("data_path"))
    cfg = sim.load_env_cfg(meta, scene=os.environ.get("SCENE", "calvin_scene_A"), use_egl=False)
    print("swapped scene keys:", list(cfg.scene_cfg.keys()))
    env = sim.make_env(meta, scene=os.environ.get("SCENE", "calvin_scene_A"), use_egl=False)
    print("OK surfaces:", env.scene.surfaces)
except Exception:
    traceback.print_exc()
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
