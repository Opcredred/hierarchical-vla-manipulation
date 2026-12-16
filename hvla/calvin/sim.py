"""Construct the official CALVIN simulator for a dataset split and scene.

CALVIN builds its env from the dataset's own hydra config
(`<split>/<part>/.hydra/merged_config.yaml`, key `env`). ABC→D training frames come from
scenes A/B/C, so for those we swap `env.scene_cfg` for `calvin_env/conf/scene/<scene>.yaml`
(this is how CALVIN's own annotator builds one env per scene, see
calvin_agent/utils/automatic_lang_annotator_mp.py). Evaluation always uses the validation
config (scene D), exactly as calvin_agent/evaluation/evaluate_policy.py::make_env does.

Python 3.8 compatible. Requires the WSL 'calvin' env (PyBullet, calvin_env, hydra 1.1).
"""
import os
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from hvla import paths

CALVIN_ROOT = Path(paths.CALVIN_ROOT)
SCENE_DIR = CALVIN_ROOT / "calvin_env" / "conf" / "scene"
_HYDRA_READY = False


def _init_hydra():
    global _HYDRA_READY
    if not _HYDRA_READY and not hydra.core.global_hydra.GlobalHydra.instance().is_initialized():
        hydra.initialize(".")
    _HYDRA_READY = True


KEEP_CAMERAS = ("static", "gripper")


USE_EGL = os.environ.get("HVLA_EGL", "1") == "1"   # GPU EGL rendering; set HVLA_EGL=0 on CPU-only machines


def load_env_cfg(part_meta_dir, scene=None, use_egl=None, keep_cameras=KEEP_CAMERAS):
    """Hydra env config from `<meta>/<part>/.hydra/merged_config.yaml`, optionally for another scene.

    Cameras not observed by our models are removed, exactly like the official
    calvin_env.envs.play_table_env.get_env(obs_space=...) does (it deletes cameras absent from the
    policy's observation space). This removes the tactile sensor, which (a) no model here observes and
    (b) cannot be instantiated twice in one process (tacto keeps global state tied to the first
    PyBullet client), which would break multi-env processes. Physics and task oracles are unaffected.
    """
    cfg = OmegaConf.load(Path(part_meta_dir) / ".hydra" / "merged_config.yaml")
    if keep_cameras is not None:
        for k in set(cfg.cameras.keys()) - set(keep_cameras):
            del cfg.cameras[k]
    env_cfg = cfg.env
    if scene is not None and env_cfg.scene_cfg.get("name", None) != scene:
        scene_cfg = OmegaConf.load(SCENE_DIR / f"{scene}.yaml")
        # the scene yaml interpolates ${data_path} and ${robot.euler_obs}; resolve them from the
        # original merged config so the swapped scene uses the same asset path and obs format
        root = OmegaConf.create({"data_path": env_cfg.scene_cfg.data_path,
                                 "robot": {"euler_obs": env_cfg.scene_cfg.euler_obs},
                                 "scene": scene_cfg})
        scene_cfg = OmegaConf.create(OmegaConf.to_container(root, resolve=True)["scene"])
        scene_cfg.name = scene
        env_cfg.scene_cfg = scene_cfg
    env_cfg.use_egl = USE_EGL if use_egl is None else use_egl
    return env_cfg


def make_env(part_meta_dir, scene=None, use_egl=None, show_gui=False, keep_cameras=KEEP_CAMERAS):
    """Instantiate the CALVIN PlayTableSimEnv (same call as the official get_env)."""
    _init_hydra()
    env_cfg = load_env_cfg(part_meta_dir, scene=scene, use_egl=use_egl, keep_cameras=keep_cameras)
    return hydra.utils.instantiate(env_cfg, show_gui=show_gui, use_vr=False, use_scene_info=True)


def scene_surfaces(env):
    """{'table': [[x0,y0,z],[x1,y1,z]], 'slider_left': ..., 'slider_right': ...} of the loaded scene."""
    return {k: [list(map(float, p)) for p in v] for k, v in env.scene.surfaces.items()}
