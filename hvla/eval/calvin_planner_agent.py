"""Planner wrapper for closed-loop CALVIN evaluation (WSL env 'calvin').

PlannerAgent.plan(instruction, obs, memory) -> (plan phrases, raw generated text)
  * visual prefix: frozen DINOv2 features of the current static image, computed online with
    exactly the preprocessing used for training features (hvla/data/planner_features.py)
  * memory: sub-goal phrases the executor has reported done (the hierarchical agent keeps it;
    the -memory ablation passes []), formatted as in training
  * greedy decoding, parsed with hvla.models.planner.parse_plan
"""
import json

import numpy as np
import torch

from hvla.models.planner import Planner, PlannerConfig, format_source, parse_plan
from hvla.models.vision import ViTEncoder


class PlannerAgent:
    def __init__(self, ckpt_path: str, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(ckpt_path, map_location="cpu")
        self.cfg = PlannerConfig(**json.loads(ck["config"]))
        self.model = Planner(self.cfg)
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(device).eval()
        self.vit = ViTEncoder(self.cfg.vit_name, frozen_blocks=12).to(device).eval() if self.cfg.use_vision else None
        self.device = device

    @torch.no_grad()
    def plan(self, instruction: str, obs, memory):
        """CALVIN entry point: the planner sees the static camera image."""
        return self.plan_image(instruction, obs["rgb_obs"]["rgb_static"], memory)

    @torch.no_grad()
    def plan_image(self, instruction: str, image, memory):
        """Benchmark-agnostic entry point: `image` is an HxWx3 uint8 array (CALVIN static / RLBench front)."""
        vis = None
        if self.vit is not None:
            x = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
            x = x.permute(2, 0, 1)[None].float() / 255.0
            if str(self.device).startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vis = self.vit(x, 224, 4).float().half().float()  # mimic fp16 storage of training features
            else:
                vis = self.vit(x, 224, 4).float().half().float()
        src = [format_source(instruction, list(memory), self.cfg.use_memory)]
        if str(self.device).startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = self.model.generate(src, vis)[0]
        else:
            raw = self.model.generate(src, vis)[0]
        return parse_plan(raw, self.cfg.plan_tokens), raw


def load_planner(ckpt_path: str, variant: str = "full", device: str = None) -> PlannerAgent:
    """`variant` is informational; ablation switches are stored in the checkpoint's config."""
    return PlannerAgent(ckpt_path, device=device)
