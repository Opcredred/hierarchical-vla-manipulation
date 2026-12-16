"""Low-level executor of the hierarchical VLA (proposal objective O1).

Maps (static camera, gripper camera, proprioception, sub-goal text) to motor actions. It sees
only ONE sub-goal at a time; the planner decides which (explicit separation). The same class,
fed the raw full instruction instead of a sub-goal, is the proposal's "executor-only" ablation
(approved A2).

Architecture (all sizes in ExecutorConfig):
  * shared pretrained DINOv2 ViT-S/14 (partially fine-tuned) encodes the static image (224²,
    pooled to 1 + 8×8 tokens) and the gripper image (112², pooled to 1 + 4×4 tokens);
  * frozen MiniLM encodes the sub-goal text (token features + pooled embedding);
  * a 4-layer transformer fuses [done query, H action queries, proprio, text tokens, image tokens];
  * heads: an H-step action chunk (6 continuous relative-EE dims + gripper open/close logit),
    and a `done` logit (sub-goal completed), which triggers re-planning in closed loop.
Actions are CALVIN `rel_actions` (7-D, arm dims already scaled to [-1, 1]).
"""
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hvla.models.text import DEFAULT_TEXT_MODEL, FrozenTextEncoder
from hvla.models.vision import DEFAULT_VIT, ViTEncoder


@dataclass
class ExecutorConfig:
    vit_name: str = DEFAULT_VIT
    text_name: str = DEFAULT_TEXT_MODEL
    frozen_blocks: int = 8
    static_size: int = 224
    gripper_size: int = 112
    static_pool: int = 8
    gripper_pool: int = 4
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    dropout: float = 0.1
    chunk: int = 10
    proprio_dim: int = 15
    act_dim: int = 7          # 6 continuous + 1 gripper
    use_gripper_cam: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class Executor(nn.Module):
    def __init__(self, cfg: ExecutorConfig):
        super().__init__()
        self.cfg = cfg
        self.vit = ViTEncoder(cfg.vit_name, cfg.frozen_blocks)
        self.text = FrozenTextEncoder(cfg.text_name)
        d = cfg.d_model
        self.img_proj = nn.Linear(self.vit.dim, d)
        self.txt_proj = nn.Linear(self.text.dim, d)
        self.prop_proj = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.GELU(), nn.Linear(d, d))
        n_img = (1 + cfg.static_pool ** 2) + ((1 + cfg.gripper_pool ** 2) if cfg.use_gripper_cam else 0)
        # learned type/position embeddings for the fixed-length token groups
        self.queries = nn.Parameter(torch.randn(1 + cfg.chunk, d) * 0.02)   # [done, a_1..a_H]
        self.img_pos = nn.Parameter(torch.randn(n_img, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)               # query, proprio, text, image
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, cfg.n_layers)
        self.norm = nn.LayerNorm(d)
        self.act_head = nn.Linear(d, cfg.act_dim)
        self.done_head = nn.Linear(d, 1)

    def encode_images(self, static: torch.Tensor, gripper: Optional[torch.Tensor]):
        toks = [self.vit(static, self.cfg.static_size, self.cfg.static_pool)]
        if self.cfg.use_gripper_cam:
            toks.append(self.vit(gripper, self.cfg.gripper_size, self.cfg.gripper_pool))
        return self.img_proj(torch.cat(toks, dim=1)) + self.img_pos

    def forward(self, static: torch.Tensor, gripper: Optional[torch.Tensor], proprio: torch.Tensor,
                texts: List[str]) -> Dict[str, torch.Tensor]:
        """static/gripper: float [B,3,H,W] in [0,1]; proprio: normalized [B,15]; texts: B strings.
        Returns action chunk [B,H,7] (dims 0-5 continuous in [-1,1] via tanh; dim 6 = gripper logit)
        and done logit [B]."""
        B = static.shape[0]
        img = self.encode_images(static, gripper)
        t_tok, t_pad, _ = self.text(texts, device=static.device)
        txt = self.txt_proj(t_tok)
        prop = self.prop_proj(proprio).unsqueeze(1)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        te = self.type_emb
        x = torch.cat([q + te[0], prop + te[1], txt + te[2], img + te[3]], dim=1)
        n_q = q.shape[1]
        pad = torch.cat([torch.zeros(B, n_q + 1, dtype=torch.bool, device=x.device), t_pad,
                         torch.zeros(B, img.shape[1], dtype=torch.bool, device=x.device)], dim=1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        a = self.act_head(h[:, 1:n_q])
        actions = torch.cat([torch.tanh(a[..., :6]), a[..., 6:]], dim=-1)
        return {"actions": actions, "done_logit": self.done_head(h[:, 0]).squeeze(-1)}


def executor_loss(out: Dict[str, torch.Tensor], target_actions: torch.Tensor, action_mask: torch.Tensor,
                  done: torch.Tensor, done_mask: torch.Tensor, done_pos_weight: float = 4.0):
    """target_actions [B,H,7] (CALVIN rel_actions; gripper in {-1,1}); action_mask [B,H] (1 = valid);
    done [B] in {0,1}; done_mask [B] (1 = label known)."""
    pred = out["actions"]
    m = action_mask.float()
    l1 = (F.l1_loss(pred[..., :6], target_actions[..., :6], reduction="none").mean(-1) * m).sum() / m.sum().clamp(min=1)
    grip_t = (target_actions[..., 6] > 0).float()
    bce = (F.binary_cross_entropy_with_logits(pred[..., 6], grip_t, reduction="none") * m).sum() / m.sum().clamp(min=1)
    dm = done_mask.float()
    pw = torch.tensor(done_pos_weight, device=pred.device)
    dl = (F.binary_cross_entropy_with_logits(out["done_logit"], done.float(), pos_weight=pw, reduction="none") * dm).sum() \
        / dm.sum().clamp(min=1)
    return {"loss": l1 + bce + 0.5 * dl, "l1": l1, "gripper_bce": bce, "done_bce": dl}
