"""ALFRED executor: same architecture as the CALVIN / RLBench executors, with heads for ALFRED's action space.

Shared with hvla.models.executor: DINOv2 ViT-S (partially fine-tuned), frozen MiniLM text encoder, transformer
fusion trunk. Inputs: the egocentric 300x300 RGB frame (-> 224², all 16x16 patch tokens kept), the previous
low-level action (ALFRED has no proprioception; an embedding of the last action taken stands in for the agent
state, as in ALFRED's Seq2Seq baseline), and text (the current sub-goal for the executor; the goal for the flat
baseline: the goal in D19 setting 'g', goal + step-by-step instructions in setting 's').
Heads:
  * action: logits over ALFRED's 12 low-level actions (hvla.alfred.common.ACTIONS);
  * mask: one logit per front-image patch (16x16), trained on ALFRED's interaction masks; at inference it is
    upsampled to 300x300 and passed to ThorEnv.va_interact (object chosen by IoU with the instance masks);
  * done: this sub-goal is complete (hierarchical: re-plan) / the task is complete (flat: STOP).
"""
import json
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from hvla.alfred.common import ACTIONS
from hvla.models.text import DEFAULT_TEXT_MODEL, FrozenTextEncoder
from hvla.models.vision import DEFAULT_VIT, ViTEncoder


@dataclass
class ALFREDExecutorConfig:
    vit_name: str = DEFAULT_VIT
    text_name: str = DEFAULT_TEXT_MODEL
    frozen_blocks: int = 8
    img_size: int = 224
    grid: int = 16                # 224 / 14
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    dropout: float = 0.1
    n_actions: int = len(ACTIONS)
    # MiniLM token cap. The CALVIN/RLBench default (48) would truncate 89% of the D19 's' flat inputs (goal + steps:
    # p50 73, p99 204, max 303 tokens), so every ALFRED model uses 320 (padding is per batch: no cost for short text)
    text_max_len: int = 320

    def to_json(self):
        return json.dumps(asdict(self))


class ALFREDExecutor(nn.Module):
    def __init__(self, cfg: ALFREDExecutorConfig):
        super().__init__()
        self.cfg = cfg
        self.vit = ViTEncoder(cfg.vit_name, cfg.frozen_blocks)
        self.text = FrozenTextEncoder(cfg.text_name, max_len=cfg.text_max_len)
        d = cfg.d_model
        self.img_proj = nn.Linear(self.vit.dim, d)
        self.txt_proj = nn.Linear(self.text.dim, d)
        self.prev_emb = nn.Embedding(cfg.n_actions + 1, d)                 # + "no previous action"
        self.queries = nn.Parameter(torch.randn(2, d) * 0.02)             # [done, action]
        self.img_pos = nn.Parameter(torch.randn(1 + cfg.grid ** 2, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)            # query, prev action, text, image
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, cfg.n_layers)
        self.norm = nn.LayerNorm(d)
        self.act_head = nn.Linear(d, cfg.n_actions)
        self.mask_head = nn.Linear(d, 1)
        self.done_head = nn.Linear(d, 1)

    def forward(self, frame: torch.Tensor, prev: torch.Tensor, texts: List[str]) -> Dict[str, torch.Tensor]:
        """frame: float [B,3,H,W] in [0,1]; prev: long [B]; texts: B strings."""
        B = frame.shape[0]
        img = self.img_proj(self.vit(frame, self.cfg.img_size, self.cfg.grid)) + self.img_pos
        t_tok, t_pad, _ = self.text(texts, device=frame.device)
        txt = self.txt_proj(t_tok)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        te = self.type_emb
        x = torch.cat([q + te[0], self.prev_emb(prev).unsqueeze(1) + te[1], txt + te[2], img + te[3]], dim=1)
        pad = torch.cat([torch.zeros(B, 3, dtype=torch.bool, device=x.device), t_pad,
                         torch.zeros(B, img.shape[1], dtype=torch.bool, device=x.device)], dim=1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        n0 = 3 + txt.shape[1]
        patches = h[:, n0 + 1:]                                            # image patch tokens (skip CLS)
        g = self.cfg.grid
        return {"action_logits": self.act_head(h[:, 1]),
                "mask_logits": self.mask_head(patches).view(B, g, g),
                "done_logit": self.done_head(h[:, 0]).squeeze(-1)}


def alfred_executor_loss(out: Dict, tgt: Dict, done_pos_weight: float = 4.0, done_weight: float = 0.5) -> Dict:
    """tgt: action [B] long (-1 = no action target: done-only sample), mask [B,16,16] in [0,1], has_mask [B],
    done [B]. Same done weighting as the CALVIN executor (pos_weight 4, weight 0.5)."""
    act, has_act = tgt["action"], (tgt["action"] >= 0).float()
    ce = (F.cross_entropy(out["action_logits"], act.clamp(min=0), reduction="none") * has_act).sum() \
        / has_act.sum().clamp(min=1)
    hm = tgt["has_mask"]
    bm = F.binary_cross_entropy_with_logits(out["mask_logits"], tgt["mask"], reduction="none").mean((1, 2))
    bm = (bm * hm).sum() / hm.sum().clamp(min=1)
    pw = torch.tensor(done_pos_weight, device=act.device)
    bd = F.binary_cross_entropy_with_logits(out["done_logit"], tgt["done"], pos_weight=pw)
    return {"loss": ce + bm + done_weight * bd, "ce_action": ce, "bce_mask": bm, "bce_done": bd}
