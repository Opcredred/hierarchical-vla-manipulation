"""High-level planner of the hierarchical VLA (proposal objectives O1 + O2).

Flan-T5-base (pretrained, fine-tuned) generates the remaining plan with explicit planning tokens:
    "[PLAN] open drawer [PLAN] lift red block table [PLAN] place in drawer [END]"
following the "PLAN" token prefix idea of Wang et al. (2023), one planning token before each step.

Encoder input = [visual prefix tokens] + text tokens, where
  visual prefix  frozen DINOv2 ViT-S features of the current static-camera image
                 (CLS + 4×4 pooled patches = 17 tokens), linearly projected to T5's width
                 (a PaLM-E-style "multimodal sentence");
  text           "instruction: <instruction> | completed: <memory; ...> | plan:"
Ablation switches (approved A2): use_vision=False drops the prefix, use_memory=False drops the
"completed" field, plan_tokens=False writes targets as "a ; b ; c" (plain separators, no [PLAN]/[END]).
Python 3.8 compatible.
"""
import json
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

PLAN, END = "[PLAN]", "[END]"
DEFAULT_T5 = "google/flan-t5-base"


@dataclass
class PlannerConfig:
    t5_name: str = DEFAULT_T5
    vit_name: str = "facebook/dinov2-small"
    vis_tokens: int = 17          # CLS + 4x4
    vis_dim: int = 384
    use_vision: bool = True
    use_memory: bool = True
    plan_tokens: bool = True
    max_src_len: int = 192
    max_tgt_len: int = 80

    def to_json(self):
        return json.dumps(asdict(self))


def format_source(instruction: str, memory: List[str], use_memory: bool) -> str:
    s = f"instruction: {instruction}"
    if use_memory:
        s += " | completed: " + ("; ".join(memory) if memory else "none")
    return s + " | plan:"


def format_target(plan: List[str], plan_tokens: bool) -> str:
    if plan_tokens:
        return "".join(f"{PLAN} {p} " for p in plan) + END
    return " ; ".join(plan) if plan else "none"


def parse_plan(text: str, plan_tokens: bool) -> List[str]:
    """Inverse of format_target on generated text (tolerant to spacing)."""
    t = text.replace("<pad>", "").replace("</s>", "").strip()
    if plan_tokens:
        t = t.split(END)[0]
        steps = [s.strip() for s in t.split(PLAN)]
    else:
        if t.strip() == "none":
            return []
        steps = [s.strip() for s in t.split(";")]
    return [" ".join(s.split()) for s in steps if s.strip()]


class Planner(nn.Module):
    def __init__(self, cfg: PlannerConfig):
        super().__init__()
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.t5_name)
        if cfg.plan_tokens:
            self.tok.add_special_tokens({"additional_special_tokens": [PLAN, END]})
        self.t5 = T5ForConditionalGeneration.from_pretrained(cfg.t5_name)
        n_rows = self.t5.get_input_embeddings().weight.shape[0]   # 32128 for T5 (> 32100 real tokens)
        if len(self.tok) > n_rows:                                  # never shrink the matrix
            self.t5.resize_token_embeddings(len(self.tok))
        if cfg.plan_tokens:
            # The new special tokens get ids 32100/32101, i.e. T5's never-trained spare rows. Initialise
            # them (input embeddings and Flan-T5's untied lm_head) as the mean of the real-token rows.
            # Untrained rows otherwise give an initial loss of ~355 instead of ~10.
            new_ids = self.tok.convert_tokens_to_ids([PLAN, END])
            n_real = min(new_ids)
            with torch.no_grad():
                for w in (self.t5.get_input_embeddings().weight, self.t5.get_output_embeddings().weight):
                    w[new_ids] = w[:n_real].mean(0, keepdim=True)
        d = self.t5.config.d_model
        self.vis_proj = nn.Sequential(nn.Linear(cfg.vis_dim, d), nn.GELU(), nn.Linear(d, d))
        self.vis_pos = nn.Parameter(torch.randn(cfg.vis_tokens, d) * 0.02)

    def _encoder_inputs(self, sources: List[str], vis: Optional[torch.Tensor]):
        dev = self.t5.device
        b = self.tok(sources, padding=True, truncation=True, max_length=self.cfg.max_src_len, return_tensors="pt").to(dev)
        emb = self.t5.get_input_embeddings()(b["input_ids"])
        mask = b["attention_mask"]
        if self.cfg.use_vision:
            v = self.vis_proj(vis.to(dev, emb.dtype)) + self.vis_pos
            emb = torch.cat([v, emb], dim=1)
            mask = torch.cat([torch.ones(v.shape[:2], dtype=mask.dtype, device=dev), mask], dim=1)
        return emb, mask

    def forward(self, sources: List[str], targets: List[str], vis: Optional[torch.Tensor]):
        emb, mask = self._encoder_inputs(sources, vis)
        lab = self.tok(targets, padding=True, truncation=True, max_length=self.cfg.max_tgt_len,
                       return_tensors="pt").input_ids.to(self.t5.device)
        lab[lab == self.tok.pad_token_id] = -100
        return self.t5(inputs_embeds=emb, attention_mask=mask, labels=lab).loss

    @torch.no_grad()
    def generate(self, sources: List[str], vis: Optional[torch.Tensor], max_new_tokens: Optional[int] = None) -> List[str]:
        """Greedy decoding; by default up to the config's max_tgt_len tokens (80 unless raised, e.g. for ALFRED's
        longer plans: 10% exceed 80 tokens)."""
        max_new_tokens = max_new_tokens or self.cfg.max_tgt_len
        emb, mask = self._encoder_inputs(sources, vis)
        out = self.t5.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=max_new_tokens, num_beams=1,
                               do_sample=False)
        return self.tok.batch_decode(out, skip_special_tokens=False)
