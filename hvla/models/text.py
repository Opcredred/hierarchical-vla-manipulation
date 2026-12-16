"""Frozen pretrained text encoder for sub-goal / instruction strings.

all-MiniLM-L6-v2 (22M params, 384-d) is used frozen. The executor consumes both its token
features (for attention) and the mean-pooled sentence embedding. Encodings are cached per
string on CPU, because the set of distinct strings seen in training and closed-loop control is small.
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FrozenTextEncoder(nn.Module):
    def __init__(self, name: str = DEFAULT_TEXT_MODEL, max_len: int = 48):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_len = max_len
        self.dim = self.model.config.hidden_size
        self._cache = {}  # type: Dict[str, Tuple[torch.Tensor, int]]

    def train(self, mode: bool = True):  # always frozen / eval mode
        return super().train(False)

    @torch.no_grad()
    def _encode_new(self, texts: List[str]):
        dev = next(self.model.parameters()).device
        b = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(dev)
        h = self.model(**b).last_hidden_state  # [B, L, D]
        for i, t in enumerate(texts):
            n = int(b["attention_mask"][i].sum())
            self._cache[t] = (h[i, :n].to("cpu", torch.float16), n)

    @torch.no_grad()
    def forward(self, texts: List[str], device=None):
        """Return tokens [B, L, D] (float32), key-padding mask [B, L] (True = pad), pooled [B, D]."""
        new = sorted({t for t in texts if t not in self._cache})
        for i in range(0, len(new), 256):
            self._encode_new(new[i:i + 256])
        L = max(self._cache[t][1] for t in texts)
        device = device or next(self.model.parameters()).device
        toks = torch.zeros(len(texts), L, self.dim, device=device)
        pad = torch.ones(len(texts), L, dtype=torch.bool, device=device)
        for i, t in enumerate(texts):
            h, n = self._cache[t]
            toks[i, :n] = h.to(device, torch.float32)
            pad[i, :n] = False
        pooled = (toks * (~pad).unsqueeze(-1)).sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1)
        return toks, pad, pooled
