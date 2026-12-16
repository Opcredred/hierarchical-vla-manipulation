"""RT-1 (reimplemented), a DIRECT single-module baseline (approved B1-B7, docs/BASELINE_INVESTIGATION.md §2).

Built on the line-by-line PyTorch port of Google's official TF RT-1
(third_party/pytorch_robotics_transformer = maruya24/pytorch_robotics_transformer @ 9c7057a, Apache-2.0):
FiLM-EfficientNet-B3 (ImageNet-pretrained, FiLM initialised to identity) + TokenLearner (8 tokens/image)
+ decoder-only transformer, 256-bin action tokens, causal action masking, 6-frame history.
Hyper-parameters follow the official gin config (configs/transformer_mixin.gin): 8 layers, 8 heads,
layer_size 128, feed_forward 512, token embedding 512, dropout 0.1, sequence length 6.

Documented adaptations to CALVIN (inherent to the benchmark, same for all methods):
  * input: CALVIN static camera at its native 200² (RT-1 used 300² for its own camera; upsampling adds
    compute but no information: measured 9.2 seq/s at 300² ≈ 13-19 h/run on the 6 GB GPU). RT-1 uses one
    camera, so the gripper camera is unused.
  * actions: 7 dims = CALVIN rel_actions (world_vector 3, rotation_delta 3, gripper 1), each tokenised
    into 256 uniform bins over [-1, 1] (RT-1's base/mode/terminate dims do not exist in CALVIN)
  * language: Universal Sentence Encoder (USE v4) embeddings, as in RT-1, precomputed offline
    (hvla/tools/use_embeddings.py) because USE is a TF-Hub model
  * the port applies its random-shift crop in every forward pass; like official RT-1 we use it only in
    training (disabled at evaluation via `augment=False`)
  * history padding at the start of a window/episode: the first frame is repeated (train and eval alike)
"""
import os
import sys
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hvla import paths as _paths  # noqa: E402

_TP = _paths.THIRD_PARTY
if os.path.abspath(_TP) not in [os.path.abspath(p) for p in sys.path]:
    sys.path.insert(0, os.path.abspath(_TP))

from gym import spaces  # noqa: E402  (the port depends on gym spaces)
from pytorch_robotics_transformer import transformer_network as _tn  # noqa: E402
from pytorch_robotics_transformer.film_efficientnet import preprocessors as _pp  # noqa: E402

_ORIG_CROP = _pp.convert_dtype_and_crop_images


@dataclass
class RT1Config:
    image_size: int = 200   # CALVIN's native static-camera resolution (RT-1 paper: 300 for its own camera)
    history: int = 6
    vocab_size: int = 256
    token_embedding_size: int = 512
    num_layers: int = 8
    layer_size: int = 128
    num_heads: int = 8
    feed_forward_size: int = 512
    dropout: float = 0.1
    lang_dim: int = 512


class RT1(nn.Module):
    def __init__(self, cfg: RT1Config):
        super().__init__()
        self.cfg = cfg
        obs_space = spaces.Dict({
            "image": spaces.Box(0.0, 1.0, (3, cfg.image_size, cfg.image_size), dtype=np.float32),
            "natural_language_embedding": spaces.Box(-np.inf, np.inf, (cfg.lang_dim,), dtype=np.float32)})
        act_space = spaces.Dict({
            "world_vector": spaces.Box(-1.0, 1.0, (3,), dtype=np.float32),
            "rotation_delta": spaces.Box(-1.0, 1.0, (3,), dtype=np.float32),
            "gripper_closedness_action": spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)})
        self.net = _tn.TransformerNetwork(
            obs_space, act_space, vocab_size=cfg.vocab_size, token_embedding_size=cfg.token_embedding_size,
            num_layers=cfg.num_layers, layer_size=cfg.layer_size, num_heads=cfg.num_heads,
            feed_forward_size=cfg.feed_forward_size, dropout_rate=cfg.dropout, time_sequence_length=cfg.history,
            use_token_learner=True)
        # the port's tokenizer (a) builds its bound tensors on the CPU inside tokenize() and (b) returns
        # int32, while current PyTorch one_hot/cross-entropy need int64: tokenize on CPU, return int64 on
        # the actions' device
        _tok = self.net._action_tokenizer.tokenize

        def _tokenize(actions):
            dev = next(iter(actions.values())).device
            return _tok({k: v.detach().float().cpu() for k, v in actions.items()}).long().to(dev)
        self.net._action_tokenizer.tokenize = _tokenize

    @staticmethod
    def _set_augment(on: bool):
        _pp.convert_dtype_and_crop_images = _ORIG_CROP if on else (lambda im, ratio=0.07: im.float())
        _tn.preprocessors.convert_dtype_and_crop_images = _pp.convert_dtype_and_crop_images

    def _to_device(self, device):
        # the port keeps its causal/action attention mask as a plain attribute (not a registered buffer),
        # so nn.Module.to() does not move it
        m = self.net._default_attention_mask
        if m.device != device:
            self.net._default_attention_mask = m.to(device)

    def _state(self, b, device):
        T, n_tok = self.cfg.history, self.net._tokens_per_context_image
        return {"context_image_tokens": torch.zeros(b, T, n_tok, self.cfg.token_embedding_size, device=device),
                "action_tokens": torch.zeros(b, T, self.net._tokens_per_action, dtype=torch.long, device=device),
                "seq_idx": torch.zeros(b, dtype=torch.long, device=device)}

    def loss(self, images: torch.Tensor, lang: torch.Tensor, actions: torch.Tensor, augment: bool = True):
        """images [B,T,3,H,W] in [0,1] (resized here to image_size); lang [B,512]; actions [B,T,7] in [-1,1]."""
        B, T = images.shape[:2]
        x = F.interpolate(images.flatten(0, 1), size=(self.cfg.image_size,) * 2, mode="bilinear", align_corners=False)
        x = x.view(B, T, 3, self.cfg.image_size, self.cfg.image_size)
        self._set_augment(augment)
        self._to_device(x.device)
        self.net.set_actions({"world_vector": actions[..., 0:3], "rotation_delta": actions[..., 3:6],
                              "gripper_closedness_action": actions[..., 6:7]})
        obs = {"image": x, "natural_language_embedding": lang[:, None].repeat(1, T, 1)}
        self.net(obs, self._state(B, images.device))
        return self.net.get_actor_loss().mean()

    @torch.no_grad()
    def act_sequence(self, images: torch.Tensor, lang: torch.Tensor) -> np.ndarray:
        """Stateless inference on a full history window (the same form used in training):
        images [1,T,3,H,W]; returns the 7-D action for the LAST timestep."""
        B, T = images.shape[:2]
        x = F.interpolate(images.flatten(0, 1), size=(self.cfg.image_size,) * 2, mode="bilinear", align_corners=False)
        x = x.view(B, T, 3, self.cfg.image_size, self.cfg.image_size)
        self._set_augment(False)
        self._to_device(x.device)
        # teacher forcing is irrelevant here: the port zeroes action-token inputs; dummy actions only
        self.net.set_actions({"world_vector": torch.zeros(B, T, 3, device=x.device),
                              "rotation_delta": torch.zeros(B, T, 3, device=x.device),
                              "gripper_closedness_action": torch.zeros(B, T, 1, device=x.device)})
        out, _ = self.net({"image": x, "natural_language_embedding": lang[:, None].repeat(1, T, 1)},
                          self._state(B, x.device))
        a = torch.cat([out["world_vector"], out["rotation_delta"], out["gripper_closedness_action"]], dim=-1)
        return a[0].float().cpu().numpy()
