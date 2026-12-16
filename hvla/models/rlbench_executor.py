"""RLBench keyframe executor: same architecture as the CALVIN executor, with heads for the keyframe action space.

Shared with hvla.models.executor: DINOv2 ViT-S (partially fine-tuned), frozen MiniLM text encoder, transformer
fusion trunk. Inputs: front RGB (128² -> 224², all 16x16 patch tokens kept), wrist RGB (128² -> 112², pooled
4x4), proprio (gripper pose 7 + open 1), text (sub-goal for the executor; full instruction for the flat
baseline).
Heads (target = the next keyframe):
  * translation: logits over the 256 front-image patches (heatmap), a within-patch (u, v) offset, and the
    target's camera depth relative to the observed depth at that pixel. At inference the chosen pixel + depth is
    lifted to 3D with the camera matrices (hvla.rlbench.geometry), exactly like PyRep's point cloud;
  * rotation: 3 x 72 Euler-angle bins (5 degrees, as in PerAct);
  * gripper open, ignore-collisions (binary) and `done` (this keyframe completes the sub-goal).
"""
import json
from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from hvla.models.text import DEFAULT_TEXT_MODEL, FrozenTextEncoder
from hvla.models.vision import DEFAULT_VIT, ViTEncoder

ROT_BINS = 72


@dataclass
class RLBenchExecutorConfig:
    vit_name: str = DEFAULT_VIT
    text_name: str = DEFAULT_TEXT_MODEL
    frozen_blocks: int = 8
    front_size: int = 224
    front_grid: int = 16          # 224 / 14
    wrist_size: int = 112
    wrist_pool: int = 4
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    dropout: float = 0.1
    proprio_dim: int = 8
    # depth-offset reference (Entry 42): "pixel" = observed depth at the continuous target/predicted pixel (r1, r2);
    # "patch_center" = observed depth at the centre pixel of the (classified) patch (r3), so a small in-patch offset
    # error near an object silhouette can no longer swap the reference surface
    depth_ref: str = "pixel"
    # recipe r4 (Entry 43): world-XYZ input from the front depth camera (8x8-pixel patches, aligned with the 16x16 ViT
    # grid, zero-initialised projection added to the front patch tokens); rotation + gripper heads conditioned on the
    # chosen patch's token (PerAct conditions them on the chosen voxel); decoding restricted to the robot workspace
    xyz_input: bool = False
    patch_cond_heads: bool = False
    decode_in_workspace: bool = False

    def to_json(self):
        return json.dumps(asdict(self))


class RLBenchExecutor(nn.Module):
    def __init__(self, cfg: RLBenchExecutorConfig):
        super().__init__()
        self.cfg = cfg
        self.vit = ViTEncoder(cfg.vit_name, cfg.frozen_blocks)
        self.text = FrozenTextEncoder(cfg.text_name)
        d = cfg.d_model
        self.img_proj = nn.Linear(self.vit.dim, d)
        self.txt_proj = nn.Linear(self.text.dim, d)
        self.prop_proj = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.GELU(), nn.Linear(d, d))
        n_front = 1 + cfg.front_grid ** 2
        n_wrist = 1 + cfg.wrist_pool ** 2
        self.queries = nn.Parameter(torch.randn(3, d) * 0.02)            # [done, rotation, gripper]
        self.img_pos = nn.Parameter(torch.randn(n_front + n_wrist, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, cfg.n_layers)
        self.norm = nn.LayerNorm(d)
        self.heat_head = nn.Linear(d, 1 + 2 + 1)                          # patch logit, (du, dv), depth offset
        hin = 2 * d if cfg.patch_cond_heads else d
        self.rot_head = nn.Linear(hin, 3 * ROT_BINS)
        self.grip_head = nn.Linear(hin, 2)                                # open, ignore-collisions
        self.done_head = nn.Linear(d, 1)
        if cfg.xyz_input:
            px = 128 // cfg.front_grid                                    # 8x8 pixels per patch on the 128^2 image
            self.xyz_proj = nn.Linear(3 * px * px, d)
            nn.init.zeros_(self.xyz_proj.weight); nn.init.zeros_(self.xyz_proj.bias)

    def forward(self, front: torch.Tensor, wrist: torch.Tensor, proprio: torch.Tensor, texts: List[str],
                xyz: torch.Tensor = None, patch_idx: torch.Tensor = None) -> Dict:
        """xyz: [B,3,128,128] normalised world coordinates of the front pixels (xyz_input models).
        patch_idx: [B] patch whose token conditions rotation/gripper (patch_cond_heads models): the TARGET patch in
        training, the chosen patch at inference (default: argmax of the heatmap)."""
        B = front.shape[0]
        f = self.vit(front, self.cfg.front_size, self.cfg.front_grid)       # [B, 1+256, D]
        w = self.vit(wrist, self.cfg.wrist_size, self.cfg.wrist_pool)       # [B, 1+16, D]
        img = self.img_proj(torch.cat([f, w], dim=1)) + self.img_pos
        if self.cfg.xyz_input:
            G = self.cfg.front_grid
            px = xyz.shape[-1] // G
            tok = xyz.unfold(2, px, px).unfold(3, px, px)                   # [B,3,G,G,px,px]
            tok = tok.permute(0, 2, 3, 1, 4, 5).reshape(B, G * G, -1)       # row-major patches, like the heatmap
            img = torch.cat([img[:, :1], img[:, 1:1 + G * G] + self.xyz_proj(tok), img[:, 1 + G * G:]], dim=1)
        t_tok, t_pad, _ = self.text(texts, device=front.device)
        txt = self.txt_proj(t_tok)
        prop = self.prop_proj(proprio).unsqueeze(1)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        te = self.type_emb
        x = torch.cat([q + te[0], prop + te[1], txt + te[2], img + te[3]], dim=1)
        pad = torch.cat([torch.zeros(B, 4, dtype=torch.bool, device=x.device), t_pad,
                         torch.zeros(B, img.shape[1], dtype=torch.bool, device=x.device)], dim=1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        n0 = 4 + txt.shape[1]
        patches = h[:, n0 + 1: n0 + 1 + self.cfg.front_grid ** 2]           # front patch tokens (skip CLS)
        hp = self.heat_head(patches)                                       # [B, 256, 4]
        out = {"heat_logits": hp[..., 0], "uv_offset": torch.tanh(hp[..., 1:3]) * 0.5, "depth_offset": hp[..., 3],
               "done_logit": self.done_head(h[:, 0]).squeeze(-1)}
        if self.cfg.patch_cond_heads:
            out["_patches"], out["_q_rot"], out["_q_grip"] = patches, h[:, 1], h[:, 2]
            idx = patch_idx if patch_idx is not None else hp[..., 0].argmax(-1)
            out.update(self.cond_heads(out, idx))
        else:
            out["rot_logits"] = self.rot_head(h[:, 1]).view(B, 3, ROT_BINS)
            out["grip_logits"] = self.grip_head(h[:, 2])
        return out

    def cond_heads(self, out: Dict, idx: torch.Tensor) -> Dict:
        """Rotation / gripper logits conditioned on the token of patch `idx` (patch_cond_heads models)."""
        B = idx.shape[0]
        pt = out["_patches"][torch.arange(B, device=idx.device), idx]
        return {"rot_logits": self.rot_head(torch.cat([out["_q_rot"], pt], -1)).view(B, 3, ROT_BINS),
                "grip_logits": self.grip_head(torch.cat([out["_q_grip"], pt], -1))}


def front_xyz(depth: torch.Tensor, K: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """World XYZ of every front pixel ([B,H,W] metres, K/E [B,3,3]/[B,4,4]) -> [B,3,H,W], normalised with the
    proprio workspace normalisation and clamped to +-3 (far background). Same maths as hvla.rlbench.geometry /
    PyRep's point cloud (pixel u = column, v = row)."""
    from hvla.data.rlbench_dataset import POS_CENTER, POS_SCALE
    B, H, W = depth.shape
    R, C = E[:, :3, :3], E[:, :3, 3:4]
    Rt = R.transpose(1, 2)
    P = K @ torch.cat([Rt, -Rt @ C], dim=2)                               # [B,3,4]
    P = torch.cat([P, torch.tensor([0, 0, 0, 1.0], device=depth.device, dtype=P.dtype).expand(B, 1, 4)], dim=1)
    Pinv = torch.linalg.inv(P.cpu()).to(depth.device)
    v, u = torch.meshgrid(torch.arange(H, device=depth.device, dtype=P.dtype),
                          torch.arange(W, device=depth.device, dtype=P.dtype), indexing="ij")
    d = depth.to(P.dtype)
    pix = torch.stack([u.expand(B, H, W) * d, v.expand(B, H, W) * d, d, torch.ones_like(d)], dim=1).reshape(B, 4, -1)
    xyz = (Pinv @ pix)[:, :3].reshape(B, 3, H, W)
    c = torch.tensor(POS_CENTER, device=depth.device, dtype=P.dtype).view(1, 3, 1, 1)
    sc = torch.tensor(POS_SCALE, device=depth.device, dtype=P.dtype).view(1, 3, 1, 1)
    return ((xyz - c) / sc).clamp(-3, 3).float()


def rlbench_executor_loss(out: Dict, tgt: Dict, done_weight: float = 0.5) -> Dict:
    """tgt: patch [B] (long), uv_offset [B,2] (patch units, in [-0.5, 0.5]), depth_offset [B] (dm = 0.1 m, relative to
    the reference given by the config's depth_ref),
    rot_bins [B,3] (long), open [B], ignore_coll [B], done [B]."""
    B = tgt["patch"].shape[0]
    ar = torch.arange(B, device=tgt["patch"].device)
    ce_patch = F.cross_entropy(out["heat_logits"], tgt["patch"])
    l_uv = F.l1_loss(out["uv_offset"][ar, tgt["patch"]], tgt["uv_offset"])
    l_depth = F.smooth_l1_loss(out["depth_offset"][ar, tgt["patch"]], tgt["depth_offset"])
    ce_rot = F.cross_entropy(out["rot_logits"].reshape(-1, ROT_BINS), tgt["rot_bins"].reshape(-1))
    bce_grip = F.binary_cross_entropy_with_logits(out["grip_logits"],
                                                  torch.stack([tgt["open"], tgt["ignore_coll"]], dim=-1))
    bce_done = F.binary_cross_entropy_with_logits(out["done_logit"], tgt["done"])
    loss = ce_patch + l_uv + l_depth + ce_rot + bce_grip + done_weight * bce_done
    return {"loss": loss, "ce_patch": ce_patch, "l_uv": l_uv, "l_depth": l_depth, "ce_rot": ce_rot,
            "bce_grip": bce_grip, "bce_done": bce_done}
