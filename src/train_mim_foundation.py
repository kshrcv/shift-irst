"""
train_mim.py  ─  Masked Image Modeling (MAE) for Infrared Foundation Model
===========================================================================
Architecture
  Encoder : ViT-Base  (embed_dim=768, depth=12, heads=12)
  Decoder : lightweight transformer (dim=512, depth=8, heads=16)
Masking   : random patch masking, ratio = 75 %
Loss      : MSE on masked patches with per-patch pixel normalisation (MAE)

Usage
  Single GPU : python train_mim.py
  2 GPUs     : torchrun --nproc_per_node=2 train_mim.py
  Resume     : torchrun --nproc_per_node=2 train_mim.py --resume checkpoints/best.pth
===========================================================================
Reference: He et al., "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022
"""

import copy
import os
import math
import glob
import time
import argparse

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torch.amp import GradScaler, autocast
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# ─────────────────────────────────────────────────────────────────────────────
#  Hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR      = "infrared"
CKPT_DIR      = "checkpoints"
LOG_FILE      = "train_mim.log"

IMG_SIZE      = 320      # was 224; larger input → better small-target coverage
IN_CHANNELS   = 1        # 8-bit grayscale IR
PATCH_SIZE    = 8        # → (320/8)² = 1600 patches

# ViT-Base encoder
EMBED_DIM     = 768
ENC_DEPTH     = 12
NUM_HEADS     = 12
MLP_RATIO     = 4.0

# Lightweight decoder
DEC_DIM       = 512
DEC_DEPTH     = 8        # 4→8: deeper decoder for better reconstruction (requires fresh run or --reset_lr)
DEC_HEADS     = 16

MASK_RATIO    = 0.80     # slightly less aggressive: better texture recovery (was 0.85)
NORM_PIX_LOSS = True     # per-patch pixel normalisation
FFT_LOSS_W    = 0.20     # frequency-domain loss weight (complex: magnitude + phase)
BOUNDARY_LOSS_W = 0.08   # patch-boundary smoothness loss (anti-blocking)
SSIM_LOSS_W   = 0.10     # structural similarity loss weight

BATCH_SIZE    = 128       # 48→32: headroom for deeper decoder (depth=8) + SSIM loss
EPOCHS        = 5000
BASE_LR       = 1.5e-4   # scales with effective batch: lr = BASE_LR * bs/256
WEIGHT_DECAY  = 0.1
WARMUP_EPOCHS = 40
GRAD_CLIP     = 1.0
VAL_SPLIT     = 0.1      # 10 % validation (was 5 %)
DROP_RATE     = 0.1      # dropout in transformer blocks
RESULT_DIR    = "results"
NUM_VIS       = 4        # number of val images visualised every 10 epochs
METRICS_FILE  = "metrics.csv"
EARLY_STOP_PATIENCE = 1000  # stop if val loss does not improve for this many epochs

# ── Detection & VLM optimizations ─────────────────────────────────────────────
# CLIP-compatible normalization: aligns encoder output space with VLM text encoders.
# NOTE: changing these from 0.5/0.5 requires retraining from scratch (or --reset_lr).
IMG_MEAN          = [0.5]     # 기존 학습과 동일 (best.pth 재개 시); VLM 연계 위해 새로 학습 시 [0.449]로 변경
IMG_STD           = [0.5]     # 기존 학습과 동일 (best.pth 재개 시); VLM 연계 위해 새로 학습 시 [0.226]으로 변경

# Saliency-guided masking: preferentially mask high-gradient patches (vessel edges,
# horizon line) → forces the encoder to reconstruct discriminative IR features.
SALIENCY_MASK_W   = 0.6       # blend weight: 0 = pure random, 1 = pure saliency

# RingMo-inspired neighbor-preservation (cheap PIMask alternative): bias the mask
# selection so patches adjacent to high-saliency patches (tiny targets, ~1 patch
# wide at PATCH_SIZE=8) are statistically more likely to stay visible. This keeps
# the MAE token-dropping architecture (no encoder compute increase) while making
# it far less likely that a whole small target is masked with zero visible
# context around it. 0 = disabled (original behaviour).
NEIGHBOR_PRESERVE_W = 0.3

# Multi-scale feature extraction: indices of encoder blocks whose outputs are
# returned as intermediate features for FPN-based detection heads.
MULTI_SCALE_IDXS  = [3, 6, 9, 11]   # ≈ 1/4, 1/2, 3/4, full depth of ViT-B

# MSN-style self-distillation: EMA teacher encoder processes unmasked images and
# provides a stable CLS-token target → improves discriminative representation for VLM.
MSN_LOSS_W        = 0.10      # CLS alignment loss weight (cosine distance)
EMA_MOMENTUM      = 0.996     # teacher EMA decay (higher = slower update)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────────────────────
class IRDataset(Dataset):
    """Loads infrared JPEG frames as 8-bit grayscale."""

    _mean = IMG_MEAN   # CLIP-compatible normalisation (was [0.5]/[0.5])
    _std  = IMG_STD

    def __init__(self, paths: list[str], augment: bool = True):
        self.paths = paths
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0),
                                             interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),                 # → (1, H, W) in [0,1]
                transforms.Normalize(self._mean, self._std),
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE),
                                  interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(self._mean, self._std),
            ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("L")  # 8-bit grayscale
        return self.transform(img)


# ─────────────────────────────────────────────────────────────────────────────
#  Positional Encoding (2-D Sinusoidal, fixed)
# ─────────────────────────────────────────────────────────────────────────────
def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int,
                             cls_token: bool = False) -> np.ndarray:
    """
    Returns (grid_size*grid_size [+1], embed_dim) positional embeddings.
    """
    half = embed_dim // 2
    freq = np.arange(half, dtype=np.float32)
    freq = 1.0 / (10000 ** (2 * (freq // 2) / half))

    h = np.arange(grid_size, dtype=np.float32)
    w = np.arange(grid_size, dtype=np.float32)
    h_embed = np.outer(h, freq)    # (G, H/2)
    w_embed = np.outer(w, freq)    # (G, H/2)

    # sin/cos interleaved
    h_embed = np.stack([np.sin(h_embed[:, 0::2]),
                        np.cos(h_embed[:, 1::2])], axis=-1).reshape(grid_size, -1)
    w_embed = np.stack([np.sin(w_embed[:, 0::2]),
                        np.cos(w_embed[:, 1::2])], axis=-1).reshape(grid_size, -1)

    # (G, G, embed_dim): combine H and W embeddings
    pos = np.concatenate(
        [np.tile(h_embed[:, None, :], (1, grid_size, 1)),
         np.tile(w_embed[None, :, :], (grid_size, 1, 1))],
        axis=-1,
    ).reshape(-1, embed_dim)          # (G*G, embed_dim)

    if cls_token:
        pos = np.concatenate([np.zeros((1, embed_dim), dtype=np.float32), pos])
    return pos


# ─────────────────────────────────────────────────────────────────────────────
#  Model Building Blocks
# ─────────────────────────────────────────────────────────────────────────────
class PatchEmbed(nn.Module):
    """Image → non-overlapping patch tokens."""

    def __init__(self, img_size=224, patch_size=16,
                 in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):               # (B, C, H, W) → (B, N, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                   C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # Flash Attention: O(N) memory vs O(N²) — critical for 1600 patches
        dropout_p = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, num_heads, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
#  MAE Encoder (ViT-Base)
# ─────────────────────────────────────────────────────────────────────────────
class MAEEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio   = mask_ratio
        self.patch_embed  = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches       = self.patch_embed.num_patches

        self.cls_token    = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed    = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)

        self.blocks       = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, drop=DROP_RATE) for _ in range(depth)])
        self.norm         = nn.LayerNorm(embed_dim)
        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self):
        # Sinusoidal pos embed (no cls)
        grid_size = int(self.patch_embed.num_patches ** 0.5)
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[-1],
                                     grid_size, cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))

        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Fixed Sobel kernels for saliency-guided masking (non-trainable)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        # Cross-shaped 4-neighbor kernel for RingMo-style neighbor-preservation
        neighbor_kernel = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                                        dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("neighbor_kernel", neighbor_kernel)

    # ------------------------------------------------------------------
    def saliency_masking(self, x, imgs=None):
        """
        Saliency-guided masking: high-gradient patches (vessel edges, horizon)
        are preferentially masked, forcing the encoder to reconstruct the most
        discriminative IR features.

        x    : (B, N, D) patch tokens
        imgs : (B, C, H, W) original normalised image, used to compute per-patch
               gradient magnitude.  If None, falls back to pure random masking.

        Returns visible tokens, mask (1=masked), ids_restore.
        """
        B, N, D = x.shape
        keep = int(N * (1 - self.mask_ratio))

        if imgs is not None and SALIENCY_MASK_W > 0:
            with torch.no_grad():
                # Gradient magnitude per pixel
                gx = F.conv2d(imgs, self.sobel_x, padding=1, groups=IN_CHANNELS)
                gy = F.conv2d(imgs, self.sobel_y, padding=1, groups=IN_CHANNELS)
                grad = (gx.pow(2) + gy.pow(2)).sqrt()
                # Average gradient per patch → saliency score per patch
                sal = F.avg_pool2d(grad, PATCH_SIZE, stride=PATCH_SIZE).flatten(1)  # (B, N)
                sal_min = sal.min(1, keepdim=True)[0]
                sal_max = sal.max(1, keepdim=True)[0]
                sal = (sal - sal_min) / (sal_max - sal_min + 1e-6)   # [0, 1]
            noise  = torch.rand(B, N, device=x.device)
            # High score → higher chance of being masked
            # Blend saliency (masks important patches) with random (maintains diversity)
            scores = SALIENCY_MASK_W * sal + (1.0 - SALIENCY_MASK_W) * noise

            if NEIGHBOR_PRESERVE_W > 0:
                with torch.no_grad():
                    grid = int(N ** 0.5)
                    sal_grid = sal.view(B, 1, grid, grid)
                    # Sum of 4-neighbor saliency (self excluded) → "how close am I
                    # to a likely tiny target/edge patch"
                    neighbor_sal = F.conv2d(sal_grid, self.neighbor_kernel, padding=1)
                    neighbor_sal = neighbor_sal.flatten(1)  # (B, N)
                    n_min = neighbor_sal.min(1, keepdim=True)[0]
                    n_max = neighbor_sal.max(1, keepdim=True)[0]
                    neighbor_sal = (neighbor_sal - n_min) / (n_max - n_min + 1e-6)
                # Lower score = more likely to stay visible: patches adjacent to a
                # salient blob get a bonus toward visibility so the encoder rarely
                # loses *all* context around a tiny target simultaneously.
                scores = scores - NEIGHBOR_PRESERVE_W * neighbor_sal
        else:
            scores = torch.rand(B, N, device=x.device)

        # Ascending sort: small scores (low saliency) kept visible, high scores masked
        ids_shuf    = scores.argsort(dim=1)
        ids_restore = ids_shuf.argsort(dim=1)
        ids_keep    = ids_shuf[:, :keep]

        x_masked = x.gather(1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=x.device)
        mask[:, :keep] = 0
        mask = mask.gather(1, ids_restore)   # 0=visible, 1=masked
        return x_masked, mask, ids_restore

    # ------------------------------------------------------------------
    def forward(self, x, masked=True, return_intermediate=False):
        """
        x                  : (B, C, H, W)
        masked             : apply saliency-guided masking (True during pre-training;
                             False for teacher encoder / downstream inference)
        return_intermediate: also return a list of intermediate token tensors at
                             MULTI_SCALE_IDXS for FPN-based detection heads.
        """
        tokens = self.patch_embed(x)
        tokens = tokens + self.pos_embed[:, 1:, :]

        if masked:
            tokens, mask, ids_restore = self.saliency_masking(tokens, imgs=x)
        else:
            B, N, _ = tokens.shape
            mask        = torch.zeros(B, N, device=x.device)
            ids_restore = torch.arange(N, device=x.device).unsqueeze(0).expand(B, -1)

        cls    = self.cls_token + self.pos_embed[:, :1, :]
        cls    = cls.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        intermediates = []
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if return_intermediate and i in MULTI_SCALE_IDXS:
                # (B, N, D) — exclude CLS token for spatial feature maps
                intermediates.append(tokens[:, 1:, :])

        tokens = self.norm(tokens)

        if return_intermediate:
            return tokens, mask, ids_restore, intermediates
        return tokens, mask, ids_restore


# ─────────────────────────────────────────────────────────────────────────────
#  MAE Decoder (lightweight)
# ─────────────────────────────────────────────────────────────────────────────
class MAEDecoder(nn.Module):
    def __init__(self, num_patches, encoder_dim=768, decoder_dim=512,
                 depth=8, num_heads=16, mlp_ratio=4.0,
                 patch_size=16, in_channels=3):
        super().__init__()
        self.num_patches = num_patches
        patch_pixels      = patch_size * patch_size * in_channels

        self.embed    = nn.Linear(encoder_dim, decoder_dim, bias=True)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_dim), requires_grad=False)

        self.blocks   = nn.ModuleList(
            [Block(decoder_dim, num_heads, mlp_ratio, drop=DROP_RATE) for _ in range(depth)])
        self.norm     = nn.LayerNorm(decoder_dim)
        self.head     = nn.Linear(decoder_dim, patch_pixels, bias=True)
        self._init_weights()

    def _init_weights(self):
        grid_size = int(self.num_patches ** 0.5)
        pe = get_2d_sincos_pos_embed(self.pos_embed.shape[-1],
                                     grid_size, cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        nn.init.normal_(self.mask_tok, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, latent, ids_restore):
        # latent: (B, keep+1, enc_dim)  ids_restore: (B, N)
        x = self.embed(latent)

        # expand mask tokens to fill all positions
        B, _, D = x.shape
        N       = ids_restore.shape[1]
        n_mask  = N - (x.shape[1] - 1)   # subtract cls

        mask_toks = self.mask_tok.expand(B, n_mask, -1)
        x_ = torch.cat([x[:, 1:, :], mask_toks], dim=1)   # drop cls
        x_ = x_.gather(1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
        x  = torch.cat([x[:, :1, :], x_], dim=1)          # re-prepend cls

        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.head(x)
        x = x[:, 1:, :]   # remove cls token output
        return x


# ─────────────────────────────────────────────────────────────────────────────
#  Full MAE
# ─────────────────────────────────────────────────────────────────────────────
class MaskedAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MAEEncoder(
            img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_channels=IN_CHANNELS,
            embed_dim=EMBED_DIM, depth=ENC_DEPTH, num_heads=NUM_HEADS,
            mlp_ratio=MLP_RATIO, mask_ratio=MASK_RATIO,
        )
        self.decoder = MAEDecoder(
            num_patches=self.encoder.patch_embed.num_patches,
            encoder_dim=EMBED_DIM, decoder_dim=DEC_DIM,
            depth=DEC_DEPTH, num_heads=DEC_HEADS, mlp_ratio=MLP_RATIO,
            patch_size=PATCH_SIZE, in_channels=IN_CHANNELS,
        )

        # ── MSN-style self-distillation ──────────────────────────────────────
        # Teacher: EMA copy of the encoder, always runs WITHOUT masking.
        # It provides a stable CLS-token target that gives the student encoder
        # a richer, more discriminative training signal — critical for VLM alignment.
        self.teacher = copy.deepcopy(self.encoder)
        for p in self.teacher.parameters():
            p.requires_grad = False   # teacher is updated only via EMA, not backprop

        # CLS projection heads: student and teacher share the same architecture but
        # student is trained while teacher is EMA-updated.
        _proj_dim = EMBED_DIM * 2
        self.student_proj = nn.Sequential(
            nn.Linear(EMBED_DIM, _proj_dim), nn.GELU(),
            nn.Linear(_proj_dim, 256),
        )
        self.teacher_proj = copy.deepcopy(self.student_proj)
        for p in self.teacher_proj.parameters():
            p.requires_grad = False

    def patchify(self, imgs):
        """(B, C, H, W) → (B, N, patch_size²×C)"""
        p = PATCH_SIZE
        h = w = IMG_SIZE // p
        x = imgs.reshape(-1, IN_CHANNELS, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(-1, h * w, IN_CHANNELS * p * p)
        return x

    def unpatchify(self, x):
        """(B, N, patch_size²×C) → (B, C, H, W)"""
        p = PATCH_SIZE
        h = w = IMG_SIZE // p
        x = x.reshape(-1, h, w, IN_CHANNELS, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(-1, IN_CHANNELS, IMG_SIZE, IMG_SIZE)
        return x

    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_ema(self, momentum: float = EMA_MOMENTUM):
        """Exponential moving average update of teacher encoder & projection head."""
        for ps, pt in zip(self.encoder.parameters(), self.teacher.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)
        for ps, pt in zip(self.student_proj.parameters(), self.teacher_proj.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    def _cls_align_loss(self, student_latent: torch.Tensor,
                        teacher_latent: torch.Tensor) -> torch.Tensor:
        """
        Cosine distance between projected CLS tokens.
        Student (masked) tries to match teacher (unmasked) → discriminative CLS.
        """
        s = F.normalize(self.student_proj(student_latent[:, 0]), dim=-1)
        t = F.normalize(self.teacher_proj(teacher_latent[:, 0]).detach(), dim=-1)
        return (2.0 - 2.0 * (s * t).sum(dim=-1)).mean()

    def forward(self, imgs):
        # Student: masked encoder → decoder → reconstruction loss
        latent, mask, ids_restore = self.encoder(imgs, masked=True)
        pred = self.decoder(latent, ids_restore)  # (B, N, p²C)
        recon_loss = self._loss(imgs, pred, mask)

        # Teacher: full-image (unmasked) encoder → stable CLS target (no grad)
        if MSN_LOSS_W > 0:
            with torch.no_grad():
                teacher_latent, _, _ = self.teacher(imgs, masked=False)
            cls_loss = self._cls_align_loss(latent, teacher_latent)
        else:
            cls_loss = torch.tensor(0.0, device=imgs.device)

        loss = recon_loss + MSN_LOSS_W * cls_loss
        return loss, pred, mask

    # ------------------------------------------------------------------
    def forward_features(self, imgs: torch.Tensor,
                         return_intermediate: bool = False):
        """
        Downstream inference API (no masking, no decoder).

        Returns:
            cls_token     : (B, D)  — global image representation for VLM / classifier
            patch_tokens  : (B, N, D) — spatial tokens for detection head
            intermediates : list[(B, N, D)] at MULTI_SCALE_IDXS (if requested)
        """
        if return_intermediate:
            out, _, _, intermediates = self.encoder(
                imgs, masked=False, return_intermediate=True)
            return out[:, 0], out[:, 1:], intermediates
        else:
            out, _, _ = self.encoder(imgs, masked=False)
            return out[:, 0], out[:, 1:]

    def _ssim_loss(self, pred_img: torch.Tensor, imgs: torch.Tensor,
                   window_size: int = 11) -> torch.Tensor:
        """Structural similarity loss: 1 - mean SSIM, computed in pixel space."""
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        pad = window_size // 2
        mu_x  = F.avg_pool2d(imgs,           window_size, stride=1, padding=pad)
        mu_y  = F.avg_pool2d(pred_img,       window_size, stride=1, padding=pad)
        mu_x2 = mu_x.pow(2)
        mu_y2 = mu_y.pow(2)
        mu_xy = mu_x * mu_y
        sigma_x2 = F.avg_pool2d(imgs.pow(2),        window_size, stride=1, padding=pad) - mu_x2
        sigma_y2 = F.avg_pool2d(pred_img.pow(2),    window_size, stride=1, padding=pad) - mu_y2
        sigma_xy = F.avg_pool2d(imgs * pred_img,    window_size, stride=1, padding=pad) - mu_xy
        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))
        return 1.0 - ssim_map.mean()

    def _boundary_loss(self, pred_img: torch.Tensor) -> torch.Tensor:
        """
        Anti-blocking loss: penalise pixel discontinuities at patch seam boundaries.
        pred_img : (B, C, H, W) in the model's prediction space.
        """
        p = PATCH_SIZE
        _, _, H, W = pred_img.shape

        # horizontal seams: last row of patch vs first row of next patch
        seam_rows = torch.arange(p - 1, H - 1, p, device=pred_img.device)
        h_loss = (pred_img[:, :, seam_rows, :] -
                  pred_img[:, :, seam_rows + 1, :]).pow(2).mean()

        # vertical seams: last col of patch vs first col of next patch
        seam_cols = torch.arange(p - 1, W - 1, p, device=pred_img.device)
        v_loss = (pred_img[:, :, :, seam_cols] -
                  pred_img[:, :, :, seam_cols + 1]).pow(2).mean()

        return h_loss + v_loss

    def _loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if NORM_PIX_LOSS:
            mean = target.mean(dim=-1, keepdim=True)
            var  = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()

        # pixel-space MSE on masked patches
        mse = F.mse_loss(pred, target, reduction="none").mean(dim=-1)  # (B, N)
        mse = (mse * mask).sum() / (mask.sum() + 1e-8)

        # restore pred to pixel space (undo per-patch normalisation) for spatial losses
        if NORM_PIX_LOSS:
            pred_pixel = pred * (var + 1e-6).sqrt() + mean
        else:
            pred_pixel = pred

        # frequency-domain loss: penalise blurry reconstructions
        # operate in pixel space (undo per-patch norm is complex, so use raw imgs)
        pred_img = self.unpatchify(pred_pixel)
        if FFT_LOSS_W > 0:
            # only on masked regions: upscale mask to pixel space
            m_pix = mask.reshape(mask.shape[0],
                                 IMG_SIZE // PATCH_SIZE,
                                 IMG_SIZE // PATCH_SIZE)
            m_pix = m_pix.unsqueeze(1).repeat_interleave(PATCH_SIZE, dim=2) \
                                       .repeat_interleave(PATCH_SIZE, dim=3)  # (B,1,H,W)
            fft_t = torch.fft.fft2(imgs     * m_pix, norm="ortho")
            fft_p = torch.fft.fft2(pred_img * m_pix, norm="ortho")
            # complex L2: captures both magnitude and phase differences
            fft_loss = (fft_t - fft_p).abs().pow(2).mean()
        else:
            fft_loss = torch.tensor(0.0, device=imgs.device)

        # boundary smoothness loss: suppress patch-seam blocking (pixel space)
        if BOUNDARY_LOSS_W > 0:
            b_loss = self._boundary_loss(pred_img)
        else:
            b_loss = torch.tensor(0.0, device=imgs.device)

        # structural similarity loss (pixel space)
        if SSIM_LOSS_W > 0:
            ssim_loss = self._ssim_loss(pred_img, imgs)
        else:
            ssim_loss = torch.tensor(0.0, device=imgs.device)

        loss = mse + FFT_LOSS_W * fft_loss + BOUNDARY_LOSS_W * b_loss + SSIM_LOSS_W * ssim_loss
        return loss


# ─────────────────────────────────────────────────────────────────────────────
#  Visualisation helper
# ─────────────────────────────────────────────────────────────────────────────
_VIS_MEAN = torch.tensor(IMG_MEAN).view(1, 1, 1, 1)
_VIS_STD  = torch.tensor(IMG_STD).view(1, 1, 1, 1)


def _denorm(t: torch.Tensor) -> torch.Tensor:
    """Undo grayscale normalisation → [0, 1] float tensor."""
    mean = _VIS_MEAN.to(t.device)
    std  = _VIS_STD.to(t.device)
    return (t * std + mean).clamp(0, 1)


@torch.no_grad()
def save_vis(model, vis_imgs: torch.Tensor, epoch: int,
             device: torch.device, result_dir: str):
    """
    Run the MAE on vis_imgs and save a 3-column horizontal strip per sample:
        original  |  masked input  |  reconstruction
    Saved to: result_dir/epoch{NNNN}_sample{NN}.png
    """
    model.eval()
    raw_model = model.module if hasattr(model, "module") else model

    imgs = vis_imgs.to(device)
    with autocast(device_type="cuda"):
        _, pred, mask = model(imgs)

    target = raw_model.patchify(imgs)           # (B, N, p²C) – ImageNet-norm space

    # Convert predictions from per-patch-normalised → ImageNet-norm space
    if NORM_PIX_LOSS:
        pmean    = target.mean(dim=-1, keepdim=True)
        pstd     = (target.var(dim=-1, keepdim=True) + 1e-6).sqrt()
        pred_pix = pred * pstd + pmean
    else:
        pred_pix = pred

    m = mask.unsqueeze(-1)                              # (B, N, 1) – 1 = masked
    recon     = target * (1 - m) + pred_pix * m         # reconstructed patches
    masked_in = target * (1 - m)                        # visible patches only

    imgs_vis   = _denorm(imgs)
    masked_vis = _denorm(raw_model.unpatchify(masked_in))
    recon_vis  = _denorm(raw_model.unpatchify(recon))

    os.makedirs(result_dir, exist_ok=True)
    for i in range(imgs_vis.shape[0]):
        def to_np(t, idx=i):
            # (1, H, W) → (H, W) uint8 grayscale
            return (t[idx, 0].cpu().numpy() * 255).astype(np.uint8)
        strip = np.concatenate([to_np(imgs_vis), to_np(masked_vis), to_np(recon_vis)],
                               axis=1)   # (H, 3*W) grayscale
        fname = os.path.join(result_dir, f"epoch{epoch + 1:04d}_sample{i:02d}.png")
        Image.fromarray(strip, mode="L").save(fname)


# ─────────────────────────────────────────────────────────────────────────────
#  Learning-Rate Schedule  (cosine with linear warmup)
# ─────────────────────────────────────────────────────────────────────────────
def get_lr(epoch: int, base_lr: float, total_epochs: int,
           warmup_epochs: int) -> float:
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def interpolate_pos_embed(pos_embed_ckpt: torch.Tensor,
                          num_patches_new: int) -> torch.Tensor:
    """
    Bicubic-interpolate a saved pos_embed to a different spatial grid size.
    pos_embed_ckpt : (1, N_old+1, D)  — includes the cls token at position 0
    num_patches_new : target number of patches (without cls)
    Returns (1, N_new+1, D)
    """
    num_patches_old = pos_embed_ckpt.shape[1] - 1
    if num_patches_old == num_patches_new:
        return pos_embed_ckpt

    D          = pos_embed_ckpt.shape[-1]
    cls_token  = pos_embed_ckpt[:, :1, :]          # (1, 1, D)
    patch_old  = pos_embed_ckpt[:, 1:, :]          # (1, N_old, D)

    grid_old = int(num_patches_old ** 0.5)
    grid_new = int(num_patches_new ** 0.5)

    patch_old = patch_old.reshape(1, grid_old, grid_old, D).permute(0, 3, 1, 2)  # (1,D,G,G)
    patch_new = F.interpolate(patch_old.float(), size=(grid_new, grid_new),
                              mode="bicubic", align_corners=False)
    patch_new = patch_new.permute(0, 2, 3, 1).reshape(1, -1, D)                 # (1,N_new,D)
    return torch.cat([cls_token, patch_new], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────────────────────
def train(resume: str = "", reset_lr: float = 0.0, total_epochs: int = EPOCHS):
    # ── distributed setup ────────────────────────────────────────────────────
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_dist    = world_size > 1

    if is_dist:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device  = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = (local_rank == 0)

    os.makedirs(CKPT_DIR, exist_ok=True)

    # ── dataset ──────────────────────────────────────────────────────────────
    all_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    assert len(all_paths) > 0, f"No images found in '{DATA_DIR}'"
    # Shuffle with fixed seed so train/val are drawn evenly across time,
    # not split by recording order (which causes temporal distribution shift).
    rng = np.random.default_rng(seed=42)
    all_paths = rng.permutation(all_paths).tolist()
    if is_main:
        print(f"Total images: {len(all_paths)}")

    n_val   = max(1, int(len(all_paths) * VAL_SPLIT))
    n_train = len(all_paths) - n_val
    train_paths, val_paths = all_paths[:n_train], all_paths[n_train:]

    train_ds = IRDataset(train_paths, augment=True)
    val_ds   = IRDataset(val_paths,   augment=False)

    # Fixed samples for periodic visualisation (rank 0 only)
    if is_main:
        n_vis    = min(NUM_VIS, len(val_ds))
        vis_imgs = torch.stack([val_ds[i] for i in range(n_vis)])
    else:
        vis_imgs = None

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                       rank=local_rank, shuffle=True,
                                       drop_last=True) if is_dist else None
    val_sampler   = DistributedSampler(val_ds, num_replicas=world_size,
                                       rank=local_rank, shuffle=False) if is_dist else None

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=train_sampler,
                              shuffle=(train_sampler is None),
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE,
                              sampler=val_sampler,
                              shuffle=False,
                              num_workers=4, pin_memory=True)

    # ── model ────────────────────────────────────────────────────────────────
    model = MaskedAutoencoder().to(device)
    if is_dist:
        model = DDP(model, device_ids=[local_rank])

    if is_main:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {n_params / 1e6:.1f} M")

    # Scale lr with effective batch size (reference: 256)
    eff_lr = BASE_LR * BATCH_SIZE * world_size / 256
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=eff_lr, weight_decay=WEIGHT_DECAY,
                                  betas=(0.9, 0.95))
    scaler = GradScaler(device="cuda")

    # LR schedule state (may be adjusted on resume)
    sched_base_lr = eff_lr
    sched_start   = 0  # epoch offset: LR schedule computed as (epoch - sched_start)

    # ── resume ───────────────────────────────────────────────────────────────
    start_epoch = 0
    if resume and os.path.isfile(resume):
        ckpt      = torch.load(resume, map_location=device)
        raw_model = model.module if is_dist else model
        state     = ckpt["model"]

        # Interpolate pos_embed if the saved grid size differs from current
        enc_patches = raw_model.encoder.patch_embed.num_patches
        dec_patches = raw_model.decoder.num_patches
        for key, n_patches in [("encoder.pos_embed", enc_patches),
                               ("decoder.pos_embed", dec_patches)]:
            if key in state and state[key].shape[1] - 1 != n_patches:
                if is_main:
                    old_n = state[key].shape[1] - 1
                    print(f"Interpolating {key}: {old_n} → {n_patches} patches")
                state[key] = interpolate_pos_embed(state[key], n_patches)

        # strict=False when reset_lr is set (allows architecture changes, e.g. DEC_DEPTH)
        raw_model.load_state_dict(state, strict=(reset_lr == 0.0))
        start_epoch = ckpt["epoch"] + 1

        # Sync teacher with the loaded encoder weights.
        # Old checkpoints (pre-EMA) don't have teacher.* keys, so teacher stays at
        # random-init unless we explicitly copy the loaded encoder into it.
        if not any(k.startswith("teacher.") for k in state):
            raw_model.teacher.load_state_dict(raw_model.encoder.state_dict())
            if is_main:
                print("Teacher weights synced from loaded encoder (old checkpoint detected)")

        if reset_lr > 0:
            # Fresh LR schedule starting from the current epoch
            sched_base_lr = reset_lr * BATCH_SIZE * world_size / 256
            sched_start   = start_epoch
            if is_main:
                print(f"Resumed from epoch {ckpt['epoch']} — LR reset to {reset_lr:.2e} "
                      f"(effective {sched_base_lr:.2e})")
        else:
            optimizer.load_state_dict(ckpt["optimizer"])
            if is_main:
                print(f"Resumed from epoch {ckpt['epoch']}")

    # ── logging (rank 0 only) ────────────────────────────────────────────────
    log_fh = open(LOG_FILE, "a") if is_main else None

    def log(msg: str):
        if not is_main:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        log_fh.write(line + "\n")
        log_fh.flush()

    log(f"Device: {device}  GPUs: {world_size}  Batch/GPU: {BATCH_SIZE}  "
        f"EffBatch: {BATCH_SIZE * world_size}  LR: {sched_base_lr:.2e}  Epochs: {total_epochs}")
    log(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # ── metrics CSV (rank 0 only) ─────────────────────────────────────────────
    if is_main:
        write_header = not os.path.isfile(METRICS_FILE)
        metrics_fh = open(METRICS_FILE, "a")
        if write_header:
            metrics_fh.write("epoch,train_loss,val_loss,lr,elapsed_sec\n")
            metrics_fh.flush()
    else:
        metrics_fh = None

    # ── loop ─────────────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    no_improve    = 0  # early-stopping counter

    for epoch in range(start_epoch, total_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)  # ensures different shuffling per epoch

        # — adjust lr (schedule is relative to sched_start for warm-restart support)
        sched_epoch = epoch - sched_start
        sched_total = total_epochs - sched_start
        lr_now = get_lr(sched_epoch, sched_base_lr, sched_total,
                        max(1, WARMUP_EPOCHS if sched_start == 0 else WARMUP_EPOCHS // 4))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # — train
        model.train()
        t0 = time.time()
        train_loss = 0.0
        for imgs in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                loss, _, _ = model(imgs)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            # EMA teacher update (runs on rank-0 model; teacher lives on same device)
            raw_model = model.module if is_dist else model
            raw_model.update_ema()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # — validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with autocast(device_type="cuda"):
                    loss, _, _ = model(imgs)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        # — sync losses across all ranks
        if is_dist:
            train_t = torch.tensor(train_loss, device=device)
            val_t   = torch.tensor(val_loss,   device=device)
            dist.all_reduce(train_t, op=dist.ReduceOp.AVG)
            dist.all_reduce(val_t,   op=dist.ReduceOp.AVG)
            train_loss = train_t.item()
            val_loss   = val_t.item()

        elapsed = time.time() - t0
        log(f"Epoch [{epoch+1:>3}/{total_epochs}]  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"lr={lr_now:.2e}  t={elapsed:.0f}s")

        if metrics_fh is not None:
            metrics_fh.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{lr_now:.6e},{elapsed:.1f}\n")
            metrics_fh.flush()

        # — periodic visualisation every 10 epochs (rank 0 only)
        if is_main and (epoch + 1) % 10 == 0:
            save_vis(model, vis_imgs, epoch, device, RESULT_DIR)
            log(f"  → saved visualisations to '{RESULT_DIR}/'")

        # — checkpoint: best only, rank 0 only
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            if is_main:
                ckpt_path = os.path.join(CKPT_DIR, "best.pth")
                raw_model = model.module if is_dist else model
                torch.save({
                    "epoch":     epoch,
                    "model":     raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_loss":  val_loss,
                    # teacher weights saved separately so downstream scripts can
                    # load only the encoder without the decoder
                    "encoder":   raw_model.encoder.state_dict(),
                }, ckpt_path)
                log(f"  → saved {ckpt_path}  (val={val_loss:.4f})")
        else:
            no_improve += 1
            if is_main and no_improve == EARLY_STOP_PATIENCE:
                log(f"Early stopping: val loss did not improve for "
                    f"{EARLY_STOP_PATIENCE} epochs. Best val={best_val_loss:.4f}")
            if no_improve >= EARLY_STOP_PATIENCE:
                break

    if log_fh:
        log_fh.close()
    if metrics_fh:
        metrics_fh.close()
    if is_dist:
        dist.destroy_process_group()
    if is_main:
        print("Training finished.")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default="",
                        help="Path to checkpoint to resume from")
    parser.add_argument("--reset_lr", type=float, default=0.0,
                        help="Reset optimizer and restart LR schedule at this value "
                             "(e.g. 5e-5). Also allows architecture changes (strict=False). "
                             "0 = use saved optimizer state and existing schedule.")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"Total training epochs (default: {EPOCHS})")
    args = parser.parse_args()
    train(resume=args.resume, reset_lr=args.reset_lr, total_epochs=args.epochs)
