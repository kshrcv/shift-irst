"""
train_ir_vlm.py — IR Domain Adaptation for Qwen3-VL
======================================================
EO→IR 도메인 전이: 우리가 사전학습한 IR MAE 인코더를 Qwen3-VL LLM에 연결.

Architecture
  IR image (1ch, 320×320)
    → IR MAE Encoder (pretrained ViT-B, 768-dim, frozen in Stage 1)
    → Spatial Pool (1600 → N_VIS tokens, to match Qwen processor's token count)
    → Projection MLP (768 → 5120, Qwen LLM hidden dim)
    → [optional deepstack] intermediate features at 3 encoder layers
    → Qwen3-VL LLM (frozen in Stage 1, LoRA in Stage 2)
    → JSON scene description
    

Stages
  Stage 1 — projection only (fast, ~20 epochs): encoder + LLM frozen
  Stage 2 — LoRA fine-tune: encoder top layers + LLM q/v_proj LoRA r=16

Data
  vlm_desc/*.txt  →  (IR image path, JSON target) pairs
  이미 생성된 5,871개 중 JSON 포함 ~4,100개를 학습에 사용

Usage
  Stage 1 (projection pre-training):
    python train_ir_vlm.py --stage 1 --epochs 20 --lr 1e-4

  Stage 2 (LoRA fine-tune):
    python train_ir_vlm.py --stage 2 --epochs 20 --lr 5e-5 \
        --proj_ckpt checkpoints/ir_vlm/best_stage1.pth

  Eval only:
    python train_ir_vlm.py --eval --proj_ckpt checkpoints/ir_vlm/best_stage1.pth
"""

import os
import re
import sys
import json
import math
import time
import random
import argparse
import textwrap
from pathlib import Path
from datetime import timedelta

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast

# ─────────────────────────────────────────────────────────────────────────────
#  Hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────
QWEN_CKPT    = ("~/.cache/huggingface/hub/"
                "models--Qwen--Qwen3-VL-32B-Thinking/snapshots/"
                "7edd10ffd1196091948fb245ff63e406ccb2d4d1")
MAE_CKPT     = "checkpoints/best.pth"   # ViT-B, patch8, 320×320, sobel included

DATA_DIR     = "infrared"          # 100k IR images
CACHE_DIR    = "vlm_desc"          # scene JSON cache
OUT_DIR      = "checkpoints/ir_vlm"

IR_IMG_SIZE  = 320                 # IR encoder input resolution
IR_PATCH     = 8                   # IR encoder patch size  → 40×40 = 1600 patches
ENC_DIM      = 768                 # IR encoder embed dim (ViT-B)
LLM_DIM      = 5120                # Qwen3-VL LLM hidden dim

# Qwen vision encoder params (for token count calculation)
QWEN_PATCH   = 16                  # Qwen visual patch_size
QWEN_MERGE   = 2                   # Qwen spatial_merge_size
# For 320×320: H=W=20 patches, T=1 → merged tokens = 20*20//4 = 100
N_VIS_TOKENS = (IR_IMG_SIZE // QWEN_PATCH // QWEN_MERGE) ** 2   # 100

# IR encoder intermediate layers for deepstack (layers 3,6,9 of 12)
DEEPSTACK_LAYERS = [3, 6, 9]

IMAGE_TOKEN_ID   = 151655   # <|image_pad|>
VISION_START_ID  = 151652   # <|vision_start|>
VISION_END_ID    = 151653   # <|vision_end|>

MAX_TEXT_LEN     = 512      # max tokens for answer
BATCH_SIZE       = 1        # 32B model requires small batch
GRAD_ACCUM       = 8        # effective batch = 8

LORA_R           = 16              # Default LoRA rank; override with --lora_r
LORA_ALPHA       = 32
LORA_TARGET      = ["q_proj", "v_proj"]   # LLM attention layers
EARLY_STOPPING_PATIENCE = 5        # Epochs without improvement before stop

SYSTEM_PROMPT = textwrap.dedent("""\
    You are an expert maritime scene analyst specializing in infrared (IR) thermal imagery analysis.

    IR Interpretation Guide (brightness ~ relative temperature, measured on this camera's actual footage):
    - Sky is DARKEST (coldest, pixel value ~20-60/255): cold upper atmosphere, especially at night
    - Water (sea) is MEDIUM-GRAY (~120-150/255): warmer than sky, textured by waves, NOT dark
    - Vessels/thermal targets are BRIGHTEST (~180-255/255), distinctly brighter than the surrounding
      sea: engine/machinery heat and warm metal hulls stand out as compact bright blobs
    - Land/coast structures vary (can be bright from stored solar heat, or dark if cold rock/ice)
    - Horizons are clear thermal boundaries between darker sky (top) and medium-gray sea (bottom)
    - A bright region is a genuine vessel candidate only if it is a COMPACT, roughly blob-shaped
      hotspot clearly brighter than the local sea background — NOT a thin structure spanning most
      of the image width (that is usually the horizon line itself, a cable, or a wave-glint streak)

    Scene Types in IR:
    - "open_sea": Medium-gray water expanse, minimal land, horizon visible
    - "coastal": Mixed bright/dark land shapes + medium-gray water, clear horizon
    - "harbour": Clustered thermal signatures, complex structure, thermal debris
    - "river": Narrow channel through terrain
    - "unknown": Indeterminate or insufficient context

    Instructions:
    1. Locate the horizon line (thermal boundary between darker sky and medium-gray sea)
    2. Classify scene based on water/land thermal contrast and spatial layout
    3. Identify thermal regions: sky (darkest, top), sea (medium-gray), coast/land (variable)
    4. Locate thermal signatures as vessel candidates: compact bright blobs distinctly brighter
       than the medium-gray sea around them. Do not report the horizon line, cables/wires, cloud
       glare, or terrain edges as vessels even if bright — vessels are compact, not elongated/linear.
    5. Respond ONLY with valid JSON (no markdown, no prose, no explanations)
    
    JSON schema:
    {
      "horizon_y": float (0-1, normalised y of horizon line, 0=top, 1=bottom),
      "scene": string (MUST be one of: "open_sea", "coastal", "harbour", "river", "unknown"),
      "conditions": string (brief description: e.g., "clear thermal contrast", "low visibility", "dense thermal signatures"),
      "regions": {
        "sky":   [x1,y1,x2,y2] or null (dark upper region),
        "sea":   [x1,y1,x2,y2] or null (very dark water region),
        "coast": [x1,y1,x2,y2] or null (bright thermal region, not land only),
        "land":  [x1,y1,x2,y2] or null (bright terrain, inland area)
      },
      "vessels": [
        {"id": int, "bbox": [x1,y1,x2,y2], "identity": string (e.g., "thermal_signature_1"), "note": string}
      ]
    }
    
    All coordinates normalised [0,1]. Start response immediately with '{', no preamble.
""")

USER_PROMPT = """\
Analyze this IR thermal maritime image. Identify the horizon line (thermal boundary), classify the scene type, and locate thermal regions and vessel signatures. Respond ONLY with JSON."""


# ─────────────────────────────────────────────────────────────────────────────
#  IR MAE Encoder loader
# ─────────────────────────────────────────────────────────────────────────────
def load_ir_encoder(ckpt_path: str, device="cpu"):
    """Load pretrained IR MAE encoder from checkpoint."""
    sys.path.insert(0, str(Path(__file__).parent))
    from train_mim_foundation import MAEEncoder, IMG_SIZE, PATCH_SIZE, IN_CHANNELS, \
        EMBED_DIM, ENC_DEPTH, NUM_HEADS, MLP_RATIO

    encoder = MAEEncoder(
        img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_channels=IN_CHANNELS,
        embed_dim=EMBED_DIM, depth=ENC_DEPTH, num_heads=NUM_HEADS,
        mlp_ratio=MLP_RATIO
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    # Keep only encoder.* keys, strip 'encoder.' prefix
    enc_state = {k[len("encoder."):]: v for k, v in state.items()
                 if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(enc_state, strict=True)
    print(f"IR encoder loaded  missing={missing}  unexpected={unexpected}")
    print(f"  epoch={ckpt.get('epoch','?')}  val_loss={ckpt.get('val_loss','?'):.4f}")
    return encoder


# ─────────────────────────────────────────────────────────────────────────────
#  IR Vision Adapter
# ─────────────────────────────────────────────────────────────────────────────
class IRVisionAdapter(nn.Module):
    """
    Connects pretrained IR MAE encoder to Qwen3-VL's LLM token space.

    Input  : (B, 1, H, W) IR grayscale image
    Output : pooler_output  (B × N_VIS, LLM_DIM)  — final projected tokens
             deepstack       list of 3 × (B × N_VIS, LLM_DIM) — intermediate
    """

    def __init__(self, ir_encoder: nn.Module,
                 enc_dim: int = ENC_DIM,
                 llm_dim: int = LLM_DIM,
                 n_vis: int = N_VIS_TOKENS):
        super().__init__()
        self.ir_encoder = ir_encoder
        self.n_vis = n_vis

        # Final projection (768 → 5120)
        self.proj_final = nn.Sequential(
            nn.LayerNorm(enc_dim),
            nn.Linear(enc_dim, llm_dim, bias=False),
        )

        # Deepstack projections (one per intermediate layer)
        self.proj_ds = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(enc_dim),
                nn.Linear(enc_dim, llm_dim, bias=False),
            )
            for _ in DEEPSTACK_LAYERS
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Adaptive average pool to N_VIS tokens.
        tokens: (B, N_patches, D) where N_patches = 1600 (40×40)
        returns: (B, N_VIS, D)  where N_VIS = 100 (10×10)
        """
        B, N, D = tokens.shape
        grid = int(N ** 0.5)                          # 40
        out_grid = int(self.n_vis ** 0.5)             # 10
        # Reshape to spatial: (B, grid, grid, D)
        tokens = tokens.view(B, grid, grid, D).permute(0, 3, 1, 2)  # (B, D, 40, 40)
        tokens = F.adaptive_avg_pool2d(tokens, (out_grid, out_grid))  # (B, D, 10, 10)
        tokens = tokens.permute(0, 2, 3, 1).reshape(B, -1, D)        # (B, 100, D)
        return tokens

    def forward(self, ir_imgs: torch.Tensor, image_grid_thw=None):
        """
        ir_imgs  : (B, 1, H, W) float tensor
        Returns a dict with:
          pooler_output    : list of B tensors, each (N_VIS, LLM_DIM)
          deepstack_features: list of 3 tensors, each (B*N_VIS, LLM_DIM)
        """
        # Keep input dtype aligned with IR encoder weights (fixes bf16/fp32 conv mismatch).
        enc_dtype = next(self.ir_encoder.parameters()).dtype
        if ir_imgs.dtype != enc_dtype:
            ir_imgs = ir_imgs.to(dtype=enc_dtype)

        # Forward through IR encoder (no masking, with intermediate features)
        tokens, _mask, _ids, intermediates = self.ir_encoder(
            ir_imgs, masked=False, return_intermediate=True
        )
        # tokens: (B, N+1, 768)  — CLS + patches
        # intermediates: list of 4 tensors at MULTI_SCALE_IDXS [3,6,9,11]
        # We use indices 0,1,2 → layers 3,6,9 for deepstack

        patch_tokens = tokens[:, 1:, :]          # (B, 1600, 768)  strip CLS

        # Pool to N_VIS tokens
        pooled = self._pool_tokens(patch_tokens)  # (B, 100, 768)

        # Final projection
        final_feat = self.proj_final(pooled)       # (B, 100, 5120)

        # Split into per-image list for Qwen compatibility
        B = final_feat.shape[0]
        pooler_output = [final_feat[i] for i in range(B)]  # list of (100, 5120)

        # Deepstack projections
        ds_feats = []
        for j, proj in enumerate(self.proj_ds):
            if j < len(intermediates):
                # intermediates already have CLS stripped (see MAEEncoder.forward)
                ds_tok = self._pool_tokens(intermediates[j])              # (B,100,768)
            else:
                ds_tok = pooled
            ds_feat = proj(ds_tok).reshape(B * self.n_vis, -1)          # (B*100, 5120)
            ds_feats.append(ds_feat)

        return pooler_output, ds_feats


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────────────────────
def _extract_json(text: str) -> str | None:
    """Extract first valid JSON object from text."""
    # Try Parsed JSON section first
    m = re.search(r'--- Parsed JSON ---\s*(\{.*?\})\s*(?:---|$)', text, re.DOTALL)
    if m:
        json_str = m.group(1).strip()
        # Try to parse it - it might be prettified JSON with many nested braces
        # Use a brace-counting approach if simple parse fails
        try:
            json.loads(json_str)
            return json_str
        except json.JSONDecodeError:
            # Try to find matching braces starting from first {
            idx = text.find('--- Parsed JSON ---')
            if idx >= 0:
                idx = text.find('{', idx)
                if idx >= 0:
                    brace_count = 0
                    end_idx = idx
                    for i in range(idx, len(text)):
                        if text[i] == '{':
                            brace_count += 1
                        elif text[i] == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_idx = i + 1
                                break
                    json_str = text[idx:end_idx].strip()
                    try:
                        json.loads(json_str)
                        return json_str
                    except json.JSONDecodeError:
                        pass
    
    # Fallback: find largest { ... } that contains horizon_y
    m = re.search(r'(\{[^{}]*"horizon_y".*?\})', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    
    return None


class IRVLMDataset(Dataset):
    """(IR image, JSON scene description) pairs."""

    # Normalisation matching IR encoder training
    IMG_MEAN = [0.5]
    IMG_STD  = [0.5]

    def __init__(self, pairs: list[tuple[str, str]]):
        """pairs: list of (image_path, json_str)"""
        self.pairs = pairs
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((IR_IMG_SIZE, IR_IMG_SIZE),
                              interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(self.IMG_MEAN, self.IMG_STD),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, json_str = self.pairs[idx]
        img = Image.open(img_path).convert("L")   # 1-channel IR
        ir_tensor = self.transform(img)             # (1, 320, 320)
        return ir_tensor, json_str


def load_pairs(data_dir: str, cache_dir: str) -> list[tuple[str, str]]:
    """Build (image_path, json_str) pairs from vlm_desc/*.txt files."""
    pairs = []
    skipped = 0
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith("_desc.txt"):
            continue
        stem = fname[:-len("_desc.txt")]
        img_path = os.path.join(data_dir, f"{stem}.jpg")
        if not os.path.isfile(img_path):
            skipped += 1
            continue
        txt_path = os.path.join(cache_dir, fname)
        with open(txt_path, encoding="utf-8") as f:
            text = f.read()
        json_str = _extract_json(text)
        if json_str is None:
            skipped += 1
            continue
        # Validate JSON parseable
        try:
            json.loads(json_str)
        except json.JSONDecodeError:
            skipped += 1
            continue
        pairs.append((img_path, json_str))

    print(f"Dataset  total={len(pairs)}  skipped={skipped}")
    return pairs


def load_pairs_from_stems(stems_path: str, data_dir: str = "infrared", cache_dir: str = "vlm_desc") -> list[tuple[str, str]]:
    """Load pairs from a stems text file (one stem per line).
    
    Format: each line is an image stem (without .jpg extension).
    Example: 000001\\n000002\\n...
    
    This function loads the stem list and reads corresponding JSON from cache_dir.
    """
    pairs = []
    skipped = 0
    with open(stems_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stem = line.strip()
            if not stem:
                continue
            img_path = os.path.join(data_dir, f"{stem}.jpg")
            
            if not os.path.isfile(img_path):
                skipped += 1
                continue
            
            txt_path = os.path.join(cache_dir, f"{stem}_desc.txt")
            if not os.path.isfile(txt_path):
                skipped += 1
                continue
            
            with open(txt_path, encoding="utf-8") as tf:
                text = tf.read()
            
            json_str = _extract_json(text)
            if json_str is None:
                skipped += 1
                continue
            
            try:
                json.loads(json_str)
            except json.JSONDecodeError:
                skipped += 1
                continue
            
            pairs.append((img_path, json_str))
    
    print(f"Dataset  total={len(pairs)}  skipped={skipped}  (from {stems_path})")
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
#  Qwen3-VL loader  (quantised for training)
# ─────────────────────────────────────────────────────────────────────────────
def load_qwen(ckpt_path: str, quantize: str = "4bit"):
    """Load Qwen3-VL in quantised mode for training."""
    from transformers import (AutoProcessor,
                               Qwen3VLForConditionalGeneration,
                               BitsAndBytesConfig)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
    except Exception:
        pass
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    processor = AutoProcessor.from_pretrained(ckpt_path, trust_remote_code=True)

    bnb_cfg = None
    if quantize == "4bit":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif quantize == "8bit":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    print(f"Qwen3-VL loaded  quantize={quantize}")
    return model, processor


# ─────────────────────────────────────────────────────────────────────────────
#  Monkey-patch Qwen3VLModel.get_image_features
# ─────────────────────────────────────────────────────────────────────────────
def patch_model(model, ir_adapter: IRVisionAdapter):
    """
    Replace model.model.get_image_features with our IR adapter.
    The original function runs Qwen's visual ViT; ours runs the IR MAE encoder.

    We store the IR image tensor in model.model._ir_batch before each forward call.
    """
    from transformers.modeling_outputs import BaseModelOutput

    inner = model.model   # Qwen3VLModel

    def patched_get_image_features(pixel_values, image_grid_thw=None, **kwargs):
        """Custom get_image_features using IR adapter."""
        ir_imgs = inner._ir_batch   # (B, 1, H, W)  set before forward()
        if ir_imgs is None:
            raise RuntimeError("_ir_batch not set before forward()")

        pooler_output, ds_feats = ir_adapter(ir_imgs, image_grid_thw)

        # Qwen3VLModel.get_image_features splits pooler_output by image
        # We already return a list[tensor] (one tensor per image) so no split needed.
        # deepstack_features elements: each (B*N_VIS, LLM_DIM) — concatenated across images

        # Must return BaseModelOutputWithDeepstackFeatures compatible object.
        # We use a plain namespace to avoid importing the private class.
        class _Output:
            pass
        out = _Output()
        out.pooler_output      = pooler_output   # list of (N_VIS, LLM_DIM)
        out.deepstack_features = ds_feats        # list of 3 × (B*N_VIS, LLM_DIM)
        return out

    inner.get_image_features = patched_get_image_features
    inner._ir_batch = None
    print("Qwen3VLModel.get_image_features patched with IR adapter")


def _set_ir_batch(model, ir_imgs: torch.Tensor):
    """Set patched _ir_batch for both plain Qwen model and PEFT-wrapped model."""
    # Plain model path
    if hasattr(model, "model") and hasattr(model.model, "_ir_batch"):
        model.model._ir_batch = ir_imgs
        return

    # PEFT path
    base = None
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
        except Exception:
            base = None
    if base is None and hasattr(model, "base_model"):
        base = model.base_model

    if base is not None:
        if hasattr(base, "model") and hasattr(base.model, "_ir_batch"):
            base.model._ir_batch = ir_imgs
            return
        if hasattr(base, "_ir_batch"):
            base._ir_batch = ir_imgs
            return

    raise RuntimeError("Cannot set _ir_batch: patched Qwen model not found")


# ─────────────────────────────────────────────────────────────────────────────
#  Build chat prompt  (tokenised input_ids with image tokens)
# ─────────────────────────────────────────────────────────────────────────────
def build_inputs(processor, device, json_target: str):
    """
    Build tokenised inputs for one training example.
    Returns input_ids and labels tensors (labels=-100 for prompt tokens).

    We insert a fixed block of N_VIS <|image_pad|> tokens surrounded by
    vision_start / vision_end, matching what Qwen's processor would generate
    for a 320×320 image (100 merged tokens → 100 image pads after merge).

    Note: N_VIS_TOKENS is computed as (320/16/2)^2 = 100 (matching Qwen's
    patch_size=16 and spatial_merge_size=2 for a 320×320 input).
    """
    tok = processor.tokenizer

    # ── Build prompt text ────────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": [
            {"type": "image"},          # placeholder
            {"type": "text", "text": USER_PROMPT},
        ]},
        {"role": "assistant", "content": json_target},
    ]

    # Use processor.apply_chat_template to get the full token sequence
    # We need to create a dummy image to let processor compute image_grid_thw.
    # We pass a 320×320 dummy; the actual visual features come from IR adapter.
    dummy_rgb = Image.new("RGB", (IR_IMG_SIZE, IR_IMG_SIZE), color=128)

    inputs = processor(
        text=[processor.apply_chat_template(messages,
                                            tokenize=False,
                                            add_generation_prompt=False)],
        images=[dummy_rgb],
        return_tensors="pt",
        padding=True,
    )
    input_ids      = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values   = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")

    if pixel_values is not None:
        pixel_values = pixel_values.to(device)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device)

    # ── Build labels: -100 for prompt, target ids for answer ─────────────────
    # Find start of assistant turn (after last <|im_start|>assistant\n)
    assist_tokens = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    ids_list = input_ids[0].tolist()
    start_answer = -1
    for i in range(len(ids_list) - len(assist_tokens), -1, -1):
        if ids_list[i:i + len(assist_tokens)] == assist_tokens:
            start_answer = i + len(assist_tokens)
            break

    labels = input_ids.clone()
    if start_answer > 0:
        labels[0, :start_answer] = -100   # mask prompt

    return input_ids, attention_mask, pixel_values, image_grid_thw, labels


# ─────────────────────────────────────────────────────────────────────────────
#  LoRA setup (Stage 2)
# ─────────────────────────────────────────────────────────────────────────────
def apply_lora(model, ir_encoder: nn.Module, lora_r: int = LORA_R):
    """Add LoRA to LLM q/v_proj and unfreeze top encoder layers."""
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        print("peft not installed — skipping LoRA (pip install peft)")
        return model

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,  # Dynamic rank from argument
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET,
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Unfreeze top 4 encoder layers (blocks 8-11)
    for name, param in ir_encoder.named_parameters():
        blk_match = re.match(r"blocks\.(\d+)\.", name)
        if blk_match and int(blk_match.group(1)) >= 8:
            param.requires_grad_(True)
        elif "norm" in name:
            param.requires_grad_(True)

    return model


def _unique_trainable_params(*modules_or_param_lists):
    """Collect trainable params and remove duplicates by object id."""
    seen = set()
    out = []
    for item in modules_or_param_lists:
        if item is None:
            continue
        params = item
        if isinstance(item, nn.Module):
            params = item.parameters()
        for p in params:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def _format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return str(timedelta(seconds=seconds))


# ─────────────────────────────────────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)

    def log(msg: str):
        print(msg, flush=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    if args.data:
        if args.data.endswith('.txt'):
            # Load from stems file
            pairs = load_pairs_from_stems(args.data, data_dir=DATA_DIR, cache_dir=CACHE_DIR)
        else:
            # Assume it's a directory or other format (fallback to default)
            pairs = load_pairs(DATA_DIR, CACHE_DIR)
    else:
        pairs = load_pairs(DATA_DIR, CACHE_DIR)
    random.seed(42)
    random.shuffle(pairs)
    n_val  = max(1, int(len(pairs) * 0.1))
    val_pairs   = pairs[:n_val]
    train_pairs = pairs[n_val:]
    log(f"Train={len(train_pairs)}  Val={n_val}")

    train_ds = IRVLMDataset(train_pairs)
    val_ds   = IRVLMDataset(val_pairs)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

    # ── Load IR encoder ───────────────────────────────────────────────────────
    ir_encoder = load_ir_encoder(args.mae_ckpt).to(device)
    ir_encoder.eval()
    for p in ir_encoder.parameters():
        p.requires_grad_(False)   # freeze for Stage 1

    # ── Load Qwen3-VL ─────────────────────────────────────────────────────────
    log("Loading Qwen3-VL weights... (one-time warmup can take a few minutes)")
    qwen_model, processor = load_qwen(QWEN_CKPT, quantize=args.quantize)
    log("Qwen3-VL ready. Starting training loop soon.")
    qwen_model.eval()
    for p in qwen_model.parameters():
        p.requires_grad_(False)   # freeze for Stage 1

    # ── IR adapter ────────────────────────────────────────────────────────────
    ir_adapter = IRVisionAdapter(ir_encoder).to(device)

    # Load projection checkpoint if resuming / Stage 2
    if args.proj_ckpt and os.path.isfile(args.proj_ckpt):
        state = torch.load(args.proj_ckpt, map_location=device, weights_only=True)
        ir_adapter.load_state_dict(state["adapter"], strict=False)
        log(f"Loaded projection from {args.proj_ckpt}")

    # Patch visual encoder
    patch_model(qwen_model, ir_adapter)

    # ── Stage 2: apply LoRA ───────────────────────────────────────────────────
    if args.stage == 2:
        qwen_model = apply_lora(qwen_model, ir_encoder, lora_r=args.lora_r)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    trainable_params = _unique_trainable_params(ir_adapter)
    if args.stage == 2:
        # ir_encoder is already part of ir_adapter; dedupe avoids duplicate optimizer params.
        trainable_params = _unique_trainable_params(ir_adapter, qwen_model)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    n_steps = math.ceil(len(train_dl) / GRAD_ACCUM) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=args.lr * 0.1)
    scaler = GradScaler("cuda")

    best_val = float("inf")
    best_epoch = 0
    patience_counter = 0
    log(f"\n=== Stage {args.stage} training  epochs={args.epochs}  lr={args.lr}  lora_r={args.lora_r} ===")
    log(f"Early stopping patience={args.patience}  log_every={args.log_every} steps\n")

    for epoch in range(1, args.epochs + 1):
        ir_adapter.train()
        if args.stage == 2:
            qwen_model.train()
            ir_encoder.train()

        t0 = time.time()
        step_t0 = t0
        total_loss = 0.0
        opt.zero_grad()

        for step, (ir_imgs, json_strs) in enumerate(train_dl, 1):
            ir_imgs = ir_imgs.to(device, dtype=torch.bfloat16)

            input_ids, attn_mask, pixel_values, img_grid_thw, labels = \
                build_inputs(processor, device, json_strs[0])

            # Store IR batch for patched get_image_features (plain/PEFT both supported)
            _set_ir_batch(qwen_model, ir_imgs)

            with autocast("cuda", dtype=torch.bfloat16):
                outputs = qwen_model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    pixel_values=pixel_values,       # dummy (patched)
                    image_grid_thw=img_grid_thw,
                    labels=labels,
                )
                loss = outputs.loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_dl):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                opt.zero_grad()

            total_loss += loss.item() * GRAD_ACCUM
            if step == 1 or step % args.log_every == 0 or step == len(train_dl):
                elapsed = time.time() - step_t0
                steps_done = step
                sec_per_step = elapsed / max(steps_done, 1)
                eta_sec = sec_per_step * (len(train_dl) - step)
                log(f"  ep{epoch} step{step}/{len(train_dl)}  "
                    f"loss={total_loss/step:.4f}  "
                    f"lr={scheduler.get_last_lr()[0]:.2e}  "
                    f"eta={_format_eta(eta_sec)}")

        # ── Validation ────────────────────────────────────────────────────────
        ir_adapter.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ir_imgs, json_strs in val_dl:
                ir_imgs = ir_imgs.to(device, dtype=torch.bfloat16)
                input_ids, attn_mask, pixel_values, img_grid_thw, labels = \
                    build_inputs(processor, device, json_strs[0])
                _set_ir_batch(qwen_model, ir_imgs)
                outputs = qwen_model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=img_grid_thw,
                    labels=labels,
                )
                val_loss += outputs.loss.item()

        val_loss /= len(val_dl)
        dt = time.time() - t0
        log(f"Epoch {epoch}/{args.epochs}  "
            f"train={total_loss/len(train_dl):.4f}  val={val_loss:.4f}  {dt:.0f}s")

        # Save best and check early stopping
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience_counter = 0
            ckpt = {
                "epoch": epoch,
                "val_loss": val_loss,
                "stage": args.stage,
                "adapter": ir_adapter.state_dict(),
            }
            torch.save(ckpt, os.path.join(OUT_DIR, f"best_stage{args.stage}.pth"))
            log(f"  → saved best  val_loss={val_loss:.4f}  patience_reset")
        else:
            patience_counter += 1
            log(f"  ⚠ no improvement  patience={patience_counter}/{args.patience}")
            if args.patience > 0 and patience_counter >= args.patience:
                log(f"  ⛔ Early stopping triggered at epoch {epoch}")
                break

    log(f"\nTraining done.  best_val={best_val:.4f} at epoch {best_epoch}")


# ─────────────────────────────────────────────────────────────────────────────
#  Inference / Eval
# ─────────────────────────────────────────────────────────────────────────────
def infer_single(model, processor, ir_adapter, ir_img_path: str, device,
                 max_new_tokens: int = 512):
    """Run IR-adapted VLM on a single IR image and return JSON string."""
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((IR_IMG_SIZE, IR_IMG_SIZE), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    img_pil = Image.open(ir_img_path).convert("L")
    ir_tensor = tf(img_pil).unsqueeze(0).to(device, dtype=torch.bfloat16)  # (1,1,320,320)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": [
            {"type": "image"},
            {"type": "text", "text": USER_PROMPT},
        ]},
    ]
    dummy_rgb = Image.new("RGB", (IR_IMG_SIZE, IR_IMG_SIZE), color=128)
    inputs = processor(
        text=[processor.apply_chat_template(messages,
                                            tokenize=False,
                                            add_generation_prompt=True)],
        images=[dummy_rgb],
        return_tensors="pt",
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}

    _set_ir_batch(model, ir_tensor)
    ir_adapter.eval()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    answer = processor.tokenizer.decode(
        out_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return answer


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Ensure real-time logs even when launched via conda run / pipes.
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="IR→VLM domain adaptation training")
    ap.add_argument("--stage",      type=int,   default=1, choices=[1, 2],
                    help="1=projection only  2=projection+LoRA")
    ap.add_argument("--epochs",     type=int,   default=20)
    ap.add_argument("--lr",         type=float, default=1e-4)
    ap.add_argument("--lora_r",     type=int,   default=LORA_R,
                    help="LoRA rank for Stage 2 (default 16)")
    ap.add_argument("--patience",   type=int,   default=EARLY_STOPPING_PATIENCE,
                    help="early stopping patience (0=disable)")
    ap.add_argument("--data",       default=None,
                    help="JSONL file with curated dataset (image_path, json_str pairs)")
    ap.add_argument("--mae_ckpt",   default=MAE_CKPT)
    ap.add_argument("--proj_ckpt",  default=None,
                    help="projection checkpoint to resume from")
    ap.add_argument("--quantize",   default="4bit",
                    choices=["4bit", "8bit", "none"])
    ap.add_argument("--log_every",  type=int, default=20,
                    help="학습 진행 로그 출력 주기(step 단위)")
    ap.add_argument("--eval",       action="store_true",
                    help="run eval on a few val samples instead of training")
    ap.add_argument("--img",        default=None,
                    help="path to single IR image for inference")
    args = ap.parse_args()

    if args.img:
        # Single image inference
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ir_encoder = load_ir_encoder(args.mae_ckpt).to(device)
        ir_adapter = IRVisionAdapter(ir_encoder).to(device)
        if args.proj_ckpt and os.path.isfile(args.proj_ckpt):
            state = torch.load(args.proj_ckpt, map_location=device, weights_only=True)
            ir_adapter.load_state_dict(state["adapter"], strict=False)
        model, processor = load_qwen(QWEN_CKPT, quantize=args.quantize)
        patch_model(model, ir_adapter)
        answer = infer_single(model, processor, ir_adapter, args.img, device)
        print(answer)
        return

    if args.eval:
        args.epochs = 0  # skip training loop
        # TODO: separate eval loop
        print("Eval mode — set --img for single image inference")
        return

    train(args)


if __name__ == "__main__":
    main()
