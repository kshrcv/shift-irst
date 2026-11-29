"""
Learned evidence-token injection (2026-07-28), motivated by Thermo-VL's gated-
residual thermal-token fusion (arXiv 2605.21882): instead of writing
evidence_features.py's numbers as prompt TEXT (shown twice this session --
Phase-1 v1/v2 evidence-grounded runs -- to make trust/skepticism calibration
brittle: softening how much the model should trust one field bled into general
permissiveness, since it's all just words the model reads and reasons about),
project them through a small trainable MLP directly into Qwen3-VL's embedding
space and add the result as a RESIDUAL into the existing image-token positions
(not a new appended token -- see inject_evidence_residual's docstring for why
an inserted token was tried first and rejected). The final MLP layer is zero-
initialized (standard "zero residual" trick, same principle as SPIRIT's
alpha/beta/gamma-initialized-to-0 and Thermo-VL's gate) so the pretrained
model's behavior is exactly unperturbed at the start of training -- verified
byte-exact in verify_evidence_token_splice.py -- and the new signal is learned
in gradually via the same IoU>=0.3 real labels already used for the plain
crop-based LoRA verifier.

This module only builds the encoder + the residual-injection helper. It does
not own the model forward pass -- see finetune_evidence_token_verifier.py,
which manually replicates Qwen3VLModel.forward's internals (image feature
merge, 3D mrope position_ids, deepstack visual embeds), applies the residual
to the fused image-token embeddings, then calls language_model + lm_head +
loss itself. This manual-replication approach was verified byte-exact against
the model's normal forward pass before use (see verify_manual_forward.py) --
required because Qwen3VLModel's forward has no hook point for injecting a
custom residual mid-computation.
"""
import math

import torch
import torch.nn as nn

EVIDENCE_DIM = 9


def evidence_to_vector(ev: dict, include_alt_scores: bool = True) -> torch.Tensor:
    """Normalize evidence_features.py's build_evidence() dict into a fixed
    scalar vector (9-dim by default, scaled so most values land roughly in
    [-3, 3]; 6-dim if include_alt_scores=False, dropping the three rule-based
    alternative-hypothesis heuristic scores -- 2026-07-31 ablation axis
    testing whether those cheap heuristics are actually load-bearing for the
    learned decision, as opposed to just the directly-measured geometry/
    thermal fields)."""
    vals = [
        ev["horizon_relative_px"] / 50.0,
        math.log1p(abs(ev["area_px2"])) / 4.0,
        ev["aspect_ratio"] / 3.0,
        ev["local_contrast"] / 50.0,
        ev["scr"] / 2.0,
        ev["detector_confidence"],
    ]
    if include_alt_scores:
        alt = ev["alternative_scores"]
        vals += [alt["horizon_artifact"], alt["wave_glint"], alt["sensor_noise"]]
    return torch.tensor(vals, dtype=torch.float32)


class EvidenceTokenEncoder(nn.Module):
    """Projects a 9-dim evidence vector into a single embedding-space vector
    (n_tokens=1: one aggregated evidence residual per candidate, not per-pixel
    -- unlike Thermo-VL's spatially-aligned per-patch thermal tokens, our
    evidence is a single scalar summary of the whole candidate, so one token
    is the natural granularity, kept minimal for this first validation pass).
    Final layer is zero-initialized: initial output is exactly 0 (so the
    residual starts as a pure no-op), but gradients still flow into this
    layer's weights from step 1 -- zero *weight* value does not zero the
    *gradient* of a linear layer; only a separate multiplicative gate
    initialized to 0 on top of an already-zero output would create a dead
    zone, which is why this module does NOT also apply a learned scale."""

    def __init__(self, hidden_size: int, n_tokens: int = 1, mlp_dim: int = 128, evidence_dim: int = EVIDENCE_DIM):
        super().__init__()
        self.n_tokens = n_tokens
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(evidence_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, n_tokens * hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, ev_vec: torch.Tensor) -> torch.Tensor:
        # ev_vec: (batch, EVIDENCE_DIM) -> (batch, n_tokens, hidden_size)
        out = self.mlp(ev_vec)
        return out.view(ev_vec.shape[0], self.n_tokens, self.hidden_size)


def inject_evidence_residual(fused_embeds, image_mask, ev_token_embed):
    """Add ev_token_embed (batch=1, n_tokens, hidden) as a residual into
    EXISTING image-token positions (image_mask: bool, same shape as
    fused_embeds, from get_placeholder_mask). For n_tokens=1 (the default,
    used throughout this project until the 2026-07-31 n_tokens ablation),
    the single vector is broadcast identically to every image-token position.
    For n_tokens>1, each image-token position gets one of the n_tokens
    vectors round-robin (position i in image-token order gets token i %
    n_tokens) -- gives the encoder more representational capacity to encode
    distinct aspects of the evidence (e.g. spatial vs thermal) without
    changing the injection mechanism's core no-op-at-init property.

    This does NOT change sequence length -- an earlier version inserted a
    brand-new token instead, which was rejected: inserting a token shifts
    mrope position_ids for everything downstream (RoPE depends on absolute
    position), so even a zero-valued inserted token is not a true no-op --
    confirmed empirically (loss changed from 2.368 to 2.951 despite a
    zero-init encoder). Adding a residual into existing tokens -- the actual
    pattern Thermo-VL/SPIRIT use (gated residual into the existing RGB/
    thermal token stream, never a new token) -- gives an exact no-op at init
    instead: fused_embeds is provably byte-identical to the no-evidence
    baseline, since sequence length, attention_mask, and position_ids are
    completely untouched.
    """
    mask2d = image_mask[..., 0]  # (batch, seq) bool
    n_tokens = ev_token_embed.shape[1]
    out = fused_embeds.clone()
    idx = mask2d[0].nonzero(as_tuple=True)[0]
    n_img = idx.shape[0]
    assign = torch.arange(n_img, device=out.device) % n_tokens
    add = ev_token_embed[0, assign, :].to(out.dtype)
    out[0, idx, :] = out[0, idx, :] + add
    return out
