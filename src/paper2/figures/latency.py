"""Inference cost of the verifier (reviewer item, 2026-11-17).
External model (fold -1), batch 1, bf16, one RTX 6000 Blackwell. Times per candidate: input building (crops already
rendered, tokenisation) and the forward pass to the yes/no logits, for the gated input (evidence if n_sig <= 65).
Candidates per frame from the manifest (YU-IR1K: all candidates of the frame; YU-IRX: labelled proposals).
  CUDA_VISIBLE_DEVICES=0 python paper2/figures/latency.py -> results/paper2/latency.txt
"""
import collections, json, random, sys, time
import numpy as np
import torch
from torch.amp import autocast
sys.path.insert(0, ".")
import finetune_far_vlm_cv as cv  # noqa: E402
from finetune_far_vlm import CKPT  # noqa: E402
from train_ir_vlm import apply_lora, load_qwen  # noqa: E402

rows = [json.loads(l) for l in open(cv.OUT_M)]
random.seed(0)
sample = random.sample([r for r in rows if r["data"] == "moredb"], 150) + random.sample([r for r in rows if r["data"] == "ir1000"], 150)
dev = torch.device("cuda")
model, processor = load_qwen(CKPT, quantize="none")
apply_lora(model, torch.nn.Module(), lora_r=16)
model.load_state_dict(torch.load("checkpoints/far_vlm_cv/fold-1/lora.pt", map_location="cpu"), strict=False)
model.eval()
tb, tf, ntok = [], [], []
with torch.no_grad():
    for i, r in enumerate(sample):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        inp, _ = cv.build_inputs(processor, dev, r, None if r["npix"] <= 65 else "text")
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with autocast("cuda", dtype=torch.bfloat16):
            model(**inp).logits[0, -1].float().cpu()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        if i >= 20:                                   # warm-up excluded
            tb.append(t1 - t0); tf.append(t2 - t1); ntok.append(inp["input_ids"].shape[1])
tb, tf = np.array(tb) * 1e3, np.array(tf) * 1e3
per_frame = {d: list(collections.Counter(r["key"] for r in rows if r["data"] == d).values()) for d in ("ir1000", "moredb")}
L = [f"GPU {torch.cuda.get_device_name(0)}, batch 1, bf16, {len(tf)} candidates after 20 warm-up",
     f"input building  median {np.median(tb):.1f} ms (p90 {np.percentile(tb, 90):.1f})",
     f"forward pass    median {np.median(tf):.1f} ms (p90 {np.percentile(tf, 90):.1f})",
     f"total           median {np.median(tb + tf):.1f} ms (p90 {np.percentile(tb + tf, 90):.1f})",
     f"tokens          median {np.median(ntok):.0f}",
     f"peak memory     {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"]
for d, v in per_frame.items():
    v = np.array(v)
    L.append(f"{d}: candidates per frame with candidates mean {v.mean():.2f}, median {np.median(v):.0f}, p90 {np.percentile(v, 90):.0f}, max {v.max()} ({len(v)} frames)")
open("results/paper2/latency.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
