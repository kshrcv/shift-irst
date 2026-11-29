"""
Group-level counterfactuals for far VLM v3 (2026-11-08): single-item removals
miss redundant evidence (another item carries the same information), so the
basis also tests removing a whole side at once, with the v3 fold model that did
not see the row:
  target evidence   = target appearance (detail image blanked) + target measurements (T)
  context evidence  = scene image (context blanked) + horizon geometry, background, relations (G, B, R)
  python group_cf.py --fold k  -> results/far_vlm_v3/fold{k}_gcf.jsonl  (moreDB rows)
"""
import argparse
import json

import torch
from torch.amp import autocast

from finetune_far_vlm_cv import OUT_M
from finetune_rationale_vlm import build

GCF = {"target evidence": ("detail", "GBRD"), "context evidence": ("context", "TD")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(OUT_M)]
    te = [r for r in rows if r["data"] == "moredb" and (a.fold < 0 or r["fold"] == a.fold)]
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_v3/fold{a.fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    dev = torch.device("cuda")
    with open(f"results/far_vlm_v3/fold{a.fold}_gcf.jsonl", "w") as f:
        for i, r in enumerate(te, 1):
            o = {"id": r["id"]}
            for g, (b, k) in GCF.items():
                x, _ = build(processor, dev, r, b, k)
                with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**x).logits[0, -1].float()
                o[g] = torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()
            f.write(json.dumps(o) + "\n")
            if i % 100 == 0:
                print(f"  {i}/{len(te)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
