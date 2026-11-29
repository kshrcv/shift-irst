"""
Counterfactual attributions for the rows the earlier ablation runs skipped
(IR1000 candidates with npix > 30), with the fold model that did not see them,
so every row of cv_manifest has the 7-item counterfactual support (2026-11-07).
Conditions: nodetail, nocontext (training format) and ev_all, ev_noT, ev_noG,
ev_noB, ev_noR, ev_noD (evidence_groups format).

  python cf_rest.py --fold k   -> results/far_vlm_cv/fold{k}_{cond}_rest.jsonl
"""
import argparse
import json

import torch
from PIL import Image
from torch.amp import autocast

from finetune_far_vlm_cv import EV_CONDS, EV_CONDS_C, IN_DIR, OUT_M, build_inputs, evidence_groups

CONDS = {"nodetail": ("img", "detail"), "nocontext": ("img", "context"), "ev_all": ("ev", "TCD"),
         "ev_noT": ("ev", EV_CONDS["ev_noT"]), "ev_noD": ("ev", EV_CONDS["ev_noD"]), "ev_noG": ("ev", EV_CONDS_C["ev_noG"]),
         "ev_noB": ("ev", EV_CONDS_C["ev_noB"]), "ev_noR": ("ev", EV_CONDS_C["ev_noR"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT, SYSTEM_PROMPT, VIEW_TEXT
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(OUT_M)]
    rs = [r for r in rows if r["fold"] == a.fold and not (r["npix"] <= 30 or r["data"] == "moredb")]
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{a.fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    views = "\n".join(VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(["context", "detail"]))
    q = "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."
    for cond, (kind, arg) in CONDS.items():
        out = []
        for r in rs:
            if kind == "img":
                x, _ = build_inputs(processor, device, r, arg)
            else:
                imgs = [Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB") for v in ("context", "detail")]
                msg = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                    {"type": "text", "text": views + "\n" + evidence_groups(r, arg) + q}]}]
                p = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                x = processor(text=[p], images=imgs, return_tensors="pt")
                x = {k: v.to(device) for k, v in x.items()}
                x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
                lg = model(**x).logits[0, -1].float()
            out.append({"id": r["id"], "pool": r["pool"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()})
        with open(f"results/far_vlm_cv/fold{a.fold}_{cond}_rest.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        print(f"{cond}: {len(out)} rows", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
