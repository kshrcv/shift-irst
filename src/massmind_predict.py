"""MassMIND: external verifier (fold -1, trained on YU-IR1K only) on the MassMIND candidates (2026-11-14).
Conditions per horizon source (unet = our horizon network, mask = sea horizon from the MassMIND masks):
  notext         images only
  mm_h1.5/2.5/4  evidence computed with the published 75 deg HFOV and an assumed camera height (not published)
  yu             evidence computed with the YU constants (5 m, 25 deg), i.e. no knowledge of the camera
  python massmind_predict.py --hz unet   -> results/massmind/pred_{hz}_{cond}.jsonl (refuses to overwrite)
"""
import argparse
import json
import os

import calib_robust as CR

CR.COND.update({"mm_h1.5": (1.5, 75.0, 0.0), "mm_h2.5": (2.5, 75.0, 0.0), "mm_h4": (4.0, 75.0, 0.0), "yu": (5.0, 25.0, 0.0)})
CONDS = ["notext", "mm_h2.5", "mm_h1.5", "mm_h4", "yu"]


def main(hz):
    import torch
    from PIL import Image
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT, SYSTEM_PROMPT, VIEW_TEXT
    from finetune_far_vlm_cv import build_inputs
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(f"results/far_inputs/massmind_{hz}_manifest.jsonl")]
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load("checkpoints/far_vlm_cv/fold-1/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    views = "\n".join(VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(["context", "detail"]))
    q = "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."
    for cond in CONDS:
        out_p = f"results/massmind/pred_{hz}_{cond}.jsonl"
        if os.path.exists(out_p):
            print("exists", out_p); continue
        with torch.no_grad(), open(out_p + ".part", "w") as f:
            for i, r in enumerate(rows):
                if cond == "notext":
                    inputs, _ = build_inputs(processor, device, r, ("text",))
                else:
                    imgs = [Image.open(f"results/far_inputs/{r['pool']}/{r['id']}_{v}.png").convert("RGB") for v in ("context", "detail")]
                    msg = [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                        {"type": "text", "text": views + "\n" + CR.evidence_cal(r, cond) + q}]}]
                    prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    inputs = processor(text=[prompt], images=imgs, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                f.write(json.dumps({"id": r["id"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()}) + "\n")
        os.rename(out_p + ".part", out_p)
        from sklearn.metrics import roc_auc_score
        P = [json.loads(l)["p_vessel"] for l in open(out_p)]
        print(f"{hz} {cond}: AUC {roc_auc_score([r['label'] for r in rows], P):.3f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", choices=["unet", "mask"], required=True)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.show:
        r = next(json.loads(l) for l in open(f"results/far_inputs/massmind_{a.hz}_manifest.jsonl") if json.loads(l)["label"])
        for c in CONDS[1:]:
            print("==", c); print(CR.evidence_cal(r, c))
    else:
        main(a.hz)
