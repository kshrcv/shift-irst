"""Backbone ablation of the verifier (2026-11-14): the same recipe as finetune_far_vlm_cv.train (2 epochs, all positives
+ all YU-IRX negatives + 3000 random YU-IR1K negatives per epoch, modality dropout 0.15 each, AdamW 1e-4, accumulation
8, cosine to 0.1x, LoRA r16 / alpha 32 / dropout 0.05 on the language-model attention, same prompt, same images, same
folds and seeds) with a different VLM backbone:
  internvl35_8b  InternVL3.5-8B (HF format; InternViT-300M vision encoder; LoRA on q_proj / v_proj of the LLM)
  qwen35_27b     Qwen3.5-27B (LoRA on q_proj / v_proj of full-attention layers + in_proj_qkv of linear-attention
                 layers, as in the earlier size ablation, which used the pre-2026-11-08 labels and is NOT reused)
Predictions on every held-out row: full (images + evidence text) and notext (images only), so that the information
gate (tau_n = 65) can be formed exactly as for Qwen3-VL-8B.
  CUDA_VISIBLE_DEVICES=0 python backbone_ablation.py --model internvl35_8b --fold -1
  -> checkpoints/far_vlm_bb/{model}/fold{k}/lora.pt, results/far_vlm_bb/{model}/fold{k}_{full,notext}.jsonl
  (refuses to overwrite)
"""
import argparse
import json
import math
import os
import random

from finetune_far_vlm_cv import NEG_PER_EPOCH, OUT_M, P_DROP, build_inputs

INTERNVL = "OpenGVLab/InternVL3_5-8B-HF"


def load(name):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    if name == "internvl35_8b":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(INTERNVL)
        model = AutoModelForImageTextToText.from_pretrained(INTERNVL, dtype=torch.bfloat16).to("cuda")
        target = r".*language_model.*\.(q_proj|v_proj)"
    else:
        from eval_qwen35_zeroshot_colormap import load_qwen35
        model, processor = load_qwen35(quantize="none")
        target = r".*language_model.*\.(q_proj|v_proj|in_proj_qkv)"
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                                             bias="none", target_modules=target))
    model.print_trainable_parameters()
    return model, processor


def yes_no(tok):
    y, n = tok.encode("yes", add_special_tokens=False), tok.encode("no", add_special_tokens=False)
    assert len(y) == 1 and len(n) == 1, (y, n)
    return y[0], n[0]


def main(name, fold, smoke=False):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.amp import autocast
    log = lambda m: print(m, flush=True)
    ck, rd = f"checkpoints/far_vlm_bb/{name}/fold{fold}", f"results/far_vlm_bb/{name}"
    if not smoke:
        assert not os.path.exists(f"{ck}/lora.pt"), ck
        os.makedirs(ck, exist_ok=True); os.makedirs(rd, exist_ok=True)
    random.seed(fold + 10); torch.manual_seed(fold + 10)
    rows = [json.loads(l) for l in open(OUT_M)]
    if fold < 0:
        tr = [r for r in rows if r["data"] == "ir1000"]; te = [r for r in rows if r["data"] == "moredb"]
    else:
        tr = [r for r in rows if r["fold"] != fold]; te = [r for r in rows if r["fold"] == fold]
    device = torch.device("cuda")
    model, processor = load(name)
    y_id, n_id = yes_no(processor.tokenizer)
    pos = [r for r in tr if r["label"]]
    neg_md = [r for r in tr if not r["label"] and r["data"] == "moredb"]
    neg_ir = [r for r in tr if not r["label"] and r["data"] == "ir1000"]
    log(f"{name} fold {fold}: train {len(tr)} ({len(pos)} pos, moreDB neg {len(neg_md)}), held out {len(te)}")
    epochs, accum, lr = 2, 8, 1e-4
    per_epoch = len(pos) + len(neg_md) + min(NEG_PER_EPOCH, len(neg_ir))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(per_epoch / accum) * epochs, eta_min=lr * 0.1)
    if smoke:
        r = pos[0]
        inputs, labels = build_inputs(processor, device, r, None, "yes")
        log(f"smoke: input tokens {inputs['input_ids'].shape[1]}, label tokens {(labels != -100).sum().item()}: "
            f"{processor.tokenizer.decode(inputs['input_ids'][0][labels[0] != -100])!r}")
        with autocast("cuda", dtype=torch.bfloat16):
            loss = model(**inputs, labels=labels).loss
        loss.backward(); log(f"smoke loss {loss.item():.3f}; peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        model.eval()
        with torch.no_grad():
            inputs, _ = build_inputs(processor, device, r, None)
            log("smoke prompt tail: " + repr(processor.tokenizer.decode(inputs["input_ids"][0][-30:])))
        return
    for ep in range(1, epochs + 1):
        model.train()
        order = pos + neg_md + random.sample(neg_ir, min(NEG_PER_EPOCH, len(neg_ir)))
        random.shuffle(order); tot = 0.0; opt.zero_grad()
        for step, r in enumerate(order, 1):
            u = random.random()
            drop = "context" if u < P_DROP else "detail" if u < 2 * P_DROP else "text" if u < 3 * P_DROP else None
            inputs, labels = build_inputs(processor, device, r, drop, "yes" if r["label"] else "no")
            with autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss
            (loss / accum).backward(); tot += loss.item()
            if step % accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); sched.step()
            if step % 500 == 0:
                log(f"  ep{ep} [{step}/{len(order)}] loss={tot / step:.4f}")
        log(f"epoch {ep} done, train loss {tot / len(order):.4f}")
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, f"{ck}/lora.pt")
    model.eval()
    lab = {r["id"]: r["label"] for r in te}
    for cond, drop in (("full", None), ("notext", ("text",))):
        out_p = f"{rd}/fold{fold}_{cond}.jsonl"
        assert not os.path.exists(out_p), out_p
        with torch.no_grad(), open(out_p + ".part", "w") as f:
            P = []
            for r in te:
                inputs, _ = build_inputs(processor, device, r, drop)
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                p = torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item(); P.append(p)
                f.write(json.dumps({"id": r["id"], "pool": r["pool"], "p_vessel": p}) + "\n")
        os.rename(out_p + ".part", out_p)
        log(f"{cond}: n={len(te)} AUC={roc_auc_score([lab[r['id']] for r in te], P):.3f}")
    log("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["internvl35_8b", "qwen35_27b"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.model, a.fold, a.smoke)
