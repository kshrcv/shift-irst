"""
Far VLM v3 (2026-11-07): decision + grounded causal rationale for long-range IR
vessel verification, video-grouped 5-fold cross-fitting (same folds as v2) and
an IR1000-only model (fold -1) for the external test on IR_moreDB.

Output: first line yes/no (P(vessel) from its logits, as before), then the
six-step rationale of rationale_targets.py (target information -> geometry ->
physical plausibility -> scene context -> conclusion -> basis). Every number in
it is copied from the input evidence; the basis ranking was learned from
held-out counterfactual attributions of the v2 fold models.
Loss: decision-token CE + mean CE over the rationale tokens.
Training-time evidence dropout (so the counterfactual removals used to verify
the basis are in-distribution): p=0.3 one of the groups T/G/B/R/D withheld,
p=0.1 blank context image, p=0.1 blank detail image.

Prediction on the held-out rows: P(vessel) with the full input for all rows;
counterfactual P(vessel) for the 7 removals (detail image, context image, T, G,
B, R, D) on the moreDB rows; generated rationales for the moreDB rows + up to
N_GEN_IR IR1000 rows (all positives first).

  python finetune_rationale_vlm.py --fold k
    -> checkpoints/far_vlm_v3/fold{k}/lora.pt, results/far_vlm_v3/fold{k}_{pred,cf,gen}.jsonl
"""
import argparse
import json
import math
import os
import random

import torch
import torch.nn.functional as F
from PIL import Image
from torch.amp import autocast

from finetune_far_vlm_cv import IN_DIR, NEG_PER_EPOCH, OUT_M, evidence_groups
from rationale_targets import load_cf, rationale, support

QUESTION = ("\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no on the first line, then "
            "explain step by step, quoting the evidence numbers.")
GROUPS = "TGBRD"
N_GEN_IR = 100
CF_CONDS = {"target appearance": ("detail", GROUPS), "scene image": ("context", GROUPS), "target measurements": (None, "GBRD"),
            "horizon geometry": (None, "TBRD"), "horizon background": (None, "TGRD"), "relations": (None, "TGBD"),
            "detector confidence": (None, "TGBR")}


def build(processor, device, r, blank=None, keep=GROUPS, answer=None):
    from finetune_far_vlm import SYSTEM_PROMPT, VIEW_TEXT
    imgs, views = [], []
    for i, v in enumerate(("context", "detail")):
        im = Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB")
        if blank == v:
            imgs.append(Image.new("RGB", im.size, (128, 128, 128)))
            views.append(f"Image {i + 1} ({v}): not available (blank).")
        else:
            imgs.append(im)
            views.append(VIEW_TEXT[v].format(n=i + 1))
    text = "\n".join(views) + "\n" + evidence_groups(r, keep) + QUESTION
    msg = [{"role": "system", "content": SYSTEM_PROMPT},
           {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    full = prompt + (answer + processor.tokenizer.eos_token if answer is not None else "")
    x = processor(text=[full], images=imgs, return_tensors="pt")
    x = {k: v.to(device) for k, v in x.items()}
    x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
    n_prompt = processor(text=[prompt], images=imgs, return_tensors="pt")["input_ids"].shape[1] if answer else None
    return x, n_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import _unique_trainable_params, apply_lora, load_qwen
    log = lambda m: print(m, flush=True)
    random.seed(a.fold + 100)
    torch.manual_seed(a.fold + 100)
    rows = [json.loads(l) for l in open(OUT_M)]
    P = load_cf()
    S = {r["id"]: support(P, r["id"], r["label"]) for r in rows}
    miss = sum(v is None for v in S.values())
    assert miss == 0, f"{miss} rows without counterfactual support (run cf_rest.py)"
    if a.fold < 0:
        tr, te = [r for r in rows if r["data"] == "ir1000"], [r for r in rows if r["data"] == "moredb"]
    else:
        tr, te = [r for r in rows if r["fold"] != a.fold], [r for r in rows if r["fold"] == a.fold]
    ck, rd = f"checkpoints/far_vlm_v3/fold{a.fold}", "results/far_vlm_v3"
    os.makedirs(ck, exist_ok=True)
    os.makedirs(rd, exist_ok=True)
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    tok = processor.tokenizer
    y_id, n_id = yes_no_ids(tok)
    pos = [r for r in tr if r["label"]]
    neg_md = [r for r in tr if not r["label"] and r["data"] == "moredb"]
    neg_ir = [r for r in tr if not r["label"] and r["data"] == "ir1000"]
    log(f"fold {a.fold}: train {len(tr)} ({len(pos)} pos), held out {len(te)}")
    epochs, accum, lr = 2, 8, 1e-4
    per_epoch = len(pos) + len(neg_md) + min(NEG_PER_EPOCH, len(neg_ir))
    params = _unique_trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(per_epoch / accum) * epochs, eta_min=lr * 0.1)
    for ep in range(1, epochs + 1):
        model.train()
        order = pos + neg_md + random.sample(neg_ir, min(NEG_PER_EPOCH, len(neg_ir)))
        random.shuffle(order)
        tot_d = tot_r = 0.0
        opt.zero_grad()
        for step, r in enumerate(order, 1):
            keep, blank = GROUPS, None
            u = random.random()
            if u < 0.3:
                g = random.choice(GROUPS)
                keep = GROUPS.replace(g, "")
            elif u < 0.4:
                blank = "context"
            elif u < 0.5:
                blank = "detail"
            ans = ("yes" if r["label"] else "no") + "\n" + rationale(r, S[r["id"]], P["full"][r["id"]], keep)
            x, n_prompt = build(processor, device, r, blank, keep, ans)
            with autocast("cuda", dtype=torch.bfloat16):
                logits = model(**x).logits[0]
            ids = x["input_ids"][0]
            lg = logits[n_prompt - 1:-1].float()
            tgt = ids[n_prompt:]
            ce = F.cross_entropy(lg, tgt, reduction="none")
            loss = ce[0] + ce[1:].mean()
            (loss / accum).backward()
            tot_d += ce[0].item()
            tot_r += ce[1:].mean().item()
            if step % accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()
            if step % 200 == 0:
                log(f"  ep{ep} [{step}/{len(order)}] decision CE {tot_d / step:.4f} rationale CE {tot_r / step:.4f}")
        log(f"epoch {ep} done, decision CE {tot_d / len(order):.4f}, rationale CE {tot_r / len(order):.4f}")
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, f"{ck}/lora.pt")

    model.eval()

    def p_of(r, blank=None, keep=GROUPS):
        x, _ = build(processor, device, r, blank, keep)
        with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
            lg = model(**x).logits[0, -1].float()
        return torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()

    from sklearn.metrics import roc_auc_score
    pred = [{"id": r["id"], "p_vessel": p_of(r)} for r in te]
    with open(f"{rd}/fold{a.fold}_pred.jsonl", "w") as f:
        for o in pred:
            f.write(json.dumps(o) + "\n")
    lab = {r["id"]: r["label"] for r in te}
    log(f"decision: n={len(pred)} AUC={roc_auc_score([lab[o['id']] for o in pred], [o['p_vessel'] for o in pred]):.3f}")
    md = [r for r in te if r["data"] == "moredb"]
    with open(f"{rd}/fold{a.fold}_cf.jsonl", "w") as f:
        for i, r in enumerate(md, 1):
            f.write(json.dumps({"id": r["id"], **{t: p_of(r, b, k) for t, (b, k) in CF_CONDS.items()}}) + "\n")
            if i % 100 == 0:
                log(f"  cf {i}/{len(md)}")
    ir = [r for r in te if r["data"] == "ir1000"]
    ir = sorted(ir, key=lambda r: (not r["label"], random.random()))[:N_GEN_IR]
    with open(f"{rd}/fold{a.fold}_gen.jsonl", "w") as f:
        for i, r in enumerate(md + ir, 1):
            x, _ = build(processor, device, r)
            with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(**x, max_new_tokens=420, do_sample=False)
            f.write(json.dumps({"id": r["id"], "text": tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)}) + "\n")
            if i % 50 == 0:
                log(f"  gen {i}/{len(md) + len(ir)}")
    log("DONE")


if __name__ == "__main__":
    main()
