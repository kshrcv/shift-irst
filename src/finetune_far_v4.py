"""
Far IR assistant v4 (2026-11-08): decision support for long-range IR small
targets. Qwen3-VL-8B + LoRA r16, video-grouped 5-fold cross-fitting (same
folds as v2/v3) and an IR1000-only model (fold -1) tested on IR_moreDB.

Input: context + detail image, the evidence text of rationale_v4.evidence_v4
(T target, G geometry, B background, R relations, D detector, M motion), and a
question drawn from QUESTIONS (training) or QUESTIONS[0] (evaluation).
Output (English, rationale_v4.answer): "Answer: <class>" + 7 steps (target,
geometry, plausibility, context, motion, alternatives, conclusion).
The assistant turn is prefixed with "Answer:", so the next token is one of
the 5 class tokens; the class probabilities are the softmax over those 5 logits.

Loss: class CE on that token (IR1000 negatives have no class: -log P(not
vessel) = -log(1 - p_vessel)) + mean CE over the rationale tokens (moreDB
rows and IR1000 positives only).
Evidence dropout: p=0.3 one of T/G/B/R/D/M withheld, p=0.1 blank context,
p=0.1 blank detail (in-distribution counterfactuals).

Prediction on the held-out rows:
  fold{k}_pred.jsonl   class probabilities, full input, all rows
  fold{k}_cf.jsonl     moreDB rows: class probabilities with each item removed
                       (target appearance, scene image, T, G, B, R, D, M) and each
                       side removed (target evidence = detail + T, context evidence
                       = scene + G + B + R + M)
  fold{k}_gen.jsonl    generated answers: moreDB rows + up to N_GEN_IR IR1000 rows

  python finetune_far_v4.py --fold k  -> checkpoints/far_v4/fold{k}/lora.pt, results/far_v4/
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

from finetune_far_vlm_cv import IN_DIR, NEG_PER_EPOCH, OUT_M
from rationale_v4 import CLASSES, CLS_OF, answer, evidence_v4

SYSTEM = (
    "You are an analyst assistant for long-range maritime infrared (thermal) surveillance. Images are grayscale "
    "thermal renders: BRIGHT = HOT. The camera is about 5 m above the sea (25 degree lens, 640 px). Candidates are "
    "small objects near the horizon. Classify each candidate as one of: vessel; land (coast, islet, rock, quay or "
    "other fixed structure); sea (sea clutter: wave crest, glint, wake); sky (sky clutter: cloud); other (buoy, "
    "pole, bird, debris). Answer in English: first 'Answer: <class>', then reason step by step from the measured "
    "evidence, quoting its numbers, weigh the alternatives, and say when the evidence is insufficient.")
QUESTIONS = [
    "What is the object in the green brackets? Give the most likely class and explain step by step.",
    "Is the candidate a distant vessel? Explain your reasoning with the evidence numbers.",
    "What could this candidate be? Consider vessel, land or structure, sea clutter, sky clutter and other objects.",
    "Assess this detection: vessel or clutter? Explain which evidence decides it.",
    "Could this be an islet, a fixed structure or a boat? Reason from the measurements.",
    "Classify the candidate and tell me how confident the evidence allows you to be.",
]
VIEW = {
    "context": "Image {n} (context): wide crop, candidate inside the green corner brackets; cyan boxes are other "
               "confident detections; red ticks at the left and right edges mark the estimated sea horizon.",
    "detail": "Image {n} (detail): the candidate magnified x8; left raw, right contrast-stretched; red edge ticks = "
              "sea horizon.",
}
GROUPS = "TGBRDM"
N_GEN_IR = 100
ALWAYS_GEN = ["072375_617_319_639_331_det"]
ITEM_CF = {"target appearance": ("detail", GROUPS), "scene image": ("context", GROUPS),
           "target measurements": (None, "GBRDM"), "horizon geometry": (None, "TBRDM"),
           "horizon background": (None, "TGRDM"), "relations": (None, "TGBDM"),
           "detector confidence": (None, "TGBRM"), "motion": (None, "TGBRD")}
GROUP_CF = {"target evidence": ("detail", "GBRDM"), "context evidence": ("context", "TD")}


def build(processor, device, r, blank=None, keep=GROUPS, question=QUESTIONS[0], target=None):
    imgs, views = [], []
    for i, v in enumerate(("context", "detail")):
        im = Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB")
        if blank == v:
            imgs.append(Image.new("RGB", im.size, (128, 128, 128)))
            views.append(f"Image {i + 1} ({v}): not available (blank).")
        else:
            imgs.append(im)
            views.append(VIEW[v].format(n=i + 1))
    text = "\n".join(views) + "\n" + evidence_v4(r, keep) + "\n\n" + question
    msg = [{"role": "system", "content": SYSTEM},
           {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) + "Answer:"
    full = prompt + (target + processor.tokenizer.eos_token if target is not None else "")
    x = processor(text=[full], images=imgs, return_tensors="pt")
    x = {k: v.to(device) for k, v in x.items()}
    x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
    n_prompt = processor(text=[prompt], images=imgs, return_tensors="pt")["input_ids"].shape[1] if target else None
    return x, n_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="10 training steps, 3 rows per output (code check)")
    a = ap.parse_args()
    from finetune_far_vlm import CKPT
    from train_ir_vlm import _unique_trainable_params, apply_lora, load_qwen
    log = lambda m: print(m, flush=True)
    random.seed(a.fold + 200)
    torch.manual_seed(a.fold + 200)
    rows = [json.loads(l) for l in open(OUT_M)]
    if a.fold < 0:
        tr, te = [r for r in rows if r["data"] == "ir1000"], [r for r in rows if r["data"] == "moredb"]
    else:
        tr, te = [r for r in rows if r["fold"] != a.fold], [r for r in rows if r["fold"] == a.fold]
    sub = "smoke" if a.smoke else ""
    ck, rd = f"checkpoints/far_v4{sub}/fold{a.fold}", f"results/far_v4{sub}"
    os.makedirs(ck, exist_ok=True)
    os.makedirs(rd, exist_ok=True)
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    tok = processor.tokenizer
    cid = [tok.encode(" " + c, add_special_tokens=False) for c in CLASSES]
    assert all(len(c) == 1 for c in cid), cid
    cid = torch.tensor([c[0] for c in cid], device=device)
    md = [r for r in tr if r["data"] == "moredb"]
    ir_pos = [r for r in tr if r["data"] == "ir1000" and r["label"]]
    ir_neg = [r for r in tr if r["data"] == "ir1000" and not r["label"]]
    log(f"fold {a.fold}: train moreDB {len(md)}, IR1000 pos {len(ir_pos)}, IR1000 neg {len(ir_neg)}; held out {len(te)}")
    epochs, accum, lr = 2, 8, 1e-4
    per_epoch = len(md) + len(ir_pos) + min(NEG_PER_EPOCH, len(ir_neg))
    if a.smoke:
        epochs, per_epoch = 1, 10
    params = _unique_trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(per_epoch / accum) * epochs, eta_min=lr * 0.1)
    for ep in range(1, epochs + 1):
        model.train()
        order = md + ir_pos + random.sample(ir_neg, min(NEG_PER_EPOCH, len(ir_neg)))
        random.shuffle(order)
        order = order[:per_epoch]
        tot_c = tot_r = 0.0
        n_r = 0
        opt.zero_grad()
        for step, r in enumerate(order, 1):
            keep, blank = GROUPS, None
            u = random.random()
            if u < 0.3:
                keep = GROUPS.replace(random.choice(GROUPS), "")
            elif u < 0.4:
                blank = "context"
            elif u < 0.5:
                blank = "detail"
            has_rat = r["data"] == "moredb" or r["label"]
            q = random.choice(QUESTIONS)
            if has_rat:
                tgt = answer(r, keep)[len("Answer:"):]          # " <class>\n1 ..."
                x, n_prompt = build(processor, device, r, blank, keep, q, tgt)
            else:
                x, _ = build(processor, device, r, blank, keep, q)
                n_prompt = x["input_ids"].shape[1]
            with autocast("cuda", dtype=torch.bfloat16):
                logits = model(**x).logits[0]
            lc = logits[n_prompt - 1].float()[cid]
            logp = F.log_softmax(lc, 0)
            if r["data"] == "moredb":
                loss_c = -logp[CLASSES.index(CLS_OF[r["cls"]])]
            elif r["label"]:
                loss_c = -logp[0]
            else:
                loss_c = -torch.logsumexp(logp[1:], 0)           # -log P(not vessel)
            loss = loss_c
            if has_rat:
                ids = x["input_ids"][0]
                ce = F.cross_entropy(logits[n_prompt:-1].float(), ids[n_prompt + 1:])
                loss = loss + ce
                tot_r += ce.item()
                n_r += 1
            (loss / accum).backward()
            tot_c += loss_c.item()
            if step % accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()
            if step % 200 == 0:
                log(f"  ep{ep} [{step}/{len(order)}] class CE {tot_c / step:.4f} rationale CE {tot_r / max(n_r, 1):.4f}")
        log(f"epoch {ep} done, class CE {tot_c / len(order):.4f}, rationale CE {tot_r / max(n_r, 1):.4f}")
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, f"{ck}/lora.pt")

    model.eval()

    def probs(r, blank=None, keep=GROUPS):
        x, _ = build(processor, device, r, blank, keep)
        with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
            lg = model(**x).logits[0, -1].float()[cid]
        return [round(v, 5) for v in torch.softmax(lg, 0).tolist()]

    from sklearn.metrics import roc_auc_score
    lim = (lambda xs: xs[:3]) if a.smoke else (lambda xs: xs)
    pred = []
    for i, r in enumerate(lim(te), 1):
        pred.append({"id": r["id"], "probs": probs(r)})
        if i % 500 == 0:
            log(f"  pred {i}/{len(te)}")
    with open(f"{rd}/fold{a.fold}_pred.jsonl", "w") as f:
        for o in pred:
            f.write(json.dumps(o) + "\n")
    lab = {r["id"]: r["label"] for r in te}
    yl = [lab[o["id"]] for o in pred]
    if 0 < sum(yl) < len(yl):
        log(f"decision: n={len(pred)} vessel AUC={roc_auc_score(yl, [o['probs'][0] for o in pred]):.3f}")
    mdte = lim([r for r in te if r["data"] == "moredb"])
    with open(f"{rd}/fold{a.fold}_cf.jsonl", "w") as f:
        for i, r in enumerate(mdte, 1):
            f.write(json.dumps({"id": r["id"], **{t: probs(r, b, k) for t, (b, k) in {**ITEM_CF, **GROUP_CF}.items()}}) + "\n")
            if i % 100 == 0:
                log(f"  cf {i}/{len(mdte)}")
    ir = [r for r in te if r["data"] == "ir1000"]
    ir = sorted(ir, key=lambda r: (r["id"] not in ALWAYS_GEN, not r["label"], random.random()))[:N_GEN_IR]
    gen = lim(mdte + ir)
    with open(f"{rd}/fold{a.fold}_gen.jsonl", "w") as f:
        for i, r in enumerate(gen, 1):
            x, _ = build(processor, device, r)
            with torch.no_grad(), autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(**x, max_new_tokens=700, do_sample=False)
            f.write(json.dumps({"id": r["id"], "text": "Answer:" + tok.decode(g[0, x["input_ids"].shape[1]:],
                                                                              skip_special_tokens=True)}) + "\n")
            if i % 50 == 0:
                log(f"  gen {i}/{len(gen)}")
    log("DONE")


if __name__ == "__main__":
    main()
