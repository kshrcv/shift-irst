"""Reviewer ablations (2026-11-17), same recipe as finetune_far_vlm_cv.py (Qwen3-VL-8B, LoRA r16, 2 epochs,
modality dropout 0.15 each, same folds and seeds); only the evidence text or the training rows change.

  noD     A6: the detector-score line is removed from the evidence (training and test).
  pxonly  A3: no metric quantities. The geometry line keeps the contact state and the pixel offset to the horizon,
          but range, height, length and the camera constants (header and system prompt) are removed. Trained in
          this format, so the test is not out of distribution.
  ir1k    A5: folds 0-4 trained on YU-IR1K rows only (no YU-IRX), predictions on the held-out YU-IR1K rows, for a
          gate threshold selected without any YU-IRX data in the models.

Prediction per held-out row: 'full' (images + evidence) and 'notext' (images only, as the gate's visual branch).
noD / pxonly predict the held-out YU-IRX rows (fold -1: all YU-IRX); ir1k predicts the held-out YU-IR1K rows.

  CUDA_VISIBLE_DEVICES=0 python finetune_far_vlm_variant.py --variant noD --fold 0
  -> checkpoints/far_vlm_var_<variant>/fold<k>/lora.pt, results/far_vlm_var_<variant>/fold<k>_{full,notext}.jsonl
"""
import argparse
import json
import math
import os
import random

import finetune_far_vlm
import finetune_far_vlm_cv as cv

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["noD", "pxonly", "ir1k"])
ap.add_argument("--fold", type=int, required=True)
a = ap.parse_args()
assert not (a.variant == "ir1k" and a.fold < 0)

_evidence = cv.evidence


def ev_noD(r):
    ls = _evidence(r).split("\n")
    assert sum(l.startswith("- detector") for l in ls) == 1
    return "\n".join(l for l in ls if not l.startswith("- detector"))


def ev_pxonly(r):
    m = r["meas"]
    if m["position"] == "below":
        geo = f"its bottom is {m['dy']:.1f} px below the sea horizon"
    elif m["position"] == "on":
        geo = f"its bottom lies on the sea horizon ({m['dy']:+.1f} px)"
    else:
        geo = f"its bottom is {-m['dy']:.1f} px ABOVE the sea horizon -> it does not stand on the visible sea surface"
    out = ["Evidence (computed from the frame):"]
    for l in _evidence(r).split("\n")[1:]:
        if l.startswith("- size "):
            out.append(f"{l.split('; ', 1)[0]}; {geo}.")
        elif l.startswith("- apparent length"):
            continue
        else:
            out.append(l)
    return "\n".join(out)


if a.variant == "noD":
    cv.evidence = ev_noD
elif a.variant == "pxonly":
    cv.evidence = ev_pxonly
    finetune_far_vlm.SYSTEM_PROMPT = finetune_far_vlm.SYSTEM_PROMPT.replace(" The camera is about 5 m above the sea.", "")
    assert "5 m" not in finetune_far_vlm.SYSTEM_PROMPT

import torch  # noqa: E402
from torch.amp import autocast  # noqa: E402

from finetune_context_verifier import yes_no_ids  # noqa: E402
from finetune_far_vlm import CKPT  # noqa: E402
from train_ir_vlm import _unique_trainable_params, apply_lora, load_qwen  # noqa: E402

fold = a.fold
ck, rd = f"checkpoints/far_vlm_var_{a.variant}/fold{fold}", f"results/far_vlm_var_{a.variant}"
assert not os.path.exists(f"{rd}/fold{fold}_notext.jsonl"), "result exists; refusing to overwrite"
os.makedirs(ck, exist_ok=True); os.makedirs(rd, exist_ok=True)
log = lambda m: print(m, flush=True)
random.seed(fold + 10); torch.manual_seed(fold + 10)
rows = [json.loads(l) for l in open(cv.OUT_M)]
if a.variant == "ir1k":
    tr = [r for r in rows if r["data"] == "ir1000" and r["fold"] != fold]
    te = [r for r in rows if r["data"] == "ir1000" and r["fold"] == fold]
elif fold < 0:
    tr = [r for r in rows if r["data"] == "ir1000"]; te = [r for r in rows if r["data"] == "moredb"]
else:
    tr = [r for r in rows if r["fold"] != fold]; te = [r for r in rows if r["fold"] == fold and r["data"] == "moredb"]
log(f"variant {a.variant} fold {fold}; example evidence:\n{cv.evidence(te[0])}")

device = torch.device("cuda")
model, processor = load_qwen(CKPT, quantize="none")
apply_lora(model, torch.nn.Module(), lora_r=16)
pos = [r for r in tr if r["label"]]
neg_md = [r for r in tr if not r["label"] and r["data"] == "moredb"]
neg_ir = [r for r in tr if not r["label"] and r["data"] == "ir1000"]
log(f"train {len(tr)} ({len(pos)} pos, moreDB neg {len(neg_md)}), held out {len(te)}")
epochs, accum, lr = 2, 8, 1e-4
per_epoch = len(pos) + len(neg_md) + min(cv.NEG_PER_EPOCH, len(neg_ir))
params = _unique_trainable_params(model)
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(per_epoch / accum) * epochs, eta_min=lr * 0.1)
for ep in range(1, epochs + 1):
    model.train()
    order = pos + neg_md + random.sample(neg_ir, min(cv.NEG_PER_EPOCH, len(neg_ir)))
    random.shuffle(order)
    tot = 0.0; opt.zero_grad()
    for step, r in enumerate(order, 1):
        u = random.random()
        drop = "context" if u < cv.P_DROP else "detail" if u < 2 * cv.P_DROP else "text" if u < 3 * cv.P_DROP else None
        inputs, labels = cv.build_inputs(processor, device, r, drop, "yes" if r["label"] else "no")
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
y_id, n_id = yes_no_ids(processor.tokenizer)
from sklearn.metrics import roc_auc_score  # noqa: E402
for cond, drop in (("full", None), ("notext", "text")):
    out = []
    with torch.no_grad():
        for r in te:
            inputs, _ = cv.build_inputs(processor, device, r, drop)
            with autocast("cuda", dtype=torch.bfloat16):
                lg = model(**inputs).logits[0, -1].float()
            out.append({"id": r["id"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()})
    with open(f"{rd}/fold{fold}_{cond}.jsonl.part", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    os.rename(f"{rd}/fold{fold}_{cond}.jsonl.part", f"{rd}/fold{fold}_{cond}.jsonl")
    lab = {r["id"]: r["label"] for r in te}
    log(f"{cond}: n={len(out)} AUC={roc_auc_score([lab[o['id']] for o in out], [o['p_vessel'] for o in out]):.3f}")
log("DONE")
