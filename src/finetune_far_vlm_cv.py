"""
Far VLM v2 (2026-11-07): video-grouped 5-fold cross-fitting on IR1000 + IR_moreDB,
clean labels, pixel-information evidence, modality dropout.

Data (build): far_pool candidates of IR1000 (irtrain + irtest pools) and the
user-labelled IR_moreDB candidates (moredb_pool.py).
  IR1000 positives must cover their vessel (IoU >= 0.3 with the GT box);
  smaller hits on a vessel (fragments) are dropped.  moreDB: vessel = pos,
  sea / sky / land clutter + other object = neg, part / unknown dropped.
  npix      signal pixels of the CANDIDATE box (what the model may see)
  npix_eval signal pixels of the vessel GT box for IR1000 positives, else npix
  group     source video (IR1000: gt/ir1000_queue.jsonl; moreDB: video)
  fold      0-4: IR1000 videos by GroupKFold, the 7 moreDB videos spread
            greedily by size; every candidate is predicted by the model that
            did not see its video.
Training (train --fold k): 2 epochs (fixed, no checkpoint selection), all
positives + NEG_PER_EPOCH negatives per epoch (all moreDB negatives kept),
modality dropout per sample: p=0.15 blank context image, p=0.15 blank detail
image, p=0.15 no evidence text (mutually exclusive).
  --fold -1  trains on IR1000 only and predicts IR_moreDB (external test).
Prediction: full on every held-out row; nocontext / nodetail ablations on the
rows with npix <= 30 and on every moreDB row.

  python finetune_far_vlm_cv.py build
  python finetune_far_vlm_cv.py train --fold k      (CUDA_VISIBLE_DEVICES selects the GPU)
      -> checkpoints/far_vlm_cv/fold{k}/lora.pt, results/far_vlm_cv/fold{k}_{full,nocontext,nodetail}.jsonl
  --model qwen35_27b   model-size ablation (Qwen3.5-27B, bf16, LoRA r16 on q/v_proj of the full-attention
                       layers + in_proj_qkv of the linear-attention layers, so every layer is adapted)
      -> checkpoints/far_vlm_cv_qwen35_27b/..., results/far_vlm_cv_qwen35_27b/...
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

OUT_M = "results/far_inputs/cv_manifest.jsonl"
IN_DIR = "results/far_inputs"
NEG_PER_EPOCH = 3000
P_DROP = 0.15


# ---------------------------------------------------------------- build
def build():
    from sklearn.model_selection import GroupKFold

    from analyze_1248_pipeline_all import load_gt
    from eval_far_pixels import clean, pixels
    from far_pool import inside

    load = lambda p: [json.loads(l) | {"pool": p} for l in open(f"{IN_DIR}/{p}_manifest.jsonl")]
    GT = {**load_gt("train"), **load_gt("val"), **load_gt("test")}
    q = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l)["video"] for l in open("gt/ir1000_queue.jsonl")}
    ir = load("irtrain") + load("irtest")
    n0 = sum(r["label"] for r in ir)
    ir, pb = clean(ir, lambda r: next(g for g in GT[r["file"].rsplit(".", 1)[0]] if inside(r["box"], g)))
    md = load("moredb")
    rows = ir + md
    npix = pixels(rows)
    npe = np.concatenate([pixels(ir, pb), npix[len(ir):]])
    for r, a, b in zip(rows, npix, npe):
        r["npix"], r["npix_eval"] = int(a), int(b)
        r["data"] = "moredb" if r["pool"] == "moredb" else "ir1000"
        r["group"] = r["video"] if r["data"] == "moredb" else q[r["file"].rsplit(".", 1)[0]]
    g_ir = np.array([r["group"] for r in ir])
    for k, (_, te) in enumerate(GroupKFold(5).split(g_ir, groups=g_ir)):
        for i in te:
            ir[i]["fold"] = k
    size = {}
    for r in md:
        size[r["group"]] = size.get(r["group"], 0) + 1
    load_f = [0] * 5
    fm = {}
    if os.path.exists(OUT_M):   # keep the existing video -> fold map (relabelling must not move videos between folds)
        for l in open(OUT_M):
            o = json.loads(l)
            if o.get("data") == "moredb":
                fm[o["group"]] = o["fold"]
        for v, k in fm.items():
            load_f[k] += size.get(v, 0)
    for v in sorted(size, key=lambda v: -size[v]):
        if v in fm:
            continue
        k = int(np.argmin(load_f))
        fm[v] = k
        load_f[k] += size[v]
    for r in md:
        r["fold"] = fm[r["group"]]
    with open(OUT_M, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"IR1000: {len(ir)} candidates, {sum(r['label'] for r in ir)} pos ({n0 - sum(r['label'] for r in ir)} "
          f"fragment positives dropped); moreDB: {len(md)}, {sum(r['label'] for r in md)} pos")
    for k in range(5):
        rs = [r for r in rows if r["fold"] == k]
        print(f"  fold {k}: {len(rs)} rows, {sum(r['label'] for r in rs)} pos; moreDB videos "
              f"{[v[:14] for v, kk in fm.items() if kk == k]}")


# ---------------------------------------------------------------- model I/O
def info_level(n):
    return "very low" if n <= 4 else "low" if n <= 12 else "medium" if n <= 30 else "high"


def evidence(r):
    from finetune_far_vlm import meas_text
    from render_tierb_inputs import IFOV
    m = r["meas"]
    t = meas_text(m, det=True)
    rng = m.get("range_m") or m.get("range_min_m")
    extra = [f"- information on the target itself: {r['npix']} signal pixels (pixels above 3 sigma of the "
             f"row-detrended background) -> {info_level(r['npix'])} information."]
    if rng and m["position"] in ("below", "on"):
        L = m["w"] * IFOV * rng
        extra.append(f"- apparent length {'about' if m['position'] == 'below' else 'at least'} {L:.0f} m at that range.")
    return t + "\n" + "\n".join(extra)


def prompt_text(r, drop):
    from finetune_far_vlm import VIEW_TEXT
    drop = {drop} if isinstance(drop, str) else set(drop or ())
    lines = []
    for i, v in enumerate(["context", "detail"]):
        lines.append(f"Image {i + 1} ({v}): not available (blank)." if v in drop else VIEW_TEXT[v].format(n=i + 1))
    if "text" not in drop:
        lines.append(evidence(r))
    return "\n".join(lines) + "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."


def build_inputs(processor, device, r, drop=None, answer=None):
    import torch
    from PIL import Image

    from finetune_far_vlm import SYSTEM_PROMPT
    dset = {drop} if isinstance(drop, str) else set(drop or ())
    imgs = []
    for v in ("context", "detail"):
        im = Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB")
        imgs.append(Image.new("RGB", im.size, (128, 128, 128)) if v in dset else im)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                             {"type": "text", "text": prompt_text(r, drop)}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = prompt + (answer + processor.tokenizer.eos_token if answer is not None else "")
    inputs = processor(text=[full], images=imgs, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    if answer is None:
        return inputs, None
    n_prompt = processor(text=[prompt], images=imgs, return_tensors="pt")["input_ids"].shape[1]
    labels = inputs["input_ids"].clone()
    labels[0, :n_prompt] = -100
    return inputs, labels


def train(fold, model_name="qwen3vl_8b"):
    import torch
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import _unique_trainable_params, apply_lora, load_qwen

    log = lambda m: print(m, flush=True)
    random.seed(fold + 10)
    torch.manual_seed(fold + 10)
    rows = [json.loads(l) for l in open(OUT_M)]
    if fold < 0:
        tr = [r for r in rows if r["data"] == "ir1000"]
        te = [r for r in rows if r["data"] == "moredb"]
    else:
        tr = [r for r in rows if r["fold"] != fold]
        te = [r for r in rows if r["fold"] == fold]
    tag = "" if model_name == "qwen3vl_8b" else "_" + model_name
    ck = f"checkpoints/far_vlm_cv{tag}/fold{fold}"
    rd = f"results/far_vlm_cv{tag}"
    os.makedirs(ck, exist_ok=True)
    os.makedirs(rd, exist_ok=True)
    device = torch.device("cuda")
    if model_name == "qwen3vl_8b":
        model, processor = load_qwen(CKPT, quantize="none")
        apply_lora(model, torch.nn.Module(), lora_r=16)
    else:
        from peft import LoraConfig, TaskType, get_peft_model

        from eval_qwen35_zeroshot_colormap import load_qwen35
        model, processor = load_qwen35(quantize="none")
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                                                 bias="none", target_modules=r".*language_model.*\.(q_proj|v_proj|in_proj_qkv)"))
        model.print_trainable_parameters()
    pos = [r for r in tr if r["label"]]
    neg_md = [r for r in tr if not r["label"] and r["data"] == "moredb"]
    neg_ir = [r for r in tr if not r["label"] and r["data"] == "ir1000"]
    log(f"fold {fold}: train {len(tr)} ({len(pos)} pos, moreDB neg {len(neg_md)}), held out {len(te)}")
    epochs, accum, lr = 2, 8, 1e-4
    per_epoch = len(pos) + len(neg_md) + min(NEG_PER_EPOCH, len(neg_ir))
    params = _unique_trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(per_epoch / accum) * epochs, eta_min=lr * 0.1)
    for ep in range(1, epochs + 1):
        model.train()
        order = pos + neg_md + random.sample(neg_ir, min(NEG_PER_EPOCH, len(neg_ir)))
        random.shuffle(order)
        tot = 0.0
        opt.zero_grad()
        for step, r in enumerate(order, 1):
            u = random.random()
            drop = "context" if u < P_DROP else "detail" if u < 2 * P_DROP else "text" if u < 3 * P_DROP else None
            inputs, labels = build_inputs(processor, device, r, drop, "yes" if r["label"] else "no")
            with autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss
            (loss / accum).backward()
            tot += loss.item()
            if step % accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()
            if step % 200 == 0:
                log(f"  ep{ep} [{step}/{len(order)}] loss={tot / step:.4f}")
        log(f"epoch {ep} done, train loss {tot / len(order):.4f}")
    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k}, f"{ck}/lora.pt")

    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    abl = [r for r in te if r["npix"] <= 30 or r["data"] == "moredb"]
    for cond, rs in (("full", te), ("nocontext", abl), ("nodetail", abl)):
        out = []
        with torch.no_grad():
            for i, r in enumerate(rs, 1):
                inputs, _ = build_inputs(processor, device, r, None if cond == "full" else cond[2:])
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                p = torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()
                out.append({"id": r["id"], "pool": r["pool"], "p_vessel": p})
                if i % 500 == 0:
                    log(f"  {cond} {i}/{len(rs)}")
        with open(f"{rd}/fold{fold}_{cond}.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        from sklearn.metrics import roc_auc_score
        lab = {r["id"]: r["label"] for r in rs}
        log(f"{cond}: n={len(out)} AUC={roc_auc_score([lab[o['id']] for o in out], [o['p_vessel'] for o in out]):.3f}")
    log("DONE")


EV_CONDS = {"ev_all": "TCD", "ev_noT": "CD", "ev_noC": "TD", "ev_noD": "TC", "ev_onlyT": "T", "ev_onlyC": "C"}


def evidence_groups(r, keep):
    """evidence() split into T (target: px size, contrast, residual z / source, signal pixels),
    C = G + B + R scene context (G horizon geometry -> range / height / length, B horizon background,
    R relations), D (detector score); keep = the groups to show (images unchanged)."""
    keep = keep.replace("C", "GBR")
    ls = evidence(r).split("\n")
    head, out = ls[0], []
    for l in ls[1:]:
        if l.startswith("- size "):
            sz, geo = l[2:].split("; ", 1)
            if "T" in keep:
                out.append(f"- {sz}.")
            if "G" in keep:
                out.append(f"- {geo}")
        elif l.startswith(("- thermal contrast", "- source", "- information")):
            if "T" in keep:
                out.append(l)
        elif l.startswith("- apparent length"):
            if "G" in keep:
                out.append(l)
        elif l.startswith("- horizon background"):
            if "B" in keep:
                out.append(l)
        elif l.startswith("- relation"):
            if "R" in keep:
                out.append(l)
        elif l.startswith("- detector"):
            if "D" in keep:
                out.append(l)
        else:
            raise ValueError(l)
    return head + "\n" + "\n".join(out)


EV_CONDS_C = {"ev_noG": "TBRD", "ev_noB": "TGRD", "ev_noR": "TGBD", "ev_onlyG": "G", "ev_onlyB": "B", "ev_onlyR": "R"}


def predict_textsplit(fold, conds=None):
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT, SYSTEM_PROMPT, VIEW_TEXT
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(OUT_M)]
    te = [r for r in rows if r["data"] == "moredb"] if fold < 0 else [r for r in rows if r["fold"] == fold]
    abl = [r for r in te if r["npix"] <= 30 or r["data"] == "moredb"]
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    views = "\n".join(VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(["context", "detail"]))
    q = "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."
    for cond, keep in (conds or EV_CONDS).items():
        out = []
        with torch.no_grad():
            for r in abl:
                imgs = [Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB") for v in ("context", "detail")]
                msg = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                    {"type": "text", "text": views + "\n" + evidence_groups(r, keep) + q}]}]
                prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[prompt], images=imgs, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                out.append({"id": r["id"], "pool": r["pool"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()})
        with open(f"results/far_vlm_cv/fold{fold}_{cond}.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        lab = {r["id"]: r["label"] for r in abl}
        print(f"{cond}: n={len(out)} AUC={roc_auc_score([lab[o['id']] for o in out], [o['p_vessel'] for o in out]):.3f}", flush=True)
    print("DONE", flush=True)


def predict_ctxsplit_main(fold):
    predict_textsplit(fold, EV_CONDS_C)


EXTRA = {"notext": ("text",), "notext_nocontext": ("text", "context"), "notext_nodetail": ("text", "detail")}


def predict_extra(fold, model_name="qwen3vl_8b"):
    """extra ablations with a trained fold model, on the ablation rows: images only, target image only,
    context image only (no evidence text)."""
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import apply_lora, load_qwen
    assert model_name == "qwen3vl_8b"
    rows = [json.loads(l) for l in open(OUT_M)]
    te = [r for r in rows if r["data"] == "moredb"] if fold < 0 else [r for r in rows if r["fold"] == fold]
    abl = [r for r in te if r["npix"] <= 30 or r["data"] == "moredb"]
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    for cond, drop in EXTRA.items():
        out = []
        with torch.no_grad():
            for r in abl:
                inputs, _ = build_inputs(processor, device, r, drop)
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                out.append({"id": r["id"], "pool": r["pool"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()})
        with open(f"results/far_vlm_cv/fold{fold}_{cond}.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        lab = {r["id"]: r["label"] for r in abl}
        print(f"{cond}: n={len(out)} AUC={roc_auc_score([lab[o['id']] for o in out], [o['p_vessel'] for o in out]):.3f}", flush=True)
    print("DONE", flush=True)


def predict_notext_rest(fold):
    """images-only (no evidence text) on the held-out rows NOT covered by predict_extra
    (IR1000 rows with npix > 30), for the information gate. -> fold{k}_notext_rest.jsonl (new file)."""
    import os
    import torch
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(OUT_M)]
    te = [r for r in rows if r["fold"] == fold]
    rest = [r for r in te if not (r["npix"] <= 30 or r["data"] == "moredb")]
    out_p = f"results/far_vlm_cv/fold{fold}_notext_rest.jsonl"
    assert not os.path.exists(out_p), out_p
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    with torch.no_grad(), open(out_p + ".part", "w") as f:
        for i, r in enumerate(rest):
            inputs, _ = build_inputs(processor, device, r, EXTRA["notext"])
            with autocast("cuda", dtype=torch.bfloat16):
                lg = model(**inputs).logits[0, -1].float()
            f.write(json.dumps({"id": r["id"], "pool": r["pool"],
                                "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()}) + "\n")
            if i % 100 == 0:
                print(f"fold{fold} {i}/{len(rest)}", flush=True)
    os.rename(out_p + ".part", out_p)
    print("DONE", len(rest), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "predict_extra", "predict_textsplit", "predict_ctxsplit", "predict_notext_rest"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", default="qwen3vl_8b", choices=["qwen3vl_8b", "qwen35_27b"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "train":
        train(a.fold, a.model)
    elif a.cmd == "predict_extra":
        predict_extra(a.fold, a.model)
    elif a.cmd == "predict_notext_rest":
        predict_notext_rest(a.fold)
    elif a.cmd == "predict_textsplit":
        predict_textsplit(a.fold)
    else:
        predict_ctxsplit_main(a.fold)
