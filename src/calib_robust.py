"""Calibration robustness (2026-11-14): the trained verifier (nominal calibration h = 5 m, 25 deg / 640 px) is tested
with evidence text computed under a WRONG assumed calibration, as on a camera whose height / field of view / horizon
are only approximately known. Only the physical branch is affected (n_sig <= tau_n = 65); images are unchanged.
Conditions (all YU-IRX candidates with npix <= 65; 453 rows):
  nominal      recomputed with the true constants (sanity: ~ fold*_full)
  h{v}         assumed camera height v m (true 5 m)
  fov{v}       assumed horizontal field of view v deg (true 25 deg)  -> IFOV' = v/640 deg
  hz{s}        fitted horizon shifted by s px (s > 0: horizon placed higher, waterline appears further below)
  nometric     no camera constants: pixel offset from the horizon and the above/on/below position only
                (no range, height or length)
  python calib_robust.py --fold -1   (external)   |  --fold k (cross-fitted, YU-IRX rows of fold k)
  -> results/calib_robust/fold{k}_{cond}.jsonl (new files; refuses to overwrite)
"""
import argparse
import json
import math
import os

OUT_M = "results/far_inputs/cv_manifest.jsonl"
IN_DIR = "results/far_inputs"
OUT_D = "results/calib_robust"
R_E, ON, TAU = 6.371e6, 1.5, 65
COND = {"nominal": (5.0, 25.0, 0.0), "h2.5": (2.5, 25.0, 0.0), "h3.5": (3.5, 25.0, 0.0), "h7": (7.0, 25.0, 0.0),
        "h10": (10.0, 25.0, 0.0), "fov20": (5.0, 20.0, 0.0), "fov22.5": (5.0, 22.5, 0.0), "fov27.5": (5.0, 27.5, 0.0),
        "fov30": (5.0, 30.0, 0.0), "hz-2": (5.0, 25.0, -2.0), "hz-1": (5.0, 25.0, -1.0), "hz+1": (5.0, 25.0, 1.0),
        "hz+2": (5.0, 25.0, 2.0), "nometric": None}


def rng_m(dy, h, ifov):
    th_h = math.sqrt(2 * h / R_E)
    th = th_h + max(dy, 0.0) * ifov
    return R_E * (th - math.sqrt(max(th * th - 2 * h / R_E, 0.0)))


def evidence_cal(r, cond):
    """evidence() of finetune_far_vlm_cv.py with the geometry recomputed under the assumed calibration."""
    from finetune_far_vlm import meas_text
    from finetune_far_vlm_cv import info_level
    m = dict(r["meas"])
    b = r["box"]; hpx, wpx = b[3] - b[1], m["w"]
    head_old = "Evidence (computed from the frame; camera about 5 m above the sea, 0.68 mrad per pixel):"
    info = (f"- information on the target itself: {r['npix']} signal pixels (pixels above 3 sigma of the "
            f"row-detrended background) -> {info_level(r['npix'])} information.")
    if COND[cond] is None:
        t = meas_text(m, det=True)
        ls = t.split("\n")
        dy = m["dy"]
        if dy > ON:
            geo = f"its bottom is {dy:.1f} px below the sea horizon (on the water)"
        elif dy >= -ON:
            geo = f"its bottom lies on the sea horizon ({dy:+.1f} px)"
        else:
            geo = f"its bottom is {-dy:.1f} px ABOVE the sea horizon -> it does not stand on the visible sea surface"
        ls[1] = f"- size {m['w']:.0f} x {m['h']:.0f} px; {geo}."
        ls[0] = "Evidence (computed from the frame; camera height and field of view unknown):"
        return "\n".join(ls) + "\n" + info
    h, fov, s = COND[cond]
    ifov = math.radians(fov) / 640
    dy = m["dy"] + s
    m["dy"] = dy
    for k in ("range_m", "height_m", "range_min_m", "height_min_m"):
        m.pop(k, None)
    if dy > ON:
        m["position"] = "below"; R = rng_m(dy, h, ifov)
        m["range_m"], m["height_m"] = round(R), round(hpx * ifov * R, 1)
    elif dy >= -ON:
        m["position"] = "on"; R = rng_m(ON, h, ifov)
        m["range_min_m"], m["height_min_m"] = round(R), round(hpx * ifov * R, 1)
    else:
        m["position"] = "above"; R = None
    t = meas_text(m, det=True)
    assert t.startswith(head_old)
    t = t.replace(head_old, f"Evidence (computed from the frame; camera about {h:g} m above the sea, "
                            f"{1000 * ifov:.2f} mrad per pixel):")
    extra = [info]
    if R and m["position"] in ("below", "on"):
        extra.append(f"- apparent length {'about' if m['position'] == 'below' else 'at least'} {wpx * ifov * R:.0f} m at that range.")
    return t + "\n" + "\n".join(extra)


def recal(r, cond):
    """copy of manifest row r with dy / position / range / height recomputed under COND[cond] (for GBM / fusion)."""
    import copy
    r = copy.deepcopy(r); m = r["meas"]
    for k in ("range_m", "height_m", "range_min_m", "height_min_m"):
        m.pop(k, None)
    hpx = r["box"][3] - r["box"][1]
    if COND[cond] is None:
        m["position"] = "below" if m["dy"] > ON else "on" if m["dy"] >= -ON else "above"
        return r
    h, fov, s = COND[cond]; ifov = math.radians(fov) / 640
    m["dy"] = m["dy"] + s
    if m["dy"] > ON:
        m["position"] = "below"; R = rng_m(m["dy"], h, ifov); m["range_m"], m["height_m"] = R, hpx * ifov * R
    elif m["dy"] >= -ON:
        m["position"] = "on"; R = rng_m(ON, h, ifov); m["range_min_m"], m["height_min_m"] = R, hpx * ifov * R
    else:
        m["position"] = "above"
    return r


def main(fold, conds):
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from torch.amp import autocast

    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT, SYSTEM_PROMPT, VIEW_TEXT
    from train_ir_vlm import apply_lora, load_qwen
    rows = [json.loads(l) for l in open(OUT_M)]
    te = [r for r in rows if r["data"] == "moredb" and r["npix"] <= TAU and (fold < 0 or r["fold"] == fold)]
    os.makedirs(OUT_D, exist_ok=True)
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    views = "\n".join(VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(["context", "detail"]))
    q = "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."
    imgs = {r["id"]: [Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB") for v in ("context", "detail")]
            for r in te}
    for cond in conds:
        out_p = f"{OUT_D}/fold{fold}_{cond}.jsonl"
        if os.path.exists(out_p):
            print("exists, skip", out_p, flush=True); continue
        out = []
        with torch.no_grad():
            for r in te:
                msg = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                    {"type": "text", "text": views + "\n" + evidence_cal(r, cond) + q}]}]
                prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs = processor(text=[prompt], images=imgs[r["id"]], return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                with autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**inputs).logits[0, -1].float()
                out.append({"id": r["id"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()})
        with open(out_p + ".part", "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        os.rename(out_p + ".part", out_p)
        lab = {r["id"]: r["label"] for r in te}
        print(f"fold{fold} {cond}: n={len(out)} AUC={roc_auc_score([lab[o['id']] for o in out], [o['p_vessel'] for o in out]):.3f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--show", action="store_true", help="print the evidence text of one row per condition")
    a = ap.parse_args()
    if a.show:
        rows = [json.loads(l) for l in open(OUT_M)]
        r = next(r for r in rows if r["data"] == "moredb" and r["npix"] <= TAU and r["meas"]["position"] == "below")
        from finetune_far_vlm_cv import evidence
        print("== ORIGINAL\n" + evidence(r))
        for c in ("nominal", "h10", "fov30", "hz+2", "nometric"):
            print(f"== {c}\n" + evidence_cal(r, c))
    else:
        main(a.fold, list(COND))
