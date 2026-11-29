"""
Table C inputs (2026-11-09): verifier candidates made from SOTA IRSTD components on IR1000 test.

  components   8-connected prob > 0.5 of each IRSTD net (/hdd10TB/irstd_sota/out/<m>/prob/ir1000_test)
  gate         the verifier's own scope (far_pool.geometry_ok on the learned horizon): bottom not above the
               horizon, <= 30 px below it, area < 600 px^2, apparent length 2-150 m
  inputs       exactly as far_pool: measure() with the RT-DETR accepted boxes as context, context/detail renders,
               npix (eval_far_pixels.pixels); source 'det' with that RT-DETR score when the component centre lies
               in an RT-DETR candidate box (score >= 0.1), else source 'res' with score 0 (as residual candidates
               were shown in training); res_z = strongest residual peak inside, else 0
  fold         the cross-fitting fold of the image's video (cv_manifest), so the fold model never saw it
Identical boxes from different nets share one row.

  python plugin_pool.py build   -> results/far_inputs/plugin/*.png, results/sota_plugin/plugin_manifest.jsonl,
                                   results/sota_plugin/components.jsonl (every component of every net)
  python plugin_pool.py predict --fold k  -> results/sota_plugin/fold{k}_full.jsonl
"""
import argparse, json, os
from multiprocessing import Pool
import cv2
import numpy as np

SOTA = "/hdd10TB/irstd_sota/out"
METHODS = ["ACM", "ALCNet", "RDIAN", "DNANet", "UIUNet", "MSHNet", "NS-FPN", "SCTransNet", "SeRankDet"]
OUT = "results/sota_plugin"
PD = "results/far_inputs/plugin"


def comps_of(stem):
    from PIL import Image
    from scipy import ndimage as ndi
    out = []
    for m in METHODS:
        p = np.asarray(Image.open(f"{SOTA}/{m}/prob/ir1000_test/{stem}.png"), np.float32) / 255
        lab, n = ndi.label(p > 0.5, structure=np.ones((3, 3)))
        for j, sl in enumerate(ndi.find_objects(lab), 1):
            msk = lab[sl] == j
            ys, xs = np.nonzero(msk)
            out.append({"m": m, "cx": float(xs.mean() + sl[1].start), "cy": float(ys.mean() + sl[0].start),
                        "box": [float(sl[1].start), float(sl[0].start), float(sl[1].stop), float(sl[0].stop)],
                        "pmax": float(p[sl][msk].max())})
    return out


def job(a):
    from far_pool import ACCEPT, MIN_DET, geometry_ok, inside, render
    from render_tierb_inputs_v2 import measure
    from video_far_recall import residual_cands
    from render_context_inputs import IMG_DIR
    stem, hz, dets, fold = a
    gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
    acc = [b for b, s in dets if s >= ACCEPT]
    lo = [(b, s) for b, s in dets if MIN_DET <= s < ACCEPT]
    res = residual_cands(gray, hz, 5.0)
    C = comps_of(stem)
    rows = {}
    for c in C:
        b = c["box"]
        c["gate"] = bool(geometry_ok(b, hz))
        c["file"] = stem + ".png"
        if not c["gate"]:
            continue
        rid = f"P{stem}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}"
        c["rid"] = rid
        if rid in rows:
            continue
        s = max([sc for db, sc in lo if inside(b, db, 0)], default=0.0)
        z = max([zz for rb, zz in res if inside(rb, b, 1)], default=0.0)
        src = "det" if s > 0 else "res"
        r = {"id": rid, "key": stem, "src": src, "box": b, "score": round(s, 4), "z": round(z, 2), "label": None,
             "hz": [round(v, 4) for v in hz], "others": acc, "file": stem + ".png", "split": "test", "pool": "plugin",
             "data": "ir1000", "fold": fold}
        r["meas"] = measure(gray, b, hz, acc, s) | {"res_z": round(z, 1), "source": src}
        render(gray, r, PD)
        r.pop("others")
        rows[rid] = r
    return C, list(rows.values())


def build():
    from analyze_1248_pipeline_all import load_candidates, load_gt
    from render_tierb_inputs_v2 import load_horizons
    from eval_far_pixels import pixels
    os.makedirs(PD, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    HZ = load_horizons()
    cand = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")
    q = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l)["video"] for l in open("gt/ir1000_queue.jsonl")}
    fm = {}
    for l in open("results/far_inputs/cv_manifest.jsonl"):
        o = json.loads(l)
        if o["data"] == "ir1000":
            fm[o["group"]] = o["fold"]
    stems = sorted(load_gt("test"))
    miss = [s for s in stems if q[s] not in fm]
    print(len(stems), "test images; videos without a fold:", len(miss), flush=True)
    jobs = [(s, HZ[s], cand.get(s, []), fm.get(q[s], -9)) for s in stems]
    with Pool(16) as p:
        R = p.map(job, jobs, chunksize=4)
    comps = [c for cs, _ in R for c in cs]
    rows = [r for _, rs in R for r in rs]
    for r, n in zip(rows, pixels(rows)):
        r["npix"] = r["npix_eval"] = int(n)
    with open(f"{OUT}/components.jsonl", "w") as f:
        for c in comps:
            f.write(json.dumps(c) + "\n")
    with open(f"{OUT}/plugin_manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(comps)} components, {sum(c['gate'] for c in comps)} in the verifier gate, {len(rows)} unique rows; "
          f"fold counts {np.unique([r['fold'] for r in rows], return_counts=True)}")


def predict(fold):
    import torch
    from torch.amp import autocast
    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import apply_lora, load_qwen
    from finetune_far_vlm_cv import build_inputs
    rows = [json.loads(l) for l in open(f"{OUT}/plugin_manifest.jsonl")]
    rows = [r for r in rows if r["fold"] == fold]
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    with torch.no_grad(), open(f"{OUT}/fold{fold}_full.jsonl", "w") as f:
        for i, r in enumerate(rows, 1):
            inputs, _ = build_inputs(processor, device, r, None)
            with autocast("cuda", dtype=torch.bfloat16):
                lg = model(**inputs).logits[0, -1].float()
            f.write(json.dumps({"id": r["id"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()}) + "\n")
            if i % 200 == 0:
                print(f"  fold {fold} {i}/{len(rows)}", flush=True)
    print("DONE", flush=True)


def predict_notext(fold):
    """images only (no evidence text) on rows with npix > 30, for the information gate -> fold{k}_notext.jsonl"""
    import torch
    from torch.amp import autocast
    from finetune_context_verifier import yes_no_ids
    from finetune_far_vlm import CKPT
    from train_ir_vlm import apply_lora, load_qwen
    from finetune_far_vlm_cv import build_inputs, EXTRA
    rows = [json.loads(l) for l in open(f"{OUT}/plugin_manifest.jsonl")]
    rows = [r for r in rows if r["fold"] == fold and r["npix"] > 30]
    out_p = f"{OUT}/fold{fold}_notext.jsonl"
    assert not os.path.exists(out_p), out_p
    device = torch.device("cuda")
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=16)
    st = torch.load(f"checkpoints/far_vlm_cv/fold{fold}/lora.pt", map_location="cpu")
    assert not model.load_state_dict(st, strict=False).unexpected_keys
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    with torch.no_grad(), open(out_p + ".part", "w") as f:
        for i, r in enumerate(rows, 1):
            inputs, _ = build_inputs(processor, device, r, EXTRA["notext"])
            with autocast("cuda", dtype=torch.bfloat16):
                lg = model(**inputs).logits[0, -1].float()
            f.write(json.dumps({"id": r["id"], "p_vessel": torch.softmax(torch.stack([lg[y_id], lg[n_id]]), 0)[0].item()}) + "\n")
            if i % 200 == 0:
                print(f"  fold {fold} {i}/{len(rows)}", flush=True)
    os.rename(out_p + ".part", out_p)
    print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "predict", "predict_notext"]); ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "predict":
        predict(a.fold)
    else:
        predict_notext(a.fold)
