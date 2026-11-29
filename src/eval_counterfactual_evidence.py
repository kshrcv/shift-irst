"""
Counterfactual faithfulness test for the hybrid evidence verifier
(eval_evidence_hybrid_verifier.py), answering two reviewer questions on the
INFPHY submission: does the decision actually follow the evidence (and
through which channel -- injected vector vs. prompt text), and what does the
image contribute beyond the 9-dim evidence vector.

Each test candidate is paired with a fixed "donor" candidate of the OPPOSITE
ground-truth label (GT-matched vs. unmatched, greedy IoU>=0.3, same protocol
as analyze_1248_pipeline_all.py) drawn from a different image. The pairing is
deterministic (--pair_seed), so every checkpoint/condition sees the same
donors. Conditions:

  swap_both   donor vector injected + donor evidence text, own image
  swap_vec    donor vector injected,   own evidence text,   own image
  swap_text   own vector injected,     donor evidence text, own image
  swap_image  own vector + own text,   donor's crop as the image

The unmodified condition is the existing results/evidence_hybrid_rtdetrx_1248_seed*_test.jsonl.
"""
import argparse
import json
import random
import time

import torch

from train_ir_vlm import load_qwen, QWEN_CKPT, apply_lora
from verify_candidates_vlm import crop_and_colorize
from evidence_features import build_evidence, format_evidence_text
from evidence_token_adapter import EvidenceTokenEncoder, evidence_to_vector
from eval_ir_vlm_batch import parse_model_answer
from eval_evidence_hybrid_verifier import build_prompt_inputs, generate_greedy, IMG_DIR
from analyze_1248_pipeline_all import load_gt
from analyze_pipeline_results import iou

CONDITIONS = ["swap_both", "swap_vec", "swap_text", "swap_image"]


def label_candidates(candidates, gt, iou_thr=0.3):
    """Per-candidate GT label under the same greedy highest-IoU-first one-to-one
    matching used for every F1 in this project (analyze_pipeline_results.match_and_count)."""
    by_stem = {}
    for i, c in enumerate(candidates):
        by_stem.setdefault(c["file"].rsplit(".", 1)[0], []).append(i)
    labels = [False] * len(candidates)
    for stem, idxs in by_stem.items():
        pairs = []
        for gi, g in enumerate(gt.get(stem, [])):
            for ci in idxs:
                v = iou(g, candidates[ci]["box"])
                if v >= iou_thr:
                    pairs.append((v, gi, ci))
        pairs.sort(reverse=True)
        used_g, used_c = set(), set()
        for v, gi, ci in pairs:
            if gi in used_g or ci in used_c:
                continue
            used_g.add(gi)
            used_c.add(ci)
            labels[ci] = True
    return labels


def assign_donors(candidates, labels, pair_seed):
    rng = random.Random(pair_seed)
    pos = [i for i, l in enumerate(labels) if l]
    neg = [i for i, l in enumerate(labels) if not l]
    donors = []
    for i, c in enumerate(candidates):
        pool = neg if labels[i] else pos
        while True:
            d = rng.choice(pool)
            if candidates[d]["file"] != c["file"]:
                break
        donors.append(d)
    return donors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--lora_weights", required=True)
    ap.add_argument("--ev_encoder_weights", required=True)
    ap.add_argument("--candidates_file", default="ir_detector/results/test_candidates_rtdetrx.jsonl")
    ap.add_argument("--gt_split", default="test")
    ap.add_argument("--pair_seed", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=550)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test on the first N candidates only")
    args = ap.parse_args()

    candidates = []
    for line in open(args.candidates_file):
        r = json.loads(line)
        for box, score in zip(r["boxes"], r["scores"]):
            candidates.append({"file": r["file"], "box": box, "det_score": score})
    labels = label_candidates(candidates, load_gt(args.gt_split))
    donors = assign_donors(candidates, labels, args.pair_seed)
    print(f"candidates: {len(candidates)} ({sum(labels)} GT-matched / {len(labels) - sum(labels)} unmatched)")

    device = torch.device("cuda")
    model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    core = model
    qmodel = core.model
    hidden_size = core.config.text_config.hidden_size

    apply_lora(model, torch.nn.Module(), lora_r=16)
    lora_state = torch.load(args.lora_weights, map_location=device)
    missing, unexpected = core.load_state_dict(lora_state, strict=False)
    assert len(unexpected) == 0, f"unexpected keys: {unexpected}"
    ev_encoder = EvidenceTokenEncoder(hidden_size, n_tokens=1, evidence_dim=9).to(device)
    ev_encoder.load_state_dict(torch.load(args.ev_encoder_weights, map_location=device))
    ev_encoder.eval()
    core.eval()
    print(f"Loaded {args.lora_weights}; condition={args.condition}")

    ev_cache = {}

    def evidence_of(i):
        if i not in ev_cache:
            c = candidates[i]
            ev_cache[i] = build_evidence(f"{IMG_DIR}/{c['file']}", c["box"], c["det_score"])
        return ev_cache[i]

    n_parsed = 0
    lat = []
    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, c in enumerate(candidates[:args.limit]):
            d = donors[i]
            own_ev, donor_ev = evidence_of(i), evidence_of(d)
            vec_ev = donor_ev if args.condition in ("swap_both", "swap_vec") else own_ev
            text_ev = donor_ev if args.condition in ("swap_both", "swap_text") else own_ev
            img_c = candidates[d] if args.condition == "swap_image" else c

            crop_img = crop_and_colorize(f"{IMG_DIR}/{img_c['file']}", img_c["box"])
            ev_vec = evidence_to_vector(vec_ev, include_alt_scores=True)
            input_ids, attn_mask, pixel_values, image_grid_thw = build_prompt_inputs(
                processor, device, crop_img, format_evidence_text(text_ev))

            t0 = time.time()
            answer = generate_greedy(core, qmodel, processor.tokenizer, input_ids, attn_mask,
                                      pixel_values, image_grid_thw, ev_encoder, ev_vec,
                                      max_new_tokens=args.max_new_tokens)
            dt = time.time() - t0
            lat.append(dt)

            parsed = parse_model_answer(answer)
            is_vessel = None
            if parsed is not None and isinstance(parsed.get("is_vessel"), bool):
                is_vessel = parsed["is_vessel"]
                n_parsed += 1

            rec = {"idx": i, "file": c["file"], "box": c["box"], "det_score": c["det_score"],
                   "gt_label": labels[i], "condition": args.condition,
                   "donor_idx": d, "donor_file": candidates[d]["file"], "donor_box": candidates[d]["box"],
                   "donor_gt_label": labels[d],
                   "evidence_vec_src": "donor" if vec_ev is donor_ev else "own",
                   "evidence_text_src": "donor" if text_ev is donor_ev else "own",
                   "image_src": "donor" if img_c is not c else "own",
                   "own_evidence": own_ev, "donor_evidence": donor_ev,
                   "answer": answer, "parsed": parsed, "is_vessel": is_vessel, "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if (i + 1) % 50 == 0 or i + 1 == len(candidates[:args.limit]):
                print(f"[{i + 1:4d}/{len(candidates)}] parsed={n_parsed}/{i + 1}  "
                      f"avg_lat={sum(lat) / len(lat):.2f}s", flush=True)

    print(f"done -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
