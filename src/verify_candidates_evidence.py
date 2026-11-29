"""
Phase-1 evidence-grounded verifier (2026-07-27 pivot): crop-based candidate
judgment (same crop_and_colorize as verify_candidates_vlm.py) PLUS a
structured text block of single-frame evidence (position vs. estimated
horizon, local thermal contrast/SCR, size/shape, detector confidence, simple
rule-based alternative-hypothesis scores -- see evidence_features.py).

Goal is not just a binary filter anymore but a grounded explanation: the
model must justify its answer using ONLY the given evidence + what's visible,
must not invent hull/mast/superstructure detail for targets too small to
resolve them, and must reason about why competing hypotheses (wave/glint,
horizon artifact, sensor noise) are or aren't consistent with the evidence.
"""
import argparse
import json
import time

import torch

from train_ir_vlm import load_qwen, QWEN_CKPT
from verify_candidates_vlm import crop_and_colorize
from evidence_features import build_evidence, format_evidence_text
from eval_ir_vlm_batch import extract_first_json_object

IMG_DIR = "/hdd10TB/datasets/IR1000/img"

SYSTEM_PROMPT = """\
You are a maritime infrared analyst producing an EVIDENCE-GROUNDED explanation \
for one candidate thermal target, not just a yes/no label. The image has been \
pseudo-colorized with the "magma" colormap (dark purple/black=cold, purple-> \
red->orange->pale yellow=increasingly hot); colors indicate temperature, not \
real object color. The candidate is outlined with a bright green box.

You will also be given computed evidence for this candidate. The thermal \
contrast/SCR and size numbers are directly measured from the image, so trust \
them. The position-vs-horizon estimate and alternative-hypothesis scores are \
ROUGH HEURISTICS that are often wrong (the horizon line in particular is a \
cheap gradient-based guess that can lock onto a cloud, mountain, or other \
high-contrast row) -- treat them as weak priors to weigh alongside the image, \
never as a fact that overrides what you can actually see.

CRITICAL rule: do not invent detail you cannot actually resolve. If the target \
is very small (a few pixels), you may reason about its POSITION, PERSISTENCE-\
independent brightness/contrast, and rough SHAPE (blob-like vs elongated) -- \
but you must NOT claim to see a hull, mast, superstructure, wake, or vessel \
type. State plainly when the target is too small for such detail.

Consider these alternative explanations, but only reject a real-looking blob \
because of them if the IMAGE itself supports it, not just a heuristic score: \
(1) wave/glint -- diffuse brightness varying with choppy background texture, \
no persistent well-edged blob; (2) horizon-line artifact -- a linear/diffuse \
feature spanning much of the frame width, not a compact blob; (3) sensor noise \
-- an isolated pixel-scale spike with no coherent extent; (4) fixed structure \
(bridge/dock/crane) -- part of a larger rigid man-made shape, not a separate blob.

Being at or near the horizon is NORMAL for a real vessel (distant ships appear \
there by perspective) -- it is not itself evidence against a vessel, and \
neither is the horizon ESTIMATE saying "sky" when the image shows a compact, \
distinct, warmer-than-surroundings blob: in that case, trust the image over \
the estimate. Judge primarily by whether the region is a distinct, compact, \
warmer-than-surroundings blob.

Keep your internal reasoning SHORT -- a few sentences at most. Do not re-derive \
or double-check the evidence numbers, do not restate the whole system prompt. \
Read the evidence once, look at the image once, decide, then write the JSON.

Respond with valid JSON only, schema:
{
  "is_vessel": true or false,
  "confidence": float (0-1),
  "explanation": string (1-2 sentences, grounded ONLY in the evidence above and what's actually visible -- cite the specific evidence, e.g. "SCR of 1.4 and a compact well-edged blob support..."),
  "reasoning_notes": string (1-2 sentences combining: (a) why the alternative hypotheses are/aren't consistent with this evidence, and (b) what cannot be determined at this size/quality)
}
"""

USER_PROMPT_TEMPLATE = """\
{evidence_text}

Analyze the region outlined in green using this evidence and the image. Respond with the JSON schema only."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates_jsonl", required=True)
    ap.add_argument("--stems_file", default=None)
    ap.add_argument("--limit", type=int, default=None, help="cap total candidates, for quick sampling")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    ap.add_argument("--max_time", type=float, default=75.0)
    args = ap.parse_args()

    stem_filter = None
    if args.stems_file:
        stem_filter = set(l.strip() for l in open(args.stems_file) if l.strip())

    candidates = []
    for line in open(args.candidates_jsonl):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        if stem_filter is not None and stem not in stem_filter:
            continue
        for box, score in zip(r["boxes"], r["scores"]):
            candidates.append({"file": r["file"], "box": box, "det_score": score})
    if args.limit:
        candidates = candidates[:args.limit]

    print(f"candidates to verify: {len(candidates)}")
    device = torch.device("cuda")
    model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    model.eval()

    n_parsed = 0
    lat = []
    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, c in enumerate(candidates, 1):
            img_path = f"{IMG_DIR}/{c['file']}"
            crop_img = crop_and_colorize(img_path, c["box"])
            ev = build_evidence(img_path, c["box"], c["det_score"])
            evidence_text = format_evidence_text(ev)
            user_prompt = USER_PROMPT_TEMPLATE.format(evidence_text=evidence_text)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_prompt},
                ]},
            ]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat_text], images=[crop_img], return_tensors="pt")
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            t0 = time.time()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    max_time=args.max_time, do_sample=False)
            dt = time.time() - t0
            lat.append(dt)

            answer = processor.tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            parsed = None
            raw_json = extract_first_json_object(
                answer.split("</think>", 1)[-1] if "</think>" in answer else answer)
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                except Exception:
                    parsed = None
            is_vessel = parsed.get("is_vessel") if isinstance(parsed, dict) else None
            if isinstance(is_vessel, bool):
                n_parsed += 1

            rec = {"file": c["file"], "box": c["box"], "det_score": c["det_score"],
                   "evidence": ev, "answer": answer, "parsed": parsed,
                   "is_vessel": is_vessel if isinstance(is_vessel, bool) else None,
                   "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if i % 20 == 0 or i == len(candidates):
                print(f"[{i:4d}/{len(candidates)}] parsed={n_parsed}/{i}  "
                      f"avg_lat={sum(lat)/len(lat):.2f}s", flush=True)

    print(f"done -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
