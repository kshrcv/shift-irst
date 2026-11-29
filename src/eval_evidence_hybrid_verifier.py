"""
Evaluate the hybrid evidence verifier (finetune_evidence_hybrid_verifier.py)
on the same 549 IR1000 test candidates used throughout this project --
combines the text evidence block (for citation in the written explanation)
with the learned evidence-token residual (drives the is_vessel decision),
restoring the explainability goal the plain-schema evidence-token verifier
(eval_evidence_token_verifier.py, F1=0.794 on corrected GT) deliberately
dropped.

Same custom greedy-decode approach as eval_evidence_token_verifier.py (see
that file's docstring for why model.generate() isn't used) -- only the
prompt construction (uses the evidence-text SYSTEM_PROMPT/USER_PROMPT_TEMPLATE
from verify_candidates_evidence.py) and the longer max_new_tokens (the fuller
{is_vessel, confidence, explanation, reasoning_notes} schema needs more
tokens than the plain {is_vessel, reason} schema) differ.
"""
import argparse
import json
import time

import torch

from train_ir_vlm import load_qwen, QWEN_CKPT, apply_lora
from verify_candidates_vlm import crop_and_colorize
from verify_candidates_evidence import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from evidence_features import build_evidence, format_evidence_text
from evidence_token_adapter import EvidenceTokenEncoder, evidence_to_vector, inject_evidence_residual
from eval_ir_vlm_batch import parse_model_answer

TEST_CANDIDATES = "ir_detector/results/test_candidates_v2.jsonl"
IMG_DIR = "/hdd10TB/datasets/IR1000/img"
LORA_WEIGHTS = "checkpoints/evidence_hybrid_verifier/best_lora_weights_only.pt"
EV_ENCODER_WEIGHTS = "checkpoints/evidence_hybrid_verifier/best_ev_encoder.pt"


def build_prompt_inputs(processor, device, image, evidence_text):
    user_prompt = USER_PROMPT_TEMPLATE.format(evidence_text=evidence_text)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": user_prompt},
        ]},
    ]
    inputs = processor(
        text=[processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)],
        images=[image], return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
    image_grid_thw = inputs["image_grid_thw"].to(device)
    return input_ids, attention_mask, pixel_values, image_grid_thw


@torch.no_grad()
def generate_greedy(core, qmodel, tokenizer, input_ids, attn_mask, pixel_values,
                     image_grid_thw, ev_encoder, ev_vec, max_new_tokens=350, no_injection=False):
    base_embeds = qmodel.get_input_embeddings()(input_ids)
    image_outputs = qmodel.get_image_features(pixel_values, image_grid_thw, return_dict=True)
    image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(base_embeds.device, base_embeds.dtype)
    deepstack_image_embeds = image_outputs.deepstack_features

    image_mask, _ = qmodel.get_placeholder_mask(input_ids, inputs_embeds=base_embeds, image_features=image_embeds)
    fused_embeds = base_embeds.masked_scatter(image_mask, image_embeds)
    position_ids = qmodel.compute_3d_position_ids(
        input_ids=input_ids, inputs_embeds=fused_embeds, image_grid_thw=image_grid_thw, attention_mask=attn_mask)
    visual_pos_masks = image_mask[..., 0]

    if not no_injection:
        ev_tok = ev_encoder(ev_vec.unsqueeze(0).to(fused_embeds.device))
        fused_embeds = inject_evidence_residual(fused_embeds, image_mask, ev_tok)

    seq_len = input_ids.shape[1]
    generated_ids = []
    past_key_values = None
    cur_attn_mask = attn_mask
    next_embeds = fused_embeds
    next_position_ids = position_ids
    cache_position = torch.arange(seq_len, device=input_ids.device)

    for step in range(max_new_tokens):
        lm_out = qmodel.language_model(
            input_ids=None, position_ids=next_position_ids, attention_mask=cur_attn_mask,
            inputs_embeds=next_embeds, past_key_values=past_key_values, use_cache=True,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks if step == 0 else None,
            deepstack_visual_embeds=deepstack_image_embeds if step == 0 else None)
        hidden_states = lm_out[0]
        past_key_values = lm_out.past_key_values
        logits = core.lm_head(hidden_states[:, -1:, :])
        next_id = logits[0, -1].argmax().item()
        if next_id == tokenizer.eos_token_id:
            break
        generated_ids.append(next_id)

        next_token_tensor = torch.tensor([[next_id]], device=input_ids.device)
        next_embeds = qmodel.get_input_embeddings()(next_token_tensor)
        cur_attn_mask = torch.cat([cur_attn_mask, torch.ones(1, 1, dtype=cur_attn_mask.dtype,
                                                               device=cur_attn_mask.device)], dim=1)
        cur_pos = seq_len + step
        next_position_ids = torch.full((3, 1, 1), cur_pos, dtype=position_ids.dtype, device=position_ids.device)
        cache_position = torch.tensor([cur_pos], device=input_ids.device)

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems_file", default=None)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=350)
    ap.add_argument("--lora_weights", default=LORA_WEIGHTS,
                     help="override for multi-seed runs, e.g. checkpoints/evidence_hybrid_verifier_seed123/best_lora_weights_only.pt")
    ap.add_argument("--ev_encoder_weights", default=EV_ENCODER_WEIGHTS,
                     help="override for multi-seed runs, e.g. checkpoints/evidence_hybrid_verifier_seed123/best_ev_encoder.pt")
    ap.add_argument("--n_tokens", type=int, default=1,
                     help="must match the n_tokens used to train the loaded checkpoint")
    ap.add_argument("--no_alt_scores", action="store_true",
                     help="must match whether the loaded checkpoint was trained with --no_alt_scores")
    ap.add_argument("--candidates_file", default=TEST_CANDIDATES,
                     help="override to run against a different candidate set, e.g. ir_detector/results/val_candidates_v2.jsonl for threshold-tuning on held-out val rather than test")
    ap.add_argument("--no_injection", action="store_true",
                     help="must match whether the loaded checkpoint was trained with --no_injection "
                          "(finetune_evidence_hybrid_verifier.py); skips inject_evidence_residual at "
                          "eval time too, so the ev_encoder weights (if any) are loaded but unused")
    args = ap.parse_args()
    evidence_dim = 6 if args.no_alt_scores else 9

    device = torch.device("cuda")
    model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    core = model
    qmodel = core.model
    hidden_size = core.config.text_config.hidden_size

    apply_lora(model, torch.nn.Module(), lora_r=16)
    lora_state = torch.load(args.lora_weights, map_location=device)
    missing, unexpected = core.load_state_dict(lora_state, strict=False)
    assert len(unexpected) == 0, f"unexpected keys: {unexpected}"
    print(f"loaded {len(lora_state)} LoRA tensors from {args.lora_weights} ({len(missing)} other keys left at base-model init, expected)")

    ev_encoder = EvidenceTokenEncoder(hidden_size, n_tokens=args.n_tokens, evidence_dim=evidence_dim).to(device)
    ev_encoder.load_state_dict(torch.load(args.ev_encoder_weights, map_location=device))
    ev_encoder.eval()
    core.eval()
    print("Loaded hybrid evidence verifier (LoRA + evidence encoder).")

    stem_filter = None
    if args.stems_file:
        stem_filter = set(l.strip() for l in open(args.stems_file) if l.strip())

    candidates = []
    for line in open(args.candidates_file):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        if stem_filter is not None and stem not in stem_filter:
            continue
        for box, score in zip(r["boxes"], r["scores"]):
            candidates.append({"file": r["file"], "box": box, "det_score": score})
    print(f"candidates to verify: {len(candidates)}")

    n_parsed = 0
    lat = []
    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, c in enumerate(candidates, 1):
            img_path = f"{IMG_DIR}/{c['file']}"
            crop_img = crop_and_colorize(img_path, c["box"])
            ev = build_evidence(img_path, c["box"], c["det_score"])
            ev_vec = evidence_to_vector(ev, include_alt_scores=not args.no_alt_scores)
            evidence_text = format_evidence_text(ev)

            input_ids, attn_mask, pixel_values, image_grid_thw = build_prompt_inputs(
                processor, device, crop_img, evidence_text)

            t0 = time.time()
            answer = generate_greedy(core, qmodel, processor.tokenizer, input_ids, attn_mask,
                                      pixel_values, image_grid_thw, ev_encoder, ev_vec,
                                      max_new_tokens=args.max_new_tokens, no_injection=args.no_injection)
            dt = time.time() - t0
            lat.append(dt)

            parsed = parse_model_answer(answer)
            is_vessel = None
            if parsed is not None and isinstance(parsed.get("is_vessel"), bool):
                is_vessel = parsed["is_vessel"]
                n_parsed += 1

            rec = {"file": c["file"], "box": c["box"], "det_score": c["det_score"],
                   "evidence": ev, "answer": answer, "parsed": parsed,
                   "is_vessel": is_vessel, "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if i % 50 == 0 or i == len(candidates):
                print(f"[{i:4d}/{len(candidates)}] parsed={n_parsed}/{i}  "
                      f"avg_lat={sum(lat)/len(lat):.2f}s", flush=True)

    print(f"done -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
