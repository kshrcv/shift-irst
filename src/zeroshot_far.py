"""
Zero-shot VLM baselines for the far verifier (2026-11-09): untuned VLMs with the SAME inputs as VLM v2
(system prompt, context + detail images, evidence text; finetune_far_vlm_cv.prompt_text) on the moreDB
candidates and the IR1000 test candidates of cv_manifest.

  models     qwen3vl8b (our backbone, untuned), qwen3vl32b_think (empty think block), qwen35_27b, qwen25vl72b
  conditions full (images + evidence text), noText (images only)
  score      P(yes) = sum p(yes-variants) / (sum p(yes-variants) + sum p(no-variants)) at the first answer token

  python zeroshot_far.py --model M [--limit N]  -> results/far_zeroshot/{M}_{cond}.jsonl
"""
import argparse, glob, json, os
import torch

HUB = "~/.cache/huggingface/hub"
MODELS = {"qwen3vl8b": "Qwen--Qwen3-VL-8B-Instruct", "qwen3vl32b_think": "Qwen--Qwen3-VL-32B-Thinking",
          "qwen35_27b": "Qwen--Qwen3.5-27B", "qwen25vl72b": "Qwen--Qwen2.5-VL-72B-Instruct"}
RD = "results/far_zeroshot"
RULES = ("How to use the evidence: a vessel floats on the sea, so its bottom lies on or below the sea horizon; an object "
         "whose bottom is above the horizon does not stand on the sea and is land, cloud or sky clutter. Range and "
         "apparent length follow from the camera geometry; vessels are about 5 to 150 m long, so an implied length far "
         "outside this range argues against a vessel. A band just above the horizon that is much warmer than the sky "
         "(large positive step) means land or coast behind the candidate, where islets and coastal structures are "
         "common. A candidate that lies largely inside a confident detection is a part of that vessel, not a separate "
         "target. When the target has few signal pixels its appearance is unreliable, so rely on the geometry.")


def snap(m):
    return sorted(glob.glob(f"{HUB}/models--{MODELS[m]}/snapshots/*"))[-1]


def load(m):
    from transformers import AutoProcessor
    path = snap(m)
    proc = AutoProcessor.from_pretrained(path)
    kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if m == "qwen35_27b":
        from transformers import Qwen3_5ForConditionalGeneration as C
    elif m == "qwen25vl72b":
        from transformers import Qwen2_5_VLForConditionalGeneration as C
    else:
        from transformers import Qwen3VLForConditionalGeneration as C
    return C.from_pretrained(path, **kw).eval(), proc


def ids(tok, words):
    out = set()
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) >= 1:
            out.add(e[0])
    return sorted(out)


def main():
    from PIL import Image
    from finetune_far_vlm import SYSTEM_PROMPT
    from finetune_far_vlm_cv import prompt_text, IN_DIR
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--prefill", action="store_true", help="assistant turn prefilled with 'The answer is' (models that do not answer first)")
    ap.add_argument("--rules", action="store_true", help="system prompt also states how to use the evidence (reviewer A8); full only")
    a = ap.parse_args()
    sysp = SYSTEM_PROMPT + (" " + RULES if a.rules else "")
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    rows = [r for r in rows if r["data"] == "moredb" or r.get("split") == "test"]
    if a.limit:
        rows = rows[:a.limit // 2] + rows[-a.limit // 2:]
    model, proc = load(a.model)
    tok = proc.tokenizer
    Y = ids(tok, ["yes", "Yes", " yes", " Yes", "YES", " YES"]); N = ids(tok, ["no", "No", " no", " No", "NO", " NO"])
    print("yes ids", Y, "no ids", N, flush=True)
    os.makedirs(RD, exist_ok=True)
    dev = next(model.parameters()).device
    for cond, drop in ((("full", None),) if a.rules else (("full", None), ("noText", "text"))):
        fn = f"{RD}/{a.model}_{cond}{'_rules' if a.rules else ''}{'_pf' if a.prefill else ''}{'_test' if a.limit else ''}.jsonl"
        done = {json.loads(l)["id"] for l in open(fn)} if os.path.exists(fn) else set()
        with open(fn, "a") as f, torch.no_grad():
            for i, r in enumerate(rows, 1):
                if r["id"] in done:
                    continue
                imgs = [Image.open(f"{IN_DIR}/{r['pool']}/{r['id']}_{v}.png").convert("RGB") for v in ("context", "detail")]
                msgs = [{"role": "system", "content": sysp},
                        {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                     {"type": "text", "text": prompt_text(r, drop)}]}]
                p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                if a.model == "qwen3vl32b_think" and not p.rstrip().endswith("</think>"):
                    p = p + ("" if p.endswith("<think>\n") else "<think>\n") + "\n</think>\n\n"
                if a.prefill:
                    p = p + "The answer is"
                if i == 1:
                    print(repr(p[-200:]), flush=True)
                inp = proc(text=[p], images=imgs, return_tensors="pt").to(dev)
                lg = model(**inp).logits[0, -1].float()
                pr = torch.softmax(lg, -1)
                py, pn = pr[Y].sum().item(), pr[N].sum().item()
                top = tok.decode([int(lg.argmax())])
                f.write(json.dumps({"id": r["id"], "p_vessel": py / max(py + pn, 1e-12), "mass": py + pn, "top": top}) + "\n")
                if i % 200 == 0:
                    print(f"  {cond} {i}/{len(rows)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
