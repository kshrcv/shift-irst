"""
Post-hoc basis for far VLM v3 (2026-11-08): step 6 of each generated rationale
is replaced by the basis computed from the v3 model's OWN counterfactuals
(p(full) - p(without item), signed by its own decision), so the stated basis is
faithful by construction; steps 1-5 stay as generated.
Reports, cross-fitted and external (IR_moreDB):
  - which items are decisive per pixel bin (the thesis: context/geometry take
    over as pixels shrink)
  - coherence: the generated conclusion (step 5) mentions the check that belongs
    to the decisive measured item (geometry -> sea surface / length / proportions,
    target measurements -> contrast, background -> land strip, relations -> inside
    a detection)
  - how often the generated basis already matched the post-hoc one

Level 2 (group counterfactuals, group_cf.py): removing the whole target side
(detail image + T) and the whole context side (scene image + G, B, R) catches
evidence that is redundant item by item; the basis states both levels.

  python posthoc_basis.py -> results/far_vlm_v3/fold{k}_gen_final.jsonl, posthoc_basis.txt
"""
import json
from collections import Counter

import numpy as np

from eval_v3 import basis_items, steps
from rationale_targets import ITEMS, step_basis

import sys

RD = "results/far_vlm_v31" if len(sys.argv) > 1 and sys.argv[1] == "v31" else "results/far_vlm_v3"
BINS = [(0, 12, "<=12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px"), (0, 10 ** 9, "all")]
CUE = {"horizon geometry": ("sea surface", " m ", "vessel-sized", "proportions", "too short", "too long", "taller", "flat", "marginal"),
       "target measurements": ("contrast",), "horizon background": ("land strip",),
       "relations": ("already detected",)}
SHORT = {"target appearance": "tgtImg", "scene image": "sceneImg", "target measurements": "tgtMeas",
         "horizon geometry": "geom", "horizon background": "bg", "relations": "rel", "detector confidence": "det"}


GROUP_TXT = {"context evidence": "the context evidence as a whole (scene image, horizon geometry, background, relations)",
             "target evidence": "the target evidence as a whole (target appearance and measurements)"}


def level(v):
    return "decisive" if v >= 0.15 else "supporting" if v >= 0.05 else "against" if v <= -0.05 else "not needed"


def group_sentence(gs, conf):
    lv = {g: level(v) for g, v in gs.items()}
    if all(v == "not needed" for v in lv.values()):
        return ("Taken together, neither the context side nor the target side alone is needed: each independently "
                "supports the decision." if conf >= 0.9 else
                "Taken together, neither the context side nor the target side changes the decision when removed.")
    parts = []
    for g in ("context evidence", "target evidence"):
        lv = level(gs[g])
        parts.append(f"{GROUP_TXT[g]} is " + {"decisive": "decisive", "supporting": "supporting",
                                               "against": "pointing the other way",
                                               "not needed": "not needed for this decision"}[lv])
    return "Taken together, " + "; ".join(parts) + "."


def run(folds, tag, rows, L, ex):
    rec = []
    for k in folds:
        cf = {json.loads(l)["id"]: json.loads(l) for l in open(f"{RD}/fold{k}_cf.jsonl")}
        try:
            gcf = {json.loads(l)["id"]: json.loads(l) for l in open(f"{RD}/fold{k}_gcf.jsonl")}
        except FileNotFoundError:  # v3.1: group counterfactuals are in the cf file
            gcf = cf
        pd = {json.loads(l)["id"]: json.loads(l)["p_vessel"] for l in open(f"{RD}/fold{k}_pred.jsonl")}
        out = open(f"{RD}/fold{k}_gen_final.jsonl", "w")
        for l in open(f"{RD}/fold{k}_gen.jsonl"):
            o = json.loads(l)
            i, t = o["id"], o["text"]
            if i in cf:
                p = pd[i]
                dec = p >= 0.5
                sg = 1 if dec else -1
                s = {it: sg * (p - cf[i][it]) for it in ITEMS}
                gs = {g: sg * (p - gcf[i][g]) for g in GROUP_TXT}
                new6 = step_basis(s, "TGBRD", p, dec, rows[i]["npix"])
                conf = p if dec else 1 - p
                if conf >= 0.9:
                    new6 = new6.replace("no single item is decisive; the evidence agrees only weakly",
                                        "no single item is decisive (the evidence is redundant: removing any one item "
                                        "leaves the decision unchanged)")
                b6, unc = new6.rsplit(" Uncertainty:", 1)
                new6 = b6 + " " + group_sentence(gs, conf) + " Uncertainty:" + unc
                lines = [x for x in t.split("\n") if not x.strip().startswith("6 ")]
                gen_d, _, _ = basis_items(steps(t).get(6, "")) if "\n6 " in t else ([], [], [])
                t = "\n".join(lines) + "\n" + new6
                post_d, post_s, _ = basis_items(b6[2:])
                concl = steps(t).get(5, "").lower()
                top = max(s, key=s.get)
                coh = (any(c in " " + concl + " " for c in CUE[top]) if top in CUE else None)
                rec.append(dict(id=i, npix=rows[i]["npix_eval"], top=top, s=s[top], dec=post_d, supp=post_s,
                                gen_match=(gen_d[:1] == post_d[:1]) if post_d and "\n6 " in o["text"] else None, coh=coh,
                                correct=dec == bool(rows[i]["label"]), cls=rows[i].get("cls"),
                                gc=gs["context evidence"], gt=gs["target evidence"]))
                ex.append(dict(tag=tag, id=i, p=p, text=t, s=s, gs=gs))
            out.write(json.dumps({"id": i, "text": t, "basis": "posthoc" if i in cf else "generated"}) + "\n")
    L.append(f"== {tag} (n={len(rec)} moreDB rationales with post-hoc basis) ==")
    for lo, hi, name in BINS:
        b = [r for r in rec if lo <= r["npix"] <= hi]
        if not b:
            continue
        n = len(b)
        dc = Counter(r["dec"][0] if r["dec"] else "none decisive" for r in b)
        anyd = Counter(t for r in b for t in r["dec"])
        coh = [r["coh"] for r in b if r["coh"] is not None]
        gm = [r["gen_match"] for r in b if r["gen_match"] is not None]
        L.append(f"[{name}] n={n}")
        nd = [r for r in b if not r["dec"]]
        gl = Counter("both sides" if r["gc"] >= .15 and r["gt"] >= .15 else "context side" if r["gc"] >= .15
                     else "target side" if r["gt"] >= .15 else "neither (weak)" for r in nd)
        L.append(f"  no single decisive item ({100 * len(nd) / n:.0f}%) -> decisive at group level: "
                 + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in gl.most_common()))
        L.append(f"  group support (all rows): context {np.mean([r['gc'] for r in b]):+.3f}, target {np.mean([r['gt'] for r in b]):+.3f}; "
                 f"context > target in {100 * np.mean([r['gc'] > r['gt'] for r in b]):.0f}%; "
                 f"no decisive item at either level {100 * np.mean([not r['dec'] and r['gc'] < .15 and r['gt'] < .15 for r in b]):.0f}%")
        L.append("  top decisive item: " + ", ".join(f"{SHORT.get(k, k)} {100 * v / n:.0f}%" for k, v in dc.most_common()))
        L.append("  item decisive at all: " + ", ".join(f"{SHORT[k]} {100 * v / n:.0f}%" for k, v in anyd.most_common()))
        L.append(f"  context-side (geom/bg/rel/sceneImg) top: {100 * np.mean([r['top'] in ('horizon geometry', 'horizon background', 'relations', 'scene image') for r in b]):.0f}%"
                 f"  target-side (tgtImg/tgtMeas) top: {100 * np.mean([r['top'] in ('target appearance', 'target measurements') for r in b]):.0f}%")
        L.append(f"  conclusion mentions the check of the decisive measured item: {np.mean(coh):.2f} (n={len(coh)}); "
                 f"generated basis had the same first decisive item: {np.mean(gm):.2f} (n={len(gm)})")
        for corr in (True, False):
            c = [r for r in b if r["correct"] == corr]
            if c:
                L.append(f"  {'correct' if corr else 'wrong  '} n={len(c):4d}: top support {np.mean([r['s'] for r in c]):+.3f}, "
                         f"none decisive {100 * np.mean([not r['dec'] for r in c]):.0f}%")
    L.append("")


def main():
    rows = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}
    L, ex = ["Post-hoc (own-counterfactual) basis for far VLM v3 rationales, IR_moreDB", ""], []
    run(range(5), "cross-fitted", rows, L, ex)
    run([-1], "external (IR1000-only model)", rows, L, ex)
    txt = "\n".join(L)
    print(txt)
    open(f"{RD}/posthoc_basis.txt", "w").write(txt + "\n")
    json.dump(ex, open(f"{RD}/posthoc_records.json", "w"))

if __name__ == "__main__":
    main()
