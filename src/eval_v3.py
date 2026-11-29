"""
Evaluation of far VLM v3 (decision + grounded causal rationale), 2026-11-07.

  decision      AUC per dataset / pixel bin vs VLM v2 and HGB (cross-fitted), ECE
  grounding     numbers in the generated steps 1-4 vs the numbers the input
                evidence implies (reference rationale for the same row):
                precision (generated numbers that are correct) and recall
  causality     (a) the conclusion's verdict agrees with the first-line
                decision; (b) the conclusion's 'because' / 'despite' checks
                agree with the checks implied by the measurements
  faithfulness  basis items vs the v3 model's OWN counterfactual support
                (recomputed, signed by its decision): agreement of the first
                decisive item with the counterfactual top item (+ chance),
                mean support of the first decisive item vs a random item,
                decision flips when it is removed; 'against' items should
                have negative support
  external      the same for fold -1 (IR1000-only model on IR_moreDB)

  python eval_v3.py        -> results/far_vlm_v3/eval.txt
  python eval_v3.py v31    -> results/far_vlm_v31/eval.txt (v3.1 rules; no generated basis -> no faithfulness block)
"""
import json
import re
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from eval_far import feats
from eval_far_cv import preds
from rationale_targets import ITEMS, checks, rationale, step_geometry

import sys

V31 = len(sys.argv) > 1 and sys.argv[1] == "v31"
RD = "results/far_vlm_v31" if V31 else "results/far_vlm_v3"
if V31:
    import rationale_targets_v31 as R31
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
BINS = [(0, 12, "<=12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px"), (0, 10 ** 9, "all")]


def ece(y, p, n=10):
    b = np.minimum((p * n).astype(int), n - 1)
    return sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any())


def steps(text):
    out = {}
    for line in text.split("\n"):
        m = re.match(r"\s*(\d) ([A-Za-z ]+):\s*(.*)", line)
        if m:
            out[int(m.group(1))] = m.group(3)
    return out


def nums(s):
    return [float(v) for v in NUM.findall(s)]


def basis_items(s):
    """-> decisive list, supporting list, against list (item names in order)"""
    d, sp, ag = [], [], []
    for part in s.split(";"):
        names = [t for t in ITEMS if t in part]
        names.sort(key=part.index)
        if "decisive" in part:
            d += names
        elif "supporting" in part:
            sp += names
        elif "other way" in part:
            ag += names
    return d, sp, ag


def load_rows():
    return {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}


def main():
    rows = load_rows()
    R = list(rows.values())
    L = [f"Far VLM {'v3.1' if V31 else 'v3'}: decision + grounded causal rationale", ""]

    # ---------------- decision
    P3 = {}
    for k in range(5):
        for l in open(f"{RD}/fold{k}_pred.jsonl"):
            o = json.loads(l)
            P3[o["id"]] = o["p_vessel"]
    P2 = preds("results/far_vlm_cv", "full", range(5))
    X = np.array([feats(r) + [r["npix"]] for r in R], float)
    y = np.array([r["label"] for r in R])
    fold = np.array([r["fold"] for r in R])
    hgb = np.zeros(len(R))
    for k in range(5):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
        hgb[fold == k] = m.fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]
    v3 = np.array([P3[r["id"]] for r in R])
    v2 = np.array([P2[r["id"]] for r in R])
    det = np.array([r["score"] for r in R])
    npx = np.array([r["npix_eval"] for r in R])
    data = np.array([r["data"] for r in R])
    L.append("== decision (cross-fitted, out-of-video) ==")
    L.append(f"{'data':7s} {'pixels':9s} {'n':>5s} {'pos':>4s} {'det':>6s} {'HGB':>6s} {'v2':>6s} {'v3x':>6s}   ECE v2 / v3x")
    for ds in ("moredb", "ir1000"):
        for lo, hi, name in BINS:
            s = (data == ds) & (npx >= lo) & (npx <= hi)
            if y[s].sum() < 5 or (~y[s]).sum() < 5:
                continue
            L.append(f"{ds:7s} {name:9s} {s.sum():5d} {y[s].sum():4d} " + " ".join(
                f"{roc_auc_score(y[s], v[s]):6.3f}" for v in (det, hgb, v2, v3)) + f"   {ece(y[s], v2[s]):.3f} / {ece(y[s], v3[s]):.3f}")
    L.append("")
    for tag, folds in (("cross-fitted", range(5)), ("external (IR1000-only model)", [-1])):
        rationale_eval(rows, folds, tag, L)
    txt = "\n".join(L)
    print(txt)
    open(f"{RD}/eval.txt", "w").write(txt + "\n")


def rationale_eval(rows, folds, tag, L):
    G, C, Pd = {}, {}, {}
    for k in folds:
        for l in open(f"{RD}/fold{k}_gen.jsonl"):
            o = json.loads(l)
            G[o["id"]] = o["text"]
        for l in open(f"{RD}/fold{k}_cf.jsonl"):
            o = json.loads(l)
            C[o["id"]] = o
        for l in open(f"{RD}/fold{k}_pred.jsonl"):
            o = json.loads(l)
            Pd[o["id"]] = o["p_vessel"]
    L.append(f"== rationales: {tag} ({len(G)} generated, {len(C)} with counterfactuals) ==")
    # grounding + causality on every generated rationale
    prec, rec, verdict_ok, chk_ok, n_steps, interp = [], [], [], [], [], {}
    for i, t in G.items():
        r = rows[i]
        st = steps(t)
        n_steps.append(len(st))
        ref = steps(R31.rationale(r) if V31 else rationale(r, None, 0.5))
        gen_n = [v for k in (1, 2, 3) for v in nums(st.get(k, ""))]
        ref_n = [v for k in (1, 2, 3) for v in nums(ref.get(k, ""))]
        gen_n += nums(st.get(4, ""))
        ref_n += nums(ref.get(4, ""))
        cg, cr = Counter(gen_n), Counter(ref_n)
        hit = sum((cg & cr).values())
        if gen_n:
            prec.append(hit / len(gen_n))
        if ref_n:
            rec.append(hit / len(ref_n))
        first = t.strip().split("\n")[0].strip().lower()
        concl = st.get(5, "").lower()
        verdict_ok.append(("not a vessel" in concl) == first.startswith("no") and concl != "")
        if V31:
            _, Lm = R31.step_geometry(r, r["meas"])
            pro, con = R31.checks(r, "TGBRD", Lm)
        else:
            _, Lm = step_geometry(r["meas"]) if r["meas"]["position"] != "above" else (None, None)
            pro, con = checks(r, "TGBRD", Lm)
        for k in (1, 2, 3, 4):
            interp.setdefault(k, []).append(NUM.sub("#", st.get(k, "")).strip() == NUM.sub("#", ref.get(k, "")).strip())
        stated = [c for c in pro + con if c.split(" ")[0] in concl or c in concl]
        expected = pro + con
        chk_ok.append(np.mean([c in concl for c in expected]) if expected else 1.0)
    L.append(f"  steps present: {np.mean([n == (5 if V31 else 6) for n in n_steps]):.2f} of rationales have all 6 steps")
    L.append(f"  numeric grounding (steps 1-4): precision {np.mean(prec):.3f}, recall {np.mean(rec):.3f}")
    L.append("  interpretation = rule (step text with numbers masked equals the reference): "
             + ", ".join(f"step {k} {np.mean(v):.3f}" for k, v in interp.items()))
    L.append(f"  causal consistency: conclusion verdict = decision {np.mean(verdict_ok):.3f}; "
             f"conclusion states the measured checks {np.mean(chk_ok):.3f}")
    if V31:
        L.append("")
        return
    # faithfulness on moreDB rows with counterfactuals
    agree, sup_c, sup_r, flip_c, flip_t, against_neg, top_list, cite_list = [], [], [], [], [], [], [], []
    by_bin = {name: [] for _, _, name in BINS}
    for i, o in C.items():
        if i not in G:
            continue
        p = Pd[i]
        sg = 1 if p >= 0.5 else -1
        s = {t: sg * (p - o[t]) for t in ITEMS}
        d, sp, ag = basis_items(steps(G[i]).get(6, ""))
        top = max(s, key=s.get)
        cited = d[0] if d else (sp[0] if sp else None)
        if cited is None:
            continue
        agree.append(cited == top)
        sup_c.append(s[cited])
        sup_r.append(np.mean(list(s.values())))
        flip_c.append((o[cited] >= 0.5) != (p >= 0.5))
        flip_t.append((o[top] >= 0.5) != (p >= 0.5))
        against_neg += [s[t] < 0 for t in ag]
        top_list.append(top)
        cite_list.append(cited)
        n = rows[i]["npix_eval"]
        for lo, hi, name in BINS:
            if lo <= n <= hi:
                by_bin[name].append((cited == top, s[cited], s[top], (o[cited] >= 0.5) != (p >= 0.5)))
    ct, cc = Counter(top_list), Counter(cite_list)
    chance = sum(ct[k] * cc[k] for k in ct) / max(1, len(top_list)) ** 2
    L.append(f"  faithfulness (moreDB, n={len(agree)}): first cited item = counterfactual top {np.mean(agree):.3f} "
             f"(chance {chance:.3f}); support cited {np.mean(sup_c):+.3f} vs random item {np.mean(sup_r):+.3f}; "
             f"decision flips when removed: cited {100 * np.mean(flip_c):.0f}% vs top {100 * np.mean(flip_t):.0f}%; "
             f"'against' items with negative support {np.mean(against_neg) if against_neg else float('nan'):.2f} (n={len(against_neg)})")
    for _, _, name in BINS:
        b = by_bin[name]
        if b:
            a = np.array(b, float)
            L.append(f"    {name:9s} n={len(b):4d} agree {a[:, 0].mean():.2f}  support cited {a[:, 1].mean():+.3f} "
                     f"top {a[:, 2].mean():+.3f}  flips {100 * a[:, 3].mean():.0f}%")
    L.append("    cited: " + ", ".join(f"{k} {v}" for k, v in cc.most_common()) + " | top: "
             + ", ".join(f"{k} {v}" for k, v in ct.most_common()))
    L.append("")


if __name__ == "__main__":
    main()
