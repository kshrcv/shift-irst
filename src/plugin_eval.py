"""
Table C (2026-11-09): verifier (VLM v2, out-of-fold) as a false-alarm filter behind SOTA IRSTD nets,
IR1000 test 249 images / 731 GT boxes, Pd and FA components per image as metrics_irstd.py.
Only components inside the verifier's gate (plugin_pool.py) can be rejected by a filter; the others are kept.
  IRSTD thr (all)   the net's own max prob, any component may be rejected (raising its threshold)
  IRSTD thr (gate)  the same, but only gated components may be rejected (same scope as the filters)
  + RT-DETR (gate)  detector score of the overlapping RT-DETR candidate (0 if none)
  + verifier (gate) VLM v2 P(vessel)
FA/img at Pd >= baseline Pd - {0, 0.005, 0.01, 0.02}; also FA inside the gate and the gated Pd.
  python plugin_eval.py -> results/sota_plugin/table_c.txt
"""
import json, os
import numpy as np

METHODS = ["ACM", "ALCNet", "RDIAN", "DNANet", "UIUNet", "MSHNet", "NS-FPN", "SCTransNet", "SeRankDet"]
ann = json.load(open("ir_detector/annotations/ir1000_test.json"))
fn_of = {im["id"]: im["file_name"] for im in ann["images"]}
GT = {f: [] for f in fn_of.values()}
for a in ann["annotations"]:
    GT[fn_of[a["image_id"]]].append(a["bbox"])
NG, NI = sum(map(len, GT.values())), len(GT)
rows = {json.loads(l)["id"]: json.loads(l) for l in open("results/sota_plugin/plugin_manifest.jsonl")}
V = {}
for k in range(5):
    for l in open(f"results/sota_plugin/fold{k}_full.jsonl"):
        o = json.loads(l); V[o["id"]] = o["p_vessel"]
GATE = os.environ.get("GATE") == "1"  # information gate: images-only prediction for npix > TAU (default 65, tau_select.py)
TAU = int(os.environ.get("TAU", 65))
if GATE:
    for k in range(5):
        for l in open(f"results/sota_plugin/fold{k}_notext.jsonl"):
            o = json.loads(l)
            assert rows[o["id"]]["npix"] > 30
            if rows[o["id"]]["npix"] > TAU:
                V[o["id"]] = o["p_vessel"]
SUF = f"_gate{TAU}" if GATE else ""
C = [json.loads(l) for l in open("results/sota_plugin/components.jsonl")]
from analyze_1248_pipeline_all import load_candidates
DET = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")


def det_any(c):
    """max RT-DETR score (any level) of a candidate box containing the component centre"""
    return max([s for b, s in DET.get(c["file"][:-4], []) if b[0] <= c["cx"] <= b[2] and b[1] <= c["cy"] <= b[3]], default=0.0)
for c in C:
    c["hits"] = [k for k, (x, y, w, h) in enumerate(GT[c["file"]]) if x <= c["cx"] <= x + w and y <= c["cy"] <= y + h]
DS = (0, 0.005, 0.01, 0.02)


def curve(cs, s):
    hit = [(c["file"], k) for c in cs for k in c["hits"]]
    order = np.argsort(-s, kind="stable")
    # sweep: keep components with score >= t, for each distinct t
    res = [(len(set(hit)) / NG, sum(not c["hits"] for c in cs) / NI)]
    for t in np.unique(s[np.isfinite(s)]):
        keep = s > t                                                    # reject <= t
        det = {(c["file"], k) for c, kp in zip(cs, keep) if kp for k in c["hits"]}
        res.append((len(det) / NG, sum(1 for c, kp in zip(cs, keep) if kp and not c["hits"]) / NI))
    return res


def fa_at(res, pd):
    return min(fa for p, fa in res if p >= pd - 1e-9)


L = ["Table C: verifier as a false-alarm filter behind IRSTD nets (IR1000 test, 249 images, %d GT boxes)" % NG, "",
     f"{'method':11s} {'Pd':>6s} {'FA/img':>6s} {'gated':>11s} {'gated FA/TP':>12s} | FA/img at Pd >= base - 0 / 0.005 / 0.01 / 0.02",
     f"{'':50s}{'IRSTD thr (all)':>26s}{'IRSTD thr (gate)':>26s}{'+RT-DETR (gate)':>26s}{'+verifier (gate)':>26s}"]
summ = {}
for m in METHODS:
    cs = [c for c in C if c["m"] == m]
    g = np.array([c["gate"] for c in cs])
    tp = np.array([bool(c["hits"]) for c in cs])
    S = {"all": np.array([c["pmax"] for c in cs]),
         "gate": np.array([c["pmax"] if c["gate"] else np.inf for c in cs]),
         "det": np.array([det_any(c) if c["gate"] else np.inf for c in cs]),
         "ver": np.array([V[c["rid"]] if c["gate"] else np.inf for c in cs])}
    R = {k: curve(cs, v) for k, v in S.items()}
    pd0, fa0 = R["all"][0]
    cells = ["%26s" % " / ".join(f"{fa_at(R[k], pd0 - d):.2f}" for d in DS) for k in S]
    L.append(f"{m:11s} {pd0:6.3f} {fa0:6.2f} {g.sum():5d}/{len(cs):5d} {(g & ~tp).sum():5d}/{(g & tp).sum():<6d}| " + "".join(cells))
    summ[m] = {k: [fa_at(R[k], pd0 - d) for d in DS] for k in S} | {"pd": pd0, "fa": fa0}
L += ["", "gated = components inside the verifier gate / all; gated FA/TP = false-alarm / true-detection components in the gate",
      "relative FA reduction at Pd >= base - 0.01 (vs no filter):"]
for m in METHODS:
    s = summ[m]
    L.append(f"  {m:11s} " + "  ".join(f"{k} {100 * (1 - s[k][2] / s['fa']):5.1f}%" for k in ("all", "gate", "det", "ver")))
# verifier AUC on gated components (TP vs FA), per net
from sklearn.metrics import roc_auc_score
L += ["", "gated components, true detection vs false alarm AUC: IRSTD max prob / RT-DETR score / verifier"]
for m in METHODS:
    cs = [c for c in C if c["m"] == m and c["gate"]]
    y = [bool(c["hits"]) for c in cs]
    if 0 < sum(y) < len(y):
        L.append(f"  {m:11s} n={len(cs):4d} TP {sum(y):3d}  " + "  ".join(
            f"{roc_auc_score(y, [f(c) for c in cs]):.3f}" for f in (lambda c: c["pmax"], det_any, lambda c: V[c["rid"]])))


def grid(cs, s_in, s_out, n=60):
    """two thresholds: reject gated comps with s_in <= t1 and others with s_out <= t2 -> list of (Pd, FA/img)"""
    g = np.array([c["gate"] for c in cs]); fa = np.array([not c["hits"] for c in cs])
    boxes = {}
    for i, c in enumerate(cs):
        for k in c["hits"]:
            boxes.setdefault((c["file"], k), []).append(i)
    B = list(boxes.values())
    q = lambda v: np.concatenate([[-np.inf], np.unique(np.quantile(v, np.linspace(0, 1, n)))]) if len(v) else np.array([-np.inf])
    out = []
    for t1 in q(s_in[g]):
        for t2 in q(s_out[~g]):
            keep = np.where(g, s_in > t1, s_out > t2)
            out.append((sum(keep[b].any() for b in B) / NG, (keep & fa).sum() / NI))
    return out


L += ["", "two thresholds (gate / outside), FA/img at Pd >= base - 0 / 0.005 / 0.01 / 0.02 (thresholds picked on test: optimistic for both)",
      f"{'method':11s}{'IRSTD thr in+out':>28s}{'verifier in + IRSTD thr out':>30s}   FA reduction @-0.01: IRSTD-only / with verifier"]
for m in METHODS:
    cs = [c for c in C if c["m"] == m]
    pm = np.array([c["pmax"] for c in cs])
    vv = np.array([V[c["rid"]] if c["gate"] else 0.0 for c in cs])
    a, b = grid(cs, pm, pm), grid(cs, vv, pm)
    pd0, fa0 = summ[m]["pd"], summ[m]["fa"]
    fa_a = [fa_at(a, pd0 - d) for d in DS]; fa_b = [fa_at(b, pd0 - d) for d in DS]
    summ[m]["grid_irstd"], summ[m]["grid_ver"] = fa_a, fa_b
    L.append(f"{m:11s}{' / '.join(f'{v:.2f}' for v in fa_a):>28s}{' / '.join(f'{v:.2f}' for v in fa_b):>30s}"
             f"   {100 * (1 - fa_a[2] / fa0):5.1f}% / {100 * (1 - fa_b[2] / fa0):5.1f}%")
    print(L[-1], flush=True)
txt = "\n".join(L); print(txt); open(f"results/sota_plugin/table_c{SUF}.txt", "w").write(txt + "\n")
json.dump(summ, open(f"results/sota_plugin/table_c{SUF}.json", "w"), indent=1)
