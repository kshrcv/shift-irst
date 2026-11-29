"""
Fixed-object ambiguity flag (2026-11-09): islets / rocks in front of an island are
called vessels by the single-frame verifier; the only measured difference a
fixed islet and an anchored vessel share is that neither moves. Flag = the
object is still relative to fixed landmarks and stands on or below the sea
horizon (motion kind 'still'), optionally with warm land at the horizon.
Evaluated as selective prediction on the hybrid P(vessel) (= v2).

  python islet_flag.py -> results/islet/flag.txt
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
import rationale_v4 as R4
from rationale_targets_v31 import attached

rows = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}


def kind(r):
    return R4.motion_state(r)[0]


def flags(r):
    m = r["meas"]
    st = kind(r) == "still" and m["position"] != "above"
    land = (m.get("hz_band_step") or 0) > 20 or attached(r)
    return {"still": st, "still+land": st and land}


L = []
for tag, fn in (("cross-fitted", "probs"), ("external", "probs_ext")):
    P = [json.loads(l) for l in open(f"results/far_hybrid/{fn}.jsonl")]
    P = [p for p in P if rows[p["id"]]["data"] == "moredb"]
    y = np.array([rows[p["id"]]["label"] for p in P]).astype(bool)
    cls = np.array([rows[p["id"]]["cls"] for p in P])
    s = np.array([p["probs"][0] for p in P])
    F = {k: np.array([flags(rows[p["id"]])[k] for p in P]) for k in ("still", "still+land")}
    call = s >= 0.5
    L.append(f"######## {tag}: n={len(P)} vessels={y.sum()}  AUC all {roc_auc_score(y, s):.3f}  "
             f"FP(call vessel, not vessel)={int((call & ~y).sum())} of which land {int((call & (cls == 'land_clutter')).sum())}")
    for k, f in F.items():
        u = ~f
        fp, tp = call & ~y, call & y
        L.append(f"  flag {k:10s}: flagged {f.sum():4d} ({f.mean():.1%}) | vessels {int((f & y).sum())}, "
                 f"land {int((f & (cls == 'land_clutter')).sum())}, other neg {int((f & ~y & (cls != 'land_clutter')).sum())}")
        L.append(f"      FP caught {int((fp & f).sum())}/{int(fp.sum())} (land->vessel {int((fp & f & (cls == 'land_clutter')).sum())}), "
                 f"TP flagged {int((tp & f).sum())}/{int(tp.sum())}")
        L.append(f"      unflagged AUC {roc_auc_score(y[u], s[u]):.3f}  precision@0.5 {y[u & call].mean():.3f} "
                 f"(all {y[call].mean():.3f})  recall@0.5 {(u & call & y).sum() / y.sum():.3f} (all {(call & y).sum() / y.sum():.3f})")
        if f.sum() and y[f].any() and (~y[f]).any():
            L.append(f"      AUC inside flagged {roc_auc_score(y[f], s[f]):.3f}  (p(vessel) median vessels "
                     f"{np.median(s[f & y]):.2f}, negatives {np.median(s[f & ~y]):.2f})")
        vids = {}
        for p, ff in zip(P, f):
            if ff:
                v = rows[p["id"]]["video"]; vids[v] = vids.get(v, 0) + 1
        L.append(f"      flagged videos: {len(vids)}; top " + ", ".join(f"{v}:{n}" for v, n in sorted(vids.items(), key=lambda t: -t[1])[:5]))
txt = "\n".join(L); print(txt); open("results/islet/flag.txt", "w").write(txt + "\n")
