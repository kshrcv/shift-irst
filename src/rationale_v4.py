"""
Far IR assistant v4 answer targets (2026-11-08): a decision-support answer for
long-range IR small targets in the style of a human analyst, English (paper).

  Answer: <class>                    first token = one of CLASSES; the class
                                     probabilities come from the softmax over the
                                     5 class tokens (not generated numbers)
  1 Target information               (v3.1 rules: signal pixels, SNR vs sensor noise)
  2 Geometry                         (range, length, border cut)
  3 Physical plausibility            (size / proportions vs vessel priors)
  4 Scene context                    (horizon band, relations, attachment)
  5 Motion                           persistence and motion relative to fixed
                                     landmarks over up to +-60 s (motion_evidence.py)
  6 Alternatives                     each competing class: why it is less likely,
                                     or that it cannot be excluded
  7 Conclusion                       the call, the checks it rests on, and what
                                     would change it; "insufficient" when the
                                     object is cut by the frame
  (8 Basis is computed post hoc from the model's own counterfactuals.)

Classes follow the user's labels: vessel, land (land clutter: coast, islet,
structures), sea (sea clutter: wave crest, glint, wake), sky (sky clutter:
cloud), other (other object: buoy, pole, bird ...). IR1000 negatives have no
class: they train the decision only (loss on P(not vessel)), no rationale.
"""
import json

import rationale_targets_v31 as R31
from rationale_targets_v31 import X, attached, evidence_v31

CLASSES = ["vessel", "land", "sea", "sky", "other"]
CLS_OF = {"vessel": "vessel", "land_clutter": "land", "sea_clutter": "sea", "sky_clutter": "sky",
          "other_object": "other"}
NAMES = {"vessel": "a vessel", "land": "land or a fixed structure (coast, islet, quay)",
         "sea": "sea clutter (wave crest, glint, wake)", "sky": "sky clutter (cloud)",
         "other": "another object (buoy, pole, bird, debris)"}
M = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/motion.jsonl")}


def motion_state(r):
    """-> (kind, text) kind in {none, transient, moving, still, slow, nolandmark}"""
    m = M[r["id"]]
    if m["dirs"] == 0:
        return "none", "it cannot be followed in neighbouring frames (outside the frame or no frames)"
    if m["transient"]:
        return "transient", ("it could not be found again 3 s before or after, so it is either transient or too faint "
                             "to follow")
    tr = f"followed for up to {m['track_s']} s"
    if m["landmark"] and m["rel_px_s"] is not None and m["span_s"] >= 6:
        v, s = m["rel_px_s"], m["span_s"]
        ms = f" (about {m['rel_m_s']:.1f} m/s)" if m.get("rel_m_s") is not None else ""
        if v >= 0.2:
            return "moving", f"{tr}, it moves {v:.2f} px/s{ms} relative to fixed landmarks"
        if v < 0.05 and s >= 20:
            return "still", f"{tr}, it stays fixed relative to the landmarks ({v:.2f} px/s)"
        return "slow", f"{tr}, it moves at most slowly relative to the landmarks ({v:.2f} px/s over +-{s} s)"
    if m["img_px_s"] is not None:
        return "nolandmark", (f"{tr}; no fixed landmark nearby, so only its image motion ({m['img_px_s']:.2f} px/s) "
                              f"is known and camera motion cannot be removed")
    return "nolandmark", f"{tr}; no fixed landmark nearby, so its motion cannot be measured"


def evidence_v4(r, keep):
    """v3.1 evidence + a motion line (group M)"""
    t = evidence_v31(r, keep.replace("M", ""))
    if "M" in keep:
        m = M[r["id"]]
        mv = "n/a" if m["rel_px_s"] is None else f"{m['rel_px_s']:.2f} px/s over +-{m['span_s']} s"
        trk = ("not followable (outside the frame)" if m["dirs"] == 0 else
               "not found again at +-3 s" if m["transient"] else f"followed for up to {m['track_s']} s")
        t += (f"\n- motion (raw video, +-3 to +-60 s): {trk}; fixed landmarks nearby: "
              f"{'yes' if m['landmark'] else 'no'}; motion relative to them {mv}"
              + (f"; image motion {m['img_px_s']:.2f} px/s" if m["img_px_s"] is not None else "") + ".")
    return t


def step_motion(r, keep):
    if "M" not in keep:
        return "5 Motion: motion evidence not provided."
    kind, s = motion_state(r)
    above = "G" in keep and r["meas"]["position"] == "above"
    imp = {"transient": "weak evidence for a wave crest, glint or wake (a vessel usually persists)",
           "moving": "a moving object, so land and fixed structures are excluded",
           "still": ("a fixed land feature or a slow cloud" if above else
                     "a fixed object (islet, rock, structure) or an anchored or moored vessel"),
           "slow": "not decisive",
           "nolandmark": "not decisive",
           "none": "not decisive"}[kind]
    return f"5 Motion: {s} -> {imp}."


def alternatives(r, keep, L, cls):
    """one clause per competing class"""
    m, x = r["meas"], X[r["id"]]
    kind = motion_state(r)[0] if "M" in keep else "none"
    hz = m["hz_band_step"] if "B" in keep else None
    out = []
    for c in CLASSES:
        if c == cls:
            continue
        if c == "vessel":
            why = []
            if "G" in keep and m["position"] == "above":
                why.append("it does not stand on the sea surface")
            if "G" in keep and m["position"] == "below" and L is not None and not x["edge"] and (L < 4 or L > 150):
                why.append(f"{L:.0f} m is not a vessel size")
            if kind == "transient":
                why.append("it could not be followed")
            s = ("less likely, because " + " and ".join(why)) if why else "cannot be excluded from these measurements"
        elif c == "land":
            if kind == "moving":
                s = "excluded, because it moves relative to the landmarks"
            elif (hz is not None and hz > 20) or ("B" in keep and attached(r)):
                s = "a real alternative: there is warm land or a structure at the horizon here"
                if kind == "still":
                    s += " and it does not move"
            elif kind == "still":
                s = "possible, because it does not move"
            else:
                s = "unlikely: no land strip or structure is measured at the horizon here"
        elif c == "sea":
            if kind == "transient":
                s = "possible, because it could not be followed"
            elif kind in ("moving", "still", "slow") or r["npix"] > 30:
                s = "unlikely, because " + ("it persists" if kind in ("moving", "still", "slow") else "") + \
                    (" and " if kind in ("moving", "still", "slow") and r["npix"] > 30 else "") + \
                    ("it is large" if r["npix"] > 30 else "")
            else:
                s = "possible: persistence could not be confirmed"
        elif c == "sky":
            if "G" in keep and m["position"] == "above":
                s = "possible, because it lies above the sea horizon"
            else:
                s = "unlikely, because it stands on or below the sea horizon"
        else:
            hw = m["h"] / max(m["w"], 1e-6)
            if not x["edge"] and hw > 1.2:
                s = "possible: its taller-than-long shape fits a buoy or pole"
            else:
                s = "cannot be excluded but nothing points to it"
        out.append(f"{c}: {s}")
    return "6 Alternatives: " + "; ".join(out) + "."


def class_support(r, keep, cls):
    """measured reasons FOR a non-vessel class"""
    m, x = r["meas"], X[r["id"]]
    kind = motion_state(r)[0] if "M" in keep else "none"
    hz = m["hz_band_step"] if "B" in keep else None
    out = []
    if cls == "land":
        if hz is not None and hz > 20:
            out.append("warm land lies at the horizon here")
        if "B" in keep and attached(r):
            out.append("it is joined to a warm band or structure")
        if kind == "still":
            out.append("it does not move")
    elif cls == "sea":
        if kind == "transient":
            out.append("it could not be followed")
        if r["npix"] <= 4:
            out.append("it has very few signal pixels")
    elif cls == "sky":
        if "G" in keep and m["position"] == "above":
            out.append("it lies above the sea horizon")
    elif cls == "other":
        if not x["edge"] and m["h"] / max(m["w"], 1e-6) > 1.2:
            out.append("its taller-than-long shape fits a buoy or pole")
    return out


def conclusion(r, keep, L, cls):
    pro, con = R31.checks(r, keep.replace("M", ""), L)
    x = X[r["id"]]
    kind = motion_state(r)[0] if "M" in keep else "none"
    if kind == "moving":
        pro.append("it moves relative to fixed landmarks")
    elif kind == "transient":
        con.append("it could not be followed")
    if cls == "vessel":
        s = "most likely a vessel" + (", because " + ", ".join(pro) if pro else ", although no single check is decisive")
        if con:
            s += "; against it: " + ", ".join(con)
    else:
        sup = class_support(r, keep, cls)
        LAND = "a warm land strip behind it makes a coastal structure a likely alternative"
        why = sup + [c for c in con if c not in sup and c != LAND]   # the land strip argues for land only
        s = f"most likely {NAMES[cls]}" + (", because " + ", ".join(why) if why else
                                          ": none of the measurements rules out a vessel, so the call rests on the images")
        if pro:
            s += "; for a vessel: " + ", ".join(pro)
    if x["edge"]:
        s += ". The object is cut by the frame, so the evidence is insufficient for a confident call"
    if kind in ("none", "nolandmark") and cls in ("vessel", "land"):
        s += ". Watching whether it moves against a fixed landmark would settle vessel vs fixed object"
    elif kind == "still" and cls in ("vessel", "land"):
        s += ". Moored or anchored vessels are also fixed: a hot exhaust or a later departure would confirm a vessel"
    return f"7 Conclusion: {s}."


def answer(r, keep="TGBRDM", cls=None):
    """the full training target for a moreDB row or an IR1000 positive"""
    cls = cls or (CLS_OF[r["cls"]] if r.get("cls") else "vessel")
    k3 = keep.replace("M", "")
    m = r["meas"]
    lines = [f"Answer: {cls}",
             R31.step_target(r, m) if "T" in keep else "1 Target information: target measurements not provided."]
    L = None
    if "G" in keep:
        g, L = R31.step_geometry(r, m)
        lines += [g, R31.step_plaus(r, m, L)]
    else:
        lines += ["2 Geometry: horizon geometry not provided.", "3 Physical plausibility: cannot be checked without geometry."]
    lines.append(R31.step_context(r, m, k3))
    lines.append(step_motion(r, keep))
    lines.append(alternatives(r, keep, L, cls))
    lines.append(conclusion(r, keep, L, cls))
    return "\n".join(lines)


if __name__ == "__main__":
    import random
    rows = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}
    random.seed(4)
    md = [r for r in rows.values() if r["data"] == "moredb"]
    picks = [random.choice([r for r in md if r["cls"] == c]) for c in CLS_OF]
    picks.append(rows["072375_617_319_639_331_det"])
    for r in picks:
        print(f"\n### {r.get('cls', 'IR1000 vessel')} {r['npix']} px")
        print(evidence_v4(r, "TGBRDM").split("\n")[-1])
        print(answer(r))
