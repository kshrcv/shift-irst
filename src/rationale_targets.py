"""
Grounded causal rationale targets for the far-range IR verifier (2026-11-07).

A six-step chain specific to long-range IR vessel detection, written only
from numbers in the model's own input (so every number can be checked) plus
physical priors, and a basis ranking from counterfactual attributions of the
fold model that did NOT see the row (no leakage):
  1 Target information   signal pixels, contrast / polarity, residual z
                         -> what the target pixels alone can establish
  2 Geometry             position vs the sea horizon -> range -> apparent
                         length / height (camera 5 m, 25 deg / 640 px; also IR_moreDB)
  3 Physical plausibility length and height/length vs vessel priors from the
                         user's size-class labels (small/medium median 20-26 m,
                         large 51 m; vessel h/w 0.38-0.94, negatives median 3.8 m)
  4 Scene context        horizon background (land strip vs open sky), relations
  5 Conclusion           the verdict tied to the checks that pass / fail (or stated as
                         resting on the basis when no physical check rules it out)
  6 Basis                items ranked by counterfactual support for the
                         correct answer (decisive >= 0.15, supporting >= 0.05,
                         against <= -0.05); uncertainty from the held-out p
Groups can be withheld (training-time evidence dropout): the step then says
the evidence was not provided and the item is left out of the basis.
"""
import json

from eval_far_cv import preds
from render_tierb_inputs import IFOV

ITEMS = ["target appearance", "scene image", "target measurements", "horizon geometry", "horizon background",
         "relations", "detector confidence"]
CF = {"target appearance": ("full", "nodetail"), "scene image": ("full", "nocontext"),
      "target measurements": ("ev_all", "ev_noT"), "horizon geometry": ("ev_all", "ev_noG"),
      "horizon background": ("ev_all", "ev_noB"), "relations": ("ev_all", "ev_noR"),
      "detector confidence": ("ev_all", "ev_noD")}
GROUP_ITEM = {"T": "target measurements", "G": "horizon geometry", "B": "horizon background", "R": "relations",
              "D": "detector confidence"}


def load_cf(rd="results/far_vlm_cv"):
    conds = {c for pair in CF.values() for c in pair}
    P = {}
    for c in conds:
        P[c] = preds(rd, c, range(5))
        for k in range(5):
            try:
                for l in open(f"{rd}/fold{k}_{c}_rest.jsonl"):
                    o = json.loads(l)
                    P[c][o["id"]] = o["p_vessel"]
            except FileNotFoundError:
                pass
    return P


def support(P, rid, label):
    if any(rid not in P[c] for pair in CF.values() for c in pair):
        return None
    sg = 1 if label else -1
    return {t: sg * (P[a][rid] - P[b][rid]) for t, (a, b) in CF.items()}


def step_target(r, m):
    n = r["npix"]
    lvl = "very low" if n <= 4 else "low" if n <= 12 else "medium" if n <= 30 else "high"
    pol = "warmer" if m["strip_contrast"] >= 0 else "colder"
    s = (f"{n} signal pixels ({lvl} information); peak {m['strip_contrast']:+.0f} gray levels vs the same rows "
         f"(robust z {m['strip_z']:+.1f}), {pol} than its surroundings")
    if n <= 12:
        imp = "too few pixels to resolve a hull or superstructure, so the target alone only shows that something is there"
    elif n <= 30:
        imp = "enough pixels for a coarse outline but not for reliable shape details"
    else:
        imp = "enough pixels for the outline to be informative"
    if abs(m["strip_z"]) < 2:
        imp += "; the contrast is barely above the background noise"
    return f"1 Target information: {s} -> {imp}."


def step_geometry(m):
    if m["position"] == "below":
        L = m["w"] * IFOV * m["range_m"]
        return (f"2 Geometry: its base is {m['dy']:.1f} px below the sea horizon -> on the water at about "
                f"{m['range_m'] / 1000:.1f} km (camera 5 m above the sea); apparent length about {L:.0f} m, "
                f"height about {m['height_m']:.1f} m."), L
    if m["position"] == "on":
        L = m["w"] * IFOV * m["range_min_m"]
        return (f"2 Geometry: its base lies on the sea horizon ({m['dy']:+.1f} px) -> at least "
                f"{m['range_min_m'] / 1000:.1f} km away; if it is on the water it is at least {L:.0f} m long and "
                f"{m['height_min_m']:.1f} m high."), L
    return (f"2 Geometry: its base is {-m['dy']:.1f} px ABOVE the sea horizon -> it does not stand on the visible "
            f"sea surface."), None


def step_plaus(m, L):
    if m["position"] == "above":
        return ("3 Physical plausibility: an object above the horizon line cannot be a vessel on the water unless "
                "the horizon estimate is wrong; cloud, land or an elevated structure is more likely.")
    hw = m["h"] / max(m["w"], 1e-6)
    if m["position"] == "on":
        s = (f"a hull-down object at this range must be at least {L:.0f} m long, "
             + ("which fits a large merchant vessel" if L >= 30 else "which a medium or large vessel can satisfy"))
    elif L < 4:
        s = f"{L:.0f} m is too short for a vessel at that range (wave, glint or debris scale)"
    elif L < 7:
        s = f"{L:.0f} m is shorter than almost all vessels seen here; only a very small boat would fit"
    elif L <= 40:
        s = f"{L:.0f} m fits a small or medium vessel (labelled small/medium vessels: median 20-26 m)"
    elif L <= 150:
        s = f"{L:.0f} m fits a large vessel"
    else:
        s = f"{L:.0f} m is implausibly long for a single vessel; land, coast or merged objects are more likely"
    if hw > 1.2:
        s += f"; height/length {hw:.1f} is taller than long, like a mast, pole, buoy or structure rather than a hull"
    elif hw < 0.25:
        s += f"; height/length {hw:.2f} is very flat, like a wave crest, wake or horizon band"
    else:
        s += f"; height/length {hw:.2f} is within the vessel range (0.4-0.9)"
    return f"3 Physical plausibility: {s}."


def step_context(m, keep):
    parts = []
    if "B" in keep:
        b = m["hz_band_step"]
        if b is None:
            parts.append("the horizon background is not measurable here")
        elif b > 20:
            parts.append(f"the band above the horizon is {b:+.0f} gray levels warmer than the sky (land or coast strip), "
                         f"so coastal structures and land clutter are competing explanations")
        elif b < 5:
            parts.append(f"open sky above the horizon ({b:+.0f} gray levels), so land clutter is unlikely")
        else:
            parts.append(f"a weak band above the horizon ({b:+.0f} gray levels)")
    else:
        parts.append("horizon background not provided")
    if "R" in keep:
        c, n = m["containment"], m["n_detections_near"]
        if c >= 0.5:
            parts.append(f"{100 * c:.0f}% of the box lies inside a confident detection, so it is likely a fragment of an "
                         f"already detected vessel")
        elif n > 0:
            parts.append(f"{n} confident detection(s) nearby (vessel traffic in this area)")
        else:
            parts.append("no confident detection nearby")
    else:
        parts.append("relations not provided")
    return "4 Scene context: " + "; ".join(parts) + "."


def checks(r, keep, L):
    """physical / contextual checks -> (for, against) phrases"""
    m = r["meas"]
    pro, con = [], []
    if "G" in keep:
        if m["position"] == "above":
            con.append("it does not stand on the sea surface")
        else:
            pro.append("it stands on the sea surface")
            if m["position"] == "below":
                if L < 4:
                    con.append(f"{L:.0f} m is too short for a vessel")
                elif L < 7:
                    con.append(f"{L:.0f} m is marginal for a vessel")
                elif L <= 150:
                    pro.append(f"a length of {L:.0f} m is vessel-sized")
                else:
                    con.append(f"{L:.0f} m is too long for one vessel")
            hw = m["h"] / max(m["w"], 1e-6)
            if hw > 1.2:
                con.append("its shape is taller than long")
            elif hw < 0.25:
                con.append("its shape is very flat")
            else:
                pro.append("its proportions are hull-like")
    if "T" in keep:
        if abs(m["strip_z"]) < 2:
            con.append("its contrast is near the noise level")
        else:
            pro.append("it has a clear thermal contrast")
    if "B" in keep and m["hz_band_step"] is not None and m["hz_band_step"] > 20:
        con.append("a warm land strip behind it makes a coastal structure a likely alternative")
    if "R" in keep and m["containment"] >= 0.5:
        con.append("it lies inside an already detected vessel")
    return pro, con


def step_conclusion(r, keep, L):
    pro, con = checks(r, keep, L)
    if r["label"]:
        if pro:
            s = "vessel, because " + ", ".join(pro)
            if con:
                s += "; despite: " + ", ".join(con)
        else:
            s = "vessel, although " + ", ".join(con) + "; the decision rests on the basis below"
    else:
        if con:
            s = "not a vessel, because " + ", ".join(con)
            if pro:
                s += "; although " + ", ".join(pro)
        else:
            s = ("not a vessel, although " + ", ".join(pro)
                 + "; none of the physical checks rules it out, so the decision rests on the basis below")
    return f"5 Conclusion: {s}."


def step_basis(sup, keep, p_held, label, npix):
    if sup is None:
        return None
    avail = [t for t in ITEMS if not (t in GROUP_ITEM.values() and not any(GROUP_ITEM[g] == t for g in keep))]
    ranked = sorted(avail, key=lambda t: -sup[t])
    dec = [t for t in ranked if sup[t] >= 0.15]
    supp = [t for t in ranked if 0.05 <= sup[t] < 0.15]
    against = [t for t in ranked if sup[t] <= -0.05]
    s = []
    if dec:
        s.append(" and ".join(dec) + (" is" if len(dec) == 1 else " are") + " decisive")
    if supp:
        s.append(", ".join(supp) + " supporting")
    if not dec and not supp:
        s.append("no single item is decisive; the evidence agrees only weakly")
    if against:
        s.append(", ".join(against) + " point" + ("s" if len(against) == 1 else "") + " the other way")
    if npix <= 12 and sup["target appearance"] < 0.05 and sup["target measurements"] < 0.05:
        s.append("the target pixels alone are not sufficient")
    conf = p_held if label else 1 - p_held
    unc = "low" if conf >= 0.9 else "moderate" if conf >= 0.6 else "high"
    return f"6 Basis: {'; '.join(s)}. Uncertainty: {unc}."


def rationale(r, sup, p_held, keep="TGBRD"):
    m = r["meas"]
    lines = [step_target(r, m) if "T" in keep else "1 Target information: target measurements not provided."]
    L = None
    if "G" in keep:
        g, L = step_geometry(m)
        lines += [g, step_plaus(m, L)]
    else:
        lines += ["2 Geometry: horizon geometry not provided.", "3 Physical plausibility: cannot be checked without geometry."]
    lines.append(step_context(m, keep))
    lines.append(step_conclusion(r, keep, L))
    b = step_basis(sup, keep, p_held, r["label"], r["npix"])
    if b:
        lines.append(b)
    return "\n".join(lines)


if __name__ == "__main__":
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    P = load_cf()
    n_ok = sum(support(P, r["id"], r["label"]) is not None for r in rows)
    print(f"{n_ok}/{len(rows)} rows have full counterfactual support")
    import random
    random.seed(1)
    for r in random.sample([r for r in rows if r["data"] == "moredb"], 3) + random.sample(
            [r for r in rows if r["data"] == "ir1000" and r["label"]], 1):
        sup = support(P, r["id"], r["label"])
        print(f"\n[{r.get('cls', 'vessel' if r['label'] else 'neg')}, {r['npix']} px, label {r['label']}]")
        print(("yes" if r["label"] else "no") + "\n" + rationale(r, sup, P["full"][r["id"]]))
