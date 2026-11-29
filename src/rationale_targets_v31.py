"""
Rationale rules v3.1 (2026-11-08), revised after the user's review of a boat
moored at a quay (IR1000 072375, cut by the right image border, strip z 0.9
although the peak is +107 gray levels):
  - contrast is judged against the SENSOR noise (sigma from horizontal pixel
    differences of the sea patch, about 1 gray level): "near the noise" only for
    SNR < 3. A low strip z now means "a brighter structure shares these rows",
    not noise, and is no longer a check against a vessel.
  - edge: a box touching the image border is cut by the frame; its length is a
    lower bound, so "too short" checks are not applied.
  - attachment: a warm run through the box rows extending >= 3 box widths beyond
    it with a warm side strip (>= +20 gray levels vs the sea below) is stated as
    a competing reading (moored / nearshore boat vs part of the structure), not
    as a check, since vessels on a warm horizon band show it too.
  - step 6 (basis) is not generated: it is computed post hoc from the model's
    own item and group counterfactuals (posthoc_basis.py).
"""
import json

from finetune_far_vlm_cv import evidence_groups
from rationale_targets import step_context as _ctx3
from render_tierb_inputs import IFOV

X = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/meas_extra.jsonl")}


def attached(r):
    x = X[r["id"]]
    return x["attach_px"] >= 3 * r["meas"]["w"] and x["attach_px"] >= 20 and x["side_warm"] >= 20


def evidence_v31(r, keep):
    """v3 evidence groups + the v3.1 measurements in their groups (T noise / SNR, G border cut, B attachment)"""
    t = evidence_groups(r, keep)
    x, add = X[r["id"]], []
    if "T" in keep:
        add.append(f"- sensor noise about {x['noise']:.1f} gray levels; peak vs the sea just below "
                   f"{x['contrast_sea']:+.0f} gray levels (SNR {x['snr_sea']:.0f}).")
    if "G" in keep and x["edge"]:
        add.append("- the box touches the image border: the object is cut by the frame.")
    if "B" in keep:
        add.append(f"- a warm run through the box rows extends {x['attach_px']} px beyond the box; the warmer side "
                   f"strip is {x['side_warm']:+.0f} gray levels vs the sea below.")
    return t + ("\n" + "\n".join(add) if add else "")


def step_target(r, m):
    x = X[r["id"]]
    n = r["npix"]
    lvl = "very low" if n <= 4 else "low" if n <= 12 else "medium" if n <= 30 else "high"
    pol = "warmer" if x["contrast_sea"] >= 0 else "colder"
    s = (f"{n} signal pixels ({lvl} information); peak {x['contrast_sea']:+.0f} gray levels vs the sea below, "
         f"SNR {x['snr_sea']:.0f} over the sensor noise, {pol} than the water")
    if n <= 12:
        imp = "too few pixels to resolve a hull or superstructure, so the target alone only shows that something is there"
    elif n <= 30:
        imp = "enough pixels for a coarse outline but not for reliable shape details"
    else:
        imp = "enough pixels for the outline to be informative"
    if abs(x["snr_sea"]) < 3:
        imp += "; the contrast is near the sensor noise"
    elif abs(m["strip_z"]) < 2:
        imp += (f"; it does not stand out from the same rows (z {m['strip_z']:+.1f}) because something warmer "
                f"shares them (coast, quay or another object)")
    return f"1 Target information: {s} -> {imp}."


def step_geometry(r, m):
    edge = X[r["id"]]["edge"]
    cut = "; the box touches the image border, so the object is cut and the length is a lower bound" if edge else ""
    if m["position"] == "below":
        L = m["w"] * IFOV * m["range_m"]
        return (f"2 Geometry: its base is {m['dy']:.1f} px below the sea horizon -> on the water at about "
                f"{m['range_m'] / 1000:.1f} km (camera 5 m above the sea); apparent length "
                f"{'at least' if edge else 'about'} {L:.0f} m, height about {m['height_m']:.1f} m{cut}."), L
    if m["position"] == "on":
        L = m["w"] * IFOV * m["range_min_m"]
        return (f"2 Geometry: its base lies on the sea horizon ({m['dy']:+.1f} px) -> at least "
                f"{m['range_min_m'] / 1000:.1f} km away; if it is on the water it is at least {L:.0f} m long and "
                f"{m['height_min_m']:.1f} m high{cut}."), L
    return (f"2 Geometry: its base is {-m['dy']:.1f} px ABOVE the sea horizon -> it does not stand on the visible "
            f"sea surface{cut}."), None


def step_plaus(r, m, L):
    edge = X[r["id"]]["edge"]
    if m["position"] == "above":
        return ("3 Physical plausibility: an object above the horizon line cannot be a vessel on the water unless "
                "the horizon estimate is wrong; cloud, land or an elevated structure is more likely.")
    hw = m["h"] / max(m["w"], 1e-6)
    if m["position"] == "on":
        s = (f"a hull-down object at this range must be at least {L:.0f} m long, "
             + ("which fits a large merchant vessel" if L >= 30 else "which a medium or large vessel can satisfy"))
    elif edge and L <= 40:
        s = f"the visible part is {L:.0f} m and the rest is outside the frame, so its size cannot rule a vessel out"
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
    if edge:
        s += "; its proportions are not measurable because it is cut"
    elif hw > 1.2:
        s += f"; height/length {hw:.1f} is taller than long, like a mast, pole, buoy or structure rather than a hull"
    elif hw < 0.25:
        s += f"; height/length {hw:.2f} is very flat, like a wave crest, wake or horizon band"
    else:
        s += f"; height/length {hw:.2f} is within the vessel range (0.4-0.9)"
    return f"3 Physical plausibility: {s}."


def step_context(r, m, keep):
    s = _ctx3(m, keep)
    if "B" in keep and attached(r):
        x = X[r["id"]]
        s = s.replace(", so land clutter is unlikely", "")
        s = s[:-1] + (f"; it is joined to a warm band or structure extending {x['attach_px']} px beyond the box "
                      f"({x['side_warm']:+.0f} gray levels beside it), so it may be a boat on or beside that band or "
                      f"structure (horizon band, quay, breakwater or coast; e.g. moored) or a part of it.")
    return s


def checks(r, keep, L):
    m, x = r["meas"], X[r["id"]]
    pro, con = [], []
    if "G" in keep:
        if m["position"] == "above":
            con.append("it does not stand on the sea surface")
        else:
            pro.append("it stands on the sea surface")
            if m["position"] == "below":
                if x["edge"]:
                    if L > 150:
                        con.append(f"{L:.0f} m is too long for one vessel")
                elif L < 4:
                    con.append(f"{L:.0f} m is too short for a vessel")
                elif L < 7:
                    con.append(f"{L:.0f} m is marginal for a vessel")
                elif L <= 150:
                    pro.append(f"a length of {L:.0f} m is vessel-sized")
                else:
                    con.append(f"{L:.0f} m is too long for one vessel")
            if not x["edge"]:
                hw = m["h"] / max(m["w"], 1e-6)
                if hw > 1.2:
                    con.append("its shape is taller than long")
                elif hw < 0.25:
                    con.append("its shape is very flat")
                else:
                    pro.append("its proportions are hull-like")
    if "T" in keep:
        if abs(x["snr_sea"]) < 3:
            con.append("its contrast is near the sensor noise")
        else:
            pro.append("it has a clear thermal contrast")
    if "B" in keep and m["hz_band_step"] is not None and m["hz_band_step"] > 20:
        con.append("a warm land strip behind it makes a coastal structure a likely alternative")
    if "R" in keep and m["containment"] >= 0.5:
        con.append("it lies inside an already detected vessel")
    return pro, con


def step_conclusion(r, keep, L, verdict):
    pro, con = checks(r, keep, L)
    if verdict:
        if pro:
            s = "vessel, because " + ", ".join(pro) + ("; despite: " + ", ".join(con) if con else "")
        else:
            s = "vessel, although " + ", ".join(con) + "; the decision rests on the image evidence"
    else:
        if con:
            s = "not a vessel, because " + ", ".join(con) + ("; although " + ", ".join(pro) if pro else "")
        else:
            s = ("not a vessel, although " + ", ".join(pro)
                 + "; none of the physical checks rules it out, so the decision rests on the image evidence")
    return f"5 Conclusion: {s}."


def rationale(r, keep="TGBRD", verdict=None):
    verdict = r["label"] if verdict is None else verdict
    m = r["meas"]
    lines = [step_target(r, m) if "T" in keep else "1 Target information: target measurements not provided."]
    L = None
    if "G" in keep:
        g, L = step_geometry(r, m)
        lines += [g, step_plaus(r, m, L)]
    else:
        lines += ["2 Geometry: horizon geometry not provided.", "3 Physical plausibility: cannot be checked without geometry."]
    lines.append(step_context(r, m, keep))
    lines.append(step_conclusion(r, keep, L, verdict))
    return "\n".join(lines)


if __name__ == "__main__":
    rows = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}
    r = rows["072375_617_319_639_331_det"]
    print(evidence_v31(r, "TGBRD"), "\n")
    print("yes\n" + rationale(r))
