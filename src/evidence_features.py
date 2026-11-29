"""
Phase-1 single-frame evidence computation for the evidence-grounded
explainable-VLM direction (2026-07-27 pivot). Computes only what's derivable
from ONE frame + the detector's own output -- position-vs-horizon, local
thermal contrast/SCR, shape/size, and simple rule-based alternative-hypothesis
scores. Temporal/motion evidence (persistence, trajectory linearity) needs a
multi-frame tracker across the source videos and is deliberately out of scope
for this baseline -- see project memory for why.
"""
import numpy as np
from PIL import Image


def estimate_horizon_y(gray: np.ndarray) -> float:
    """Cheap horizon estimate: the row with the steepest vertical brightness
    gradient in the image's row-mean profile, restricted to the middle band
    (avoids edge artifacts / on-screen overlays at the very top or bottom).
    Returns a normalised y in [0,1]. This is a heuristic, not a calibrated
    horizon detector -- good enough to say "near/below the horizon" for an
    evidence prompt, not for precise ranging.
    """
    h = gray.shape[0]
    row_mean = gray.astype(np.float32).mean(axis=1)
    lo, hi = int(h * 0.15), int(h * 0.85)
    grad = np.diff(row_mean)
    band = grad[lo:hi]
    if len(band) == 0:
        return 0.5
    best = lo + int(np.argmax(np.abs(band)))
    return best / h


def compute_thermal_evidence(gray: np.ndarray, box, ring_factor=1.0):
    """Local contrast of the box against a surrounding background ring
    (same padded region minus the box itself), not the whole image -- a
    target's contrast against its immediate neighbourhood is what a real
    detector/observer would use, not a global image statistic."""
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad = int(round(max(bw, bh) * ring_factor))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(W, x2 + pad), min(H, y2 + pad)

    target = gray[y1:y2, x1:x2].astype(np.float32)
    region = gray[ry1:ry2, rx1:rx2].astype(np.float32)

    mask = np.ones(region.shape, dtype=bool)
    ty0, tx0 = y1 - ry1, x1 - rx1
    mask[ty0:ty0 + (y2 - y1), tx0:tx0 + (x2 - x1)] = False
    background = region[mask]

    if target.size == 0 or background.size == 0:
        return {"target_mean": 0.0, "bg_mean": 0.0, "bg_std": 0.0,
                "local_contrast": 0.0, "scr": 0.0}

    t_mean = float(target.mean())
    b_mean = float(background.mean())
    b_std = float(background.std())
    contrast = t_mean - b_mean
    scr = abs(contrast) / (b_std + 1e-6)
    return {"target_mean": t_mean, "bg_mean": b_mean, "bg_std": b_std,
            "local_contrast": contrast, "scr": scr}


def compute_shape_evidence(box):
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    area = w * h
    aspect = w / h if w >= h else -(h / w)  # sign encodes wide(+) vs tall(-)
    return {"width_px": w, "height_px": h, "area_px2": area,
            "aspect_ratio": abs(aspect), "wide": aspect > 0}


def compute_alternative_scores(gray, box, horizon_y, thermal_ev, shape_ev):
    """Simple, transparent rule-based heuristics (not learned) for how
    consistent this candidate is with each competing hypothesis. Scores are
    0 (inconsistent) to 1 (very consistent) -- meant as a rough prior signal
    for the VLM's counterfactual reasoning, not a ground-truth classifier."""
    H, W = gray.shape
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    width_frac = box_w / W
    box_cy = (y1 + y2) / 2 / H
    dist_to_horizon = abs(box_cy - horizon_y)

    # horizon-line artifact: wide relative to frame AND sitting right on the
    # estimated horizon AND low SCR (no real local contrast spike)
    horizon_artifact = min(1.0, width_frac * 3) * max(0.0, 1 - dist_to_horizon * 15) \
        * max(0.0, 1 - min(thermal_ev["scr"], 3) / 3)

    # wave/glint: low SCR + high local background variance (choppy/textured
    # surroundings, not a calm background a real target would stand out from)
    bg_std = thermal_ev["bg_std"]
    wave_glint = max(0.0, 1 - min(thermal_ev["scr"], 3) / 3) * min(1.0, bg_std / 20)

    # sensor noise: extremely small area with very high contrast but the
    # background ring itself is near-uniform (a single hot pixel/speckle)
    sensor_noise = (1.0 if shape_ev["area_px2"] < 12 else 0.0) * max(0.0, 1 - bg_std / 10)

    return {"horizon_artifact": round(float(horizon_artifact), 2),
            "wave_glint": round(float(wave_glint), 2),
            "sensor_noise": round(float(sensor_noise), 2)}


def build_evidence(img_path: str, box, det_score: float) -> dict:
    gray = np.array(Image.open(img_path).convert("L"))
    horizon_y = estimate_horizon_y(gray)
    thermal_ev = compute_thermal_evidence(gray, box)
    shape_ev = compute_shape_evidence(box)
    alt = compute_alternative_scores(gray, box, horizon_y, thermal_ev, shape_ev)

    H = gray.shape[0]
    box_cy_norm = (box[1] + box[3]) / 2 / H
    horizon_rel_px = (box_cy_norm - horizon_y) * H

    return {
        "horizon_y_norm": round(horizon_y, 3),
        "horizon_relative_px": round(horizon_rel_px, 1),
        "size_px": f"{shape_ev['width_px']:.0f}x{shape_ev['height_px']:.0f}",
        "area_px2": round(shape_ev["area_px2"], 1),
        "aspect_ratio": round(shape_ev["aspect_ratio"], 2),
        "local_contrast": round(thermal_ev["local_contrast"], 1),
        "scr": round(thermal_ev["scr"], 2),
        "detector_confidence": round(float(det_score), 2),
        "alternative_scores": alt,
    }


def format_evidence_text(ev: dict) -> str:
    tiny = ev["area_px2"] < 30
    size_note = ("VERY SMALL target -- do not claim to see hull, mast, "
                 "superstructure, or any internal shape detail." if tiny else
                 "small target -- shape claims should stay generic (e.g. "
                 "elongated vs blob-like), not detailed structure.")
    alt = ev["alternative_scores"]

    # State the resolved direction in plain words (not a signed-convention
    # number) -- an early version gave the model a signed px value plus a
    # "positive=below" footnote and it burned its whole token budget looping
    # in confused arithmetic about the sign instead of answering.
    #
    # 2026-07-27 fix: the horizon estimate is a cheap row-gradient heuristic
    # that is frequently wrong (locks onto clouds/mountains/other high-gradient
    # rows instead of the real sea/sky boundary). The full evidence-grounded
    # run found 40% of false negatives were the model treating a WRONG horizon
    # estimate as trusted ground truth ("must be in the sky, can't be a
    # vessel"). Now explicitly flagged as a rough, possibly-wrong prior --
    # the model should weigh it against what it actually sees, not obey it
    # categorically (same "soft gate, not hard truth" principle SPIRIT uses
    # for its own derived priors in temporal association).
    d = ev["horizon_relative_px"]
    if abs(d) < 2:
        pos_phrase = "roughly at the estimated horizon line"
    elif d > 0:
        pos_phrase = f"~{d:.1f}px below the estimated horizon (estimator's best guess: sea side)"
    else:
        pos_phrase = f"~{-d:.1f}px above the estimated horizon (estimator's best guess: sky side)"

    return (
        f"Computed evidence for this candidate (from the detector + image "
        f"processing):\n"
        f"- Position: {pos_phrase}. NOTE: this horizon estimate is a cheap "
        f"heuristic (steepest row-brightness gradient) and is frequently "
        f"wrong -- it can lock onto a cloud band, mountain edge, or other "
        f"high-contrast row instead of the true sea/sky boundary. Treat it "
        f"as a weak, possibly-mistaken prior, not a fact -- judge sea-vs-sky "
        f"primarily from what the image itself actually shows around the "
        f"target, and do not reject a compact, well-defined blob just "
        f"because this estimate says 'sky'.\n"
        f"- Size: {ev['size_px']}px ({ev['area_px2']:.0f}px^2), aspect ratio "
        f"{ev['aspect_ratio']:.1f}. {size_note}\n"
        f"- Thermal (reliable, directly measured): local contrast vs "
        f"immediate surroundings = {ev['local_contrast']:+.1f}, "
        f"signal-to-clutter ratio (SCR) = {ev['scr']:.2f} (higher = more "
        f"clearly distinct from local background)\n"
        f"- Detector confidence: {ev['detector_confidence']:.2f}\n"
        f"- Alternative-hypothesis consistency scores (0=inconsistent, "
        f"1=very consistent, rough untrusted heuristic, not ground truth): "
        f"horizon-line-artifact={alt['horizon_artifact']:.2f}, "
        f"wave/glint={alt['wave_glint']:.2f}, sensor-noise={alt['sensor_noise']:.2f}\n"
        f"The thermal contrast/SCR and size numbers are directly measured "
        f"from the image, so use them as given. The position estimate and "
        f"alternative-hypothesis scores are rough heuristics -- weigh them "
        f"alongside what you see, don't treat them as settled facts."
    )
