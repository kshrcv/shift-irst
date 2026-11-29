"""
Compare three operating points on the IR1000 held-out test set (134 images):
  A) detector alone @ score>=0.3   (a normal standalone threshold)
  B) detector alone @ score>=0.01  (permissive candidate pool, pre-VLM)
  C) detector permissive + VLM binary vessel/non-vessel filter (the pipeline)

Matching: per image, greedy one-to-one IoU>=0.3 matching between predicted
and GT boxes (highest-IoU-first) -> TP/FP/FN, micro-averaged over all images.
"""
import argparse
import json


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_and_count(gt_boxes, pred_boxes, iou_thr=0.3):
    """Greedy highest-IoU-first one-to-one matching. Returns (tp, fp, fn)."""
    pairs = []
    for gi, g in enumerate(gt_boxes):
        for pi, p in enumerate(pred_boxes):
            v = iou(g, p)
            if v >= iou_thr:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    matched_g, matched_p = set(), set()
    tp = 0
    for v, gi, pi in pairs:
        if gi in matched_g or pi in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pi)
        tp += 1
    fp = len(pred_boxes) - len(matched_p)
    fn = len(gt_boxes) - len(matched_g)
    return tp, fp, fn


def load_gt():
    """Keyed by stem (not the raw 'file' string) -- gt.jsonl's 'file' field
    says '<stem>.jpg' but the actual images (and the detector/COCO pipeline
    built from them) are '<stem>.png'."""
    gt = {}
    for line in open("/hdd10TB/datasets/IR1000/gt.jsonl"):
        r = json.loads(line)
        if r["split"] != "test":
            continue
        stem = r["file"].rsplit(".", 1)[0]
        gt[stem] = [b["bbox_px"] for b in r["boxes"]]
    return gt


def load_detector_candidates():
    """stem -> list of (box, score)"""
    out = {}
    for line in open("ir_detector/results/test_candidates_v2.jsonl"):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        out[stem] = list(zip(r["boxes"], r["scores"]))
    return out


def load_vlm_verifications(files=("results/candidate_verify_gpu0.jsonl",
                                    "results/candidate_verify_gpu1.jsonl")):
    """(stem, tuple(box)) -> is_vessel (None if unparsed)"""
    out = {}
    for fname in files:
        for line in open(fname):
            r = json.loads(line)
            stem = r["file"].rsplit(".", 1)[0]
            out[(stem, tuple(round(x, 1) for x in r["box"]))] = r["is_vessel"]
    return out


def report(name, tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    print(f"{name:45s} TP={tp:4d} FP={fp:4d} FN={fn:4d}  "
          f"precision={precision:.3f}  recall={recall:.3f}  F1={f1:.3f}")
    return precision, recall, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm_files", nargs=2,
                    default=["results/candidate_verify_gpu0.jsonl",
                             "results/candidate_verify_gpu1.jsonl"])
    args = ap.parse_args()

    gt = load_gt()
    det = load_detector_candidates()
    vlm = load_vlm_verifications(args.vlm_files)

    n_unparsed = sum(1 for v in vlm.values() if v is None)
    print(f"VLM verifications: {len(vlm)} total, {n_unparsed} unparsed (treated as reject)\n")

    totals = {"A": [0, 0, 0], "B": [0, 0, 0], "C": [0, 0, 0]}
    for stem, gt_boxes in gt.items():
        preds = det.get(stem, [])

        boxes_a = [b for b, s in preds if s >= 0.3]
        tp, fp, fn = match_and_count(gt_boxes, boxes_a)
        for k, v in zip("tp fp fn".split(), (tp, fp, fn)):
            totals["A"][["tp", "fp", "fn"].index(k)] += v

        boxes_b = [b for b, s in preds]  # already score>=0.01 from generation
        tp, fp, fn = match_and_count(gt_boxes, boxes_b)
        for k, v in zip("tp fp fn".split(), (tp, fp, fn)):
            totals["B"][["tp", "fp", "fn"].index(k)] += v

        boxes_c = [b for b, s in preds
                   if vlm.get((stem, tuple(round(x, 1) for x in b))) is True]
        tp, fp, fn = match_and_count(gt_boxes, boxes_c)
        for k, v in zip("tp fp fn".split(), (tp, fp, fn)):
            totals["C"][["tp", "fp", "fn"].index(k)] += v

    print("=== Combined pipeline vs detector-alone, IR1000 test set (IoU>=0.3 matching) ===")
    report("A) detector alone @ score>=0.3", *totals["A"])
    report("B) detector alone @ score>=0.01 (permissive)", *totals["B"])
    report("C) permissive detector + VLM filter", *totals["C"])


if __name__ == "__main__":
    main()
