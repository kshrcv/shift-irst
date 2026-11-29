"""
Full F1 analysis for the 1248-image IR1000 dataset, across all 3 detector
pipelines (v2=Cascade R-CNN+NWD, yolo11x, rtdetrx) x 3 seeds (42, 123, 2024),
using the wide-budget (max_new_tokens=550) re-eval results.

For each detector:
  A) detector-alone, val-tuned score threshold (maximize F1 on val), applied fixed to test
  B) single-seed pipeline F1 for each of 3 seeds -> mean +/- population std
  C) 3-seed ensemble: accept if (majority-vote is_vessel True, i.e. >=2/3 seeds)
     OR (det_score >= floor). floor is swept on val to maximize ensemble F1,
     then applied fixed to test (never re-tuned on test).

Matching: greedy highest-IoU-first one-to-one IoU>=0.3, micro-averaged over images.
"""
import json
import statistics

from analyze_pipeline_results import iou, match_and_count, report

SEEDS = [42, 123, 2024]
DETECTORS = ["v2", "yolo11x", "rtdetrx"]


def load_gt(split):
    """gt.jsonl only tags 'trainval'/'test', not the train/val sub-split, so
    read ground truth from the COCO annotation files instead (which already
    encode the actual train/val/test split used to build every candidate
    pool)."""
    coco = json.load(open(f"ir_detector/annotations/ir1000_{split}.json"))
    id2stem = {im["id"]: im["file_name"].rsplit(".", 1)[0] for im in coco["images"]}
    gt = {stem: [] for stem in id2stem.values()}
    for ann in coco["annotations"]:
        stem = id2stem[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        gt[stem].append([x, y, x + w, y + h])
    return gt


def load_candidates(path):
    """stem -> list of (box, score)"""
    out = {}
    for line in open(path):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        out[stem] = list(zip(r["boxes"], r["scores"]))
    return out


def load_verifications(path):
    """(stem, box_tuple) -> is_vessel (None if unparsed/missing)"""
    out = {}
    for line in open(path):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        key = (stem, tuple(round(x, 1) for x in r["box"]))
        out[key] = r["is_vessel"]
    return out


def eval_boxes_selected(gt, cand, select_fn):
    """select_fn(stem, box, score) -> bool. Returns (tp, fp, fn)."""
    tp = fp = fn = 0
    for stem, gt_boxes in gt.items():
        preds = cand.get(stem, [])
        boxes = [b for b, s in preds if select_fn(stem, b, s)]
        t, f, n = match_and_count(gt_boxes, boxes)
        tp += t
        fp += f
        fn += n
    return tp, fp, fn


def prf1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def tune_threshold(gt_val, cand_val, grid):
    best_thr, best_f1 = grid[0], -1.0
    for thr in grid:
        tp, fp, fn = eval_boxes_selected(gt_val, cand_val, lambda s, b, sc, thr=thr: sc >= thr)
        _, _, f1 = prf1(tp, fp, fn)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


def analyze_detector(det):
    print(f"\n{'='*90}\nDETECTOR PIPELINE: {det}\n{'='*90}")

    gt_test = load_gt("test")
    gt_val = load_gt("val")
    cand_test = load_candidates(f"ir_detector/results/test_candidates_{det}.jsonl")
    cand_val = load_candidates(f"ir_detector/results/val_candidates_{det}.jsonl")

    # A) detector-alone, val-tuned threshold
    grid = [round(0.01 + 0.01 * i, 3) for i in range(100)]
    thr, val_f1 = tune_threshold(gt_val, cand_val, grid)
    tp, fp, fn = eval_boxes_selected(gt_test, cand_test, lambda s, b, sc, thr=thr: sc >= thr)
    p, r, f1 = report(f"A) detector-alone (val-tuned thr={thr})", tp, fp, fn)

    # B) single-seed pipeline F1 per seed
    seed_f1s = []
    verifs_test = {}
    verifs_val = {}
    for seed in SEEDS:
        vt = load_verifications(f"results/evidence_hybrid_{det}_1248_seed{seed}_test.jsonl")
        vv = load_verifications(f"results/evidence_hybrid_{det}_1248_seed{seed}_val.jsonl")
        verifs_test[seed] = vt
        verifs_val[seed] = vv
        n_unparsed = sum(1 for v in vt.values() if v is None)
        sel = lambda s, b, sc, vt=vt: vt.get((s, tuple(round(x, 1) for x in b))) is True
        tp, fp, fn = eval_boxes_selected(gt_test, cand_test, sel)
        p_s, r_s, f1_s = prf1(tp, fp, fn)
        seed_f1s.append(f1_s)
        print(f"  seed {seed:5d}: P={p_s:.3f} R={r_s:.3f} F1={f1_s:.3f}  "
              f"unparsed={n_unparsed}/{len(vt)}")

    mean_f1 = statistics.mean(seed_f1s)
    std_f1 = statistics.pstdev(seed_f1s)
    print(f"  single-seed mean F1 = {mean_f1:.3f} +/- {std_f1:.3f}")

    # C) 3-seed ensemble: majority vote OR det_score >= floor (val-tuned)
    def ensemble_select(verifs, s, b, sc, floor):
        key = (s, tuple(round(x, 1) for x in b))
        votes = sum(1 for seed in SEEDS if verifs[seed].get(key) is True)
        return votes >= 2 and sc >= floor

    best_floor, best_val_f1 = grid[0], -1.0
    for floor in grid:
        sel = lambda s, b, sc, floor=floor: ensemble_select(verifs_val, s, b, sc, floor)
        tp, fp, fn = eval_boxes_selected(gt_val, cand_val, sel)
        _, _, f1_c = prf1(tp, fp, fn)
        if f1_c > best_val_f1:
            best_val_f1, best_floor = f1_c, floor

    sel = lambda s, b, sc, floor=best_floor: ensemble_select(verifs_test, s, b, sc, floor)
    tp, fp, fn = eval_boxes_selected(gt_test, cand_test, sel)
    ens_p, ens_r, ens_f1 = report(f"C) 3-seed ensemble (val-tuned floor={best_floor})", tp, fp, fn)

    return {"detector_alone_f1": f1, "seed_f1s": seed_f1s, "mean_f1": mean_f1,
            "std_f1": std_f1, "ensemble_floor": best_floor, "ensemble_f1": ens_f1}


def main():
    results = {}
    for det in DETECTORS:
        results[det] = analyze_detector(det)

    print(f"\n{'='*90}\nSUMMARY\n{'='*90}")
    for det in DETECTORS:
        r = results[det]
        print(f"{det:10s}  detector-alone F1={r['detector_alone_f1']:.3f}  "
              f"single-seed F1={r['mean_f1']:.3f}+/-{r['std_f1']:.3f}  "
              f"(seeds: {', '.join(f'{x:.3f}' for x in r['seed_f1s'])})  "
              f"ensemble F1={r['ensemble_f1']:.3f}")


if __name__ == "__main__":
    main()
