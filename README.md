# SHIFT: Scene-grounded, Horizon-referenced, Information-gated False-alarm Triage

Code and labels for the paper

> S. Kim, "SHIFT: from target pixels to scene geometry with an information-gated vision-language verifier
> for long-range maritime infrared false-alarm reduction" (under review).

SHIFT is a second-stage verifier for the candidates a maritime infrared detector is unsure about.
As the target's own pixels run out with range, it shifts the decision to measured physical relations of the
scene: the position relative to the sea horizon (which fixes range and metric size), the coast/sky background
and nearby detections. A fine-tuned vision-language model reads these measurements as text next to two image
crops, and an information gate supplies them only for few-pixel targets (`n_sig <= 65`).

## What is in this repository

| Path | Content |
|---|---|
| `src/` | Research code: candidate pools, measurements, verifier fine-tuning, information gate, counterfactual basis, rendered answers, fixed-object flag, baselines |
| `src/paper2/figures/` | Scripts that produce every table number and figure of the paper |
| `data/yu_irx_candidates.jsonl` | The 912 YU-IRX candidates: box, class label, signal pixels, horizon line, measurements |
| `examples/` | Full text of the answer shown in the paper's example figure (panel d) |
| `samples/` | Six sample frames (three from YU-IR1K with vessel boxes and the hand-labelled horizon, three from YU-IRX) |

## Where to find each part of the method

| Paper | Script |
|---|---|
| Candidates (detector-uncertain proposals, residual peaks) | `src/far_pool.py`, `src/moredb_pool.py`, `src/video_far_recall.py` |
| Signal pixels `n_sig` (row-median residual above 3 sigma) | `src/pilot_reliance.py` (`signal_pixels`) |
| Horizon network and line fit | `src/train_horizon.py`, `src/eval_horizon.py` |
| Horizon geometry (range, length, height) and evidence text | `src/render_tierb_inputs.py`, `src/far_pool.py`, `src/meas_extra.py` |
| Verifier fine-tuning (LoRA, modality dropout, cross-fitting) | `src/finetune_far_vlm_cv.py` |
| Information gate and its threshold | `src/paper2/figures/gate_eval.py`, `src/paper2/figures/tau_select.py` |
| Counterfactual basis and reliance | `src/eval_evidence_groups.py`, `src/group_cf.py`, `src/posthoc_basis.py` |
| Rendered answer and rule audit | `src/rationale_v4.py`, `src/hybrid_v4.py` |
| Fixed-object flag | `src/motion_evidence.py`, `src/islet_flag.py` |
| Baselines (untuned VLMs, crop classifiers, IRSTD plug-in) | `src/zeroshot_far.py`, `src/crop_baselines.py`, `src/plugin_*.py` |
| Calibration robustness, MassMIND transfer | `src/calib_robust.py`, `src/massmind_*.py` |

The scripts are run from `src/` and expect the data and result folders described in their docstrings.
They are released as the research code that produced the paper, not as an installable package; the remaining
modules in `src/` are dependencies of the scripts above.

## Label file

One JSON object per line in `data/yu_irx_candidates.jsonl`:

| Field | Meaning |
|---|---|
| `id`, `video`, `frame`, `t_s` | Candidate id, anonymised video (V1-V7), frame name, time in the video (s) |
| `box_xyxy` | Box in pixels of the 640x480 frame |
| `detector_score` | RT-DETR-x score (0.10 <= s < 0.42) |
| `label_vessel`, `class` | Vessel or not; `vessel`, `land_clutter`, `sea_clutter`, `sky_clutter`, `other_object` |
| `n_sig` | Signal pixels of the candidate |
| `horizon_a_y0` | Predicted horizon line `y = a x + y0` |
| `fold` | Cross-fitting fold (split by video) |
| `measurements` | Box size, offset below the horizon, range, height, contrasts, background step, neighbours |

Counts: 479 vessels, 324 land clutter, 58 other objects, 31 sea clutter, 20 sky clutter.

## Images and videos

The infrared images and videos (YU-IR1K, YU-IRX) were recorded at sites that cannot be disclosed for security
reasons and are not part of this repository. Six open-sea sample frames are provided in `samples/`: the YU-IR1K samples come with their vessel boxes and
hand-labelled horizon (`samples/yu_ir1k_labels.json`), and the candidates of the YU-IRX samples are in
`data/yu_irx_candidates.jsonl` (match on `video` and `frame`). The full datasets are available from the author
on reasonable request for non-commercial research, subject to approval. Video names are anonymised as V1-V7 throughout the code and labels.

## Requirements

Python 3.10+, PyTorch, Transformers, PEFT, scikit-learn, OpenCV, NumPy, SciPy, Matplotlib, Pillow.
The verifier backbone is Qwen3-VL-8B-Instruct; the detector is RT-DETR-x (Ultralytics).

## License

Code: MIT (see `LICENSE`). Labels, example answers and sample frames (`data/`, `examples/`, `samples/`): CC BY-NC 4.0 (see `LICENSE-DATA`).

## Citation

The paper is under review; please cite this repository until it appears.
