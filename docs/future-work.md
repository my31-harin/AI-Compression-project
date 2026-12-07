# Future work: what was asked, what was built, what it measures

This document drives the post-mid-term work of TA-DVC. It is written *before* the
results so the experiment cannot be bent to fit the outcome: every claim in
[`results.md`](results.md) maps to a numbered item here.

## Where v2 stopped

The mid-project review (slide 13) lists four problems, and they are measurement
problems as much as modelling problems:

| v2 symptom | Mechanism found in the v2 code |
|---|---|
| 0.18–0.24 bpp for **every** λ | the objective multiplied **rate and distortion together** by `lambda_vis`. Under Adam (scale invariant) and `clip_grad_norm_`, all λ settings are the identical optimisation: `cos(∇L(λ=0.25), ∇L(λ=4)) = 1.0000`. The rate knob did not exist. |
| ~99 % of the loss is the rate term | rate is in bpp (≈0.2) and D_vis in MSE (≈2e-3); with a single shared factor the distortion term could not compete, so the codec was effectively rate-only at ~26 dB. |
| HOTA identical for raw and x265-CRF28 (49.6) | the local HOTA was identity-blind: `AssA` reduced to `DetA`, so a perfect detector with permuted identities scored 100. |
| MOTA/IDF1/HOTA could not even be produced | the MOT writer emitted class `-1` while the reader filtered class `1` (every prediction row dropped), and `evaluate_mot` called a motmetrics API that does not exist (`mm.metrics.summarize`). |

An independent audit of the tree (`reports/xcheck-spec.md`) found these and four
more; the fixes are listed in the changelog at the end of this file.

## The four future-work items

### 1 — Rate control (`fb-rate`)

**Question.** Can a single knob move the operating point across decades of bitrate
without retraining five separate models?

**Design.** Two knobs, deliberately separated:

* `lambda_vis` — weight of the distortion term against an **unweighted** rate term:
  `L = R + λ_vis·D_vis + λ_task·L_task + λ_gate·L_gate`. Rate stays outside the λ
  factor, so the rate/distortion balance is λ-dependent (regression test:
  `tests/test_lambda_control.py` asserts the gradient direction actually moves).
* `qstep` — the quantization step, sampled from `qstep_train` during training
  (variable-rate training) and swept at evaluation. This is the knob that is
  *guaranteed* to move bits, because the discretized-Laplace rate charges the bin
  mass: a wider bin is a cheaper symbol.

**Falsification.** Three isolating experiments (`kaggle_push.sh rate`, kernel stage
`rate`), each with everything else fixed:

1. sweep λ_vis ∈ {25 … 6400} with the task loss off → Spearman(λ_vis, bpp);
2. sweep λ_task alone at fixed λ_vis → does the task weight move the rate?
3. gate on/off at the same budget → does gating save bits at all?

If (1) is flat, the λ knob is still broken and `qstep` is the only honest answer;
both outcomes are reported.

### 2 — Train better (`fb-train`)

Longer runs (3000 iterations), 8-frame training windows so the training lag
distribution matches the GOP that is evaluated, full 576p for encoding and
evaluation, and variable-rate training so the evaluation grid is inside the trained
range. The claim to beat is x265 at matched PSNR; if it is not beaten, the number
that ships is the gap, not a promise.

### 3 — Ablation (`fb-ablate`)

Four configurations at matched bitrate, all with the same budget, data and seeds:

| config | gate | task loss |
|---|---|---|
| `run_neither` | off | off |
| `run_gate_only` | on | off |
| `run_task_only` | off | on |
| `run_gate_task` | on | on |

Each is evaluated on the same qstep grid; "matched bpp" is read off the fitted
curves (that is what BD-rate interpolates), not compared across different bitrates.

### 4 — Broader evaluation (`fb-broad`)

MOT20 with the same training/eval split discipline (`mot20` stage). KITTI Tracking
and Cityscapes Video cannot supply the MOT annotations this pipeline needs from a
Kaggle mirror: for those, only visual metrics are reported and the tracking columns
are left empty rather than filled with a number that means something else.

## Deviations from the slide, stated plainly

* ~~**I-frame.**~~ **Closed.** `intra="compressai"` now uses the frozen pretrained
  `bmshj2018-hyperprior` (`src/tadvc/intra.py`), verified on real frames by the
  `intra-check` kernel: quality 1/3/5 → 0.127/0.246/0.468 bpp at 29.4/32.9/36.3 dB.
  The zero-reference path is kept as `intra="self"` for ablations only.
* **Rate is a proxy.** `bpp` is `-log2 p` under the learned entropy model, not
  bytes on disk. The direction of the bias favours the neural method (a real coder
  with a mismatched model needs *more* bits than the proxy), so a TA-DVC win measured
  this way would have to be re-measured with a coder before being claimed.
* **Task loss is a proxy.** Feature distillation from a frozen YOLOv8s is
  differentiable and correlates with detection quality, but it carries no
  association/identity signal, so it cannot be expected to move IDF1 by itself.
* **HOTA.** Computed with the per-identity association definition (TrackEval's
  formula) but frame-local matching instead of TrackEval's global alignment; expect
  a few points of difference from the official scorer, reported as
  `hota` (ours) and never presented as the leaderboard number.

## Changelog of the audit fixes

| id | fix | test that pins it |
|---|---|---|
| F1 | objective rebuilt as `R + λ_vis·D + λ_task·L_task + λ_gate·L_gate` | `tests/test_lambda_control.py` |
| F2 | λ_task = ρ·λ_vis plumbed through one helper | `tests/test_codec_v2.py::test_task_lambda_scales_with_lambda_vis` |
| F3 | quantisation branches on `Module.training`, not `torch.is_grad_enabled()` | `tests/test_codec_v2.py::test_discretized_laplace_rate_is_positive_and_shrinks_with_qstep` |
| F4 | MOT reader/writer agree on the class column; predictions read with `class_ids=None` | `tests/test_mot_eval.py::test_predictions_are_read_back_without_class_filter` |
| F5 | `evaluate_mot` uses `mm.metrics.create().compute(...)` | `tests/test_mot_eval.py::test_perfect_tracking_scores_max` |
| F6 | HOTA uses per-identity AssA | `tests/test_mot_eval.py` (swapped ids / shared id) |
| F7 | `i_bpp` averaged over intra frames, `mv_bpp`/`res_bpp` over inter frames | `tests/test_codec_v2.py::test_codec_forward_and_sequence_rate` |
| F8 | gate divisor clamped to the entropy-model floor; motion latent gated too | `tests/test_codec_v2.py::test_gate_is_bounded_and_differentiable` |
| F9 | YOLO features captured with hooks (the neck's `Concat` needs lists) | Kaggle `smoke` stage |
| F10 | `seq_dirs` resolved from the mounted dataset, clip windows clamped, train∩eval asserted empty | kernel `run` stage |
| F11 | checkpoint stores the **resolved** codec config, so `use_gate=False` reloads | local end-to-end run + `smoke` |
| F12 | `motion.py` raises instead of silently using random RAFT weights | import-time behaviour |
| F13 | `gt/gt.txt` supported (real MOT17 layout) | `tests/test_data_mot.py` |
| F14 | MOT ignore regions (other classes, `mark == 0`) removed from predictions instead of charged as FP | `tests/test_mot_eval.py::test_predictions_on_ignore_regions_are_not_penalised` |
| F15 | device chosen from `torch.cuda.is_available()`; a CPU kernel runs the same code | Kaggle `smoke` stage (CPU + GPU) |
| F16 | smoke asserts PSNR *improves* over the untrained model instead of an absolute floor | Kaggle `smoke` stage |
| F17 | label files fetched from motchallenge.net when the Kaggle mirror ships no `gt.txt` | `prep` stage log |
| F18 | checkpoints exclude the lazily-built frozen RAFT backbone (a reload used to die on unexpected keys) | `tests/test_codec_v2.py::test_checkpoint_roundtrip_drops_the_frozen_backbone` |
| F19 | evaluation streams frame by frame instead of holding a 525-frame 576p clip plus float64 MS-SSIM maps (the worker was being OOM-killed) | `run` stage logs |
| F20 | each clip is encoded by itself, so rate, PSNR and MOTA describe the same frames | `run` stage `results.json` |
| F21 | training resolution is separate from evaluation resolution (5 MOT17 sequences at 576p float32 are ~12 GB and thrash the worker) | `train clips … GB in RAM` log line |
