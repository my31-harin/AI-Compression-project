# Results

Every number here came out of a Kaggle run whose artefacts sit under `runs/kaggle/`;
the mechanical tables (one row per clip, plus the regenerated rate table) are in
[`results-tables.md`](results-tables.md) — regenerate them with
`python scripts/collect_results.py --write`. The questions these runs answer are in
[`future-work.md`](future-work.md); what three independent audits changed before any
number was reported is in [`../reports/xcheck-summary.md`](../reports/xcheck-summary.md).

The per-clip numbers in §3 were transcribed from the four run logs, saved verbatim
under `runs/kaggle/logs/` (`tadvc-run-gate-task.body.txt`, `-neither`, `-gate-only`,
`-task-only`) so the transcription can be checked against the raw output.

## 0. Correction: the v2 codec as first measured was dead at initialisation

An external code review of `modules.py`/`model.py` (the v1 scaffold) found a residual
path that could only brighten a frame. Checking the same question against v2 with a
one-frame overfit probe found a worse variant: `recon.clamp(0, 1)` on a network whose
initial output was uniformly negative, so **every** pixel sat outside the clamp range,
`ClampBackward` returned zeros, and the codec sat at "predict the frame mean" forever.

Measured on one 96x160 frame, 400 Adam iterations, no effective quantisation:

| codec | PSNR after 0 iters | PSNR after 400 iters |
|---|---:|---:|
| before the fix | 5.83 dB | **5.83 dB** (frozen) |
| after the fix | 5.83 dB | **26.22 dB** |

The fix is a straight-through clamp (`recon + (clamp(recon) - recon).detach()`), which
keeps the forward output in [0,1] while letting the gradient through where the value
saturated. v1's `ResidualSynthesis` also had an unconditional `Sigmoid`, so its
residual could never be negative; it is removed (the caller already clamps).

**Consequence for the numbers below:** every run in §3 was made with the dead codec.
They are honest measurements *of that code*, but they say nothing about the method —
the only term still receiving gradient was the rate, which is why the rate term moved
and PSNR did not. §3 is kept as a record of the measurement pipeline working end to end;
`run_intra_long` (longer training, CompressAI I-frames, 5 qsteps, 6 CRF x265) is being
re-run with the fix, and its numbers supersede §3.

## 1. Was the measurement sound? (the blocking problem)

The v2 tree could not have produced a trustworthy number:

* `evaluate_mot` called `mm.metrics.summarize`, which motmetrics does not have → the
  evaluator crashed on the first clip.
* the MOT writer emitted class `-1` while the reader filtered class `1` → every
  prediction was dropped, so MOTA/IDF1/HOTA were 0 for *every* method, raw video included.
* `hota()` built an identity-pair table and never used it → `AssA ≡ DetA`: a perfect
  detector with permuted IDs scored 100.
* the objective was `λ·(R + D + …)`, a global rescale; Adam ignores it, so the five λ
  arms were the same optimisation five times.

All four are fixed and pinned by tests (`64 passed, 6 skipped`). Evidence from the
`smoke` stage (`runs/kaggle/tadvc-smoke-cpu`):

| check | value |
|---|---|
| raw-video tracking, 24 real MOT17-09 frames | MOTA 13.75 · IDF1 55.93 · HOTA 54.15 |
| detection rows parsed from the prediction file | 215 (not 0 — the class bug is gone) |
| frozen-YOLO distillation loss, student vs teacher | 1.14e-4, finite, gradients reach the pixels |
| PSNR, untrained → 20 iterations | 7.53 dB → 8.87 dB |

## 1b. Frozen CompressAI I-frames (spec item, previously a deviation)

`intra="compressai"` loads `bmshj2018-hyperprior` pretrained and frozen; the kernel
`tadvc-intra-check` verified it on four real MOT17-09 frames at 576p
(`runs/kaggle` artifact `intra_check.json`):

| quality | bpp | PSNR | MS-SSIM |
|---|---:|---:|---:|
| 1 | 0.1266 | 29.40 | 0.9442 |
| 3 | 0.2457 | 32.93 | 0.9678 |
| 5 | 0.4681 | 36.32 | 0.9843 |

Two things follow. The I-frame path is now the deck's, not a stand-in, so the deviation
listed in `future-work.md` is closed. And the anchor is honest: at 0.13 bpp the frozen
pretrained intra coder gives 29.4 dB where x265 CRF 28 gives ~35 dB at 0.121 bpp — the
neural intra coder is not competitive either, which is why the P-frame result cannot be
blamed on the intra path alone.

Dependency note for reproduction: `compressai==1.2.6` imports `torch_geometric` and
`pytorch_msssim` at module load; both are installed with `--no-deps` so the image's
torch/torchvision pair is never replaced.

## 2. Rate control (`fb-rate`) — the deck's "next step 1"

Objective is now `L = R + λ_vis·D_vis + λ_task·L_task + λ_gate·L_gate` with
`λ_task = ρ·λ_vis`; a regression test asserts the gradient direction actually moves
with λ_vis instead of being a rescaled copy.

Measured (`runs/kaggle/tadvc-rate`, 80 iterations per arm, MOT17-09):

| arm | bpp | PSNR |
|---|---:|---:|
| λ_vis = 50 | 0.362 | 17.46 |
| λ_vis = 5000 | 1.988 | 22.52 |

Spearman(λ_vis, bpp) = **+1.00**. The sign follows the convention (rate weight 1,
λ_vis on distortion), the point is that the knob **moves the rate** — 5.5× across two
decades. The gate on/off arm (0.0008 vs 0.0007 bpp) is uninformative at 80 iterations
and is reported as *not measured*, not as a null result.

## 3. Rate–distortion–task and ablation (`fb-train`, `fb-ablate`)

> **Historical, pre-fix.** The table in this section was produced with the codec that
> had the dead-clamp bug (§0): the reconstruction never trained, so these numbers
> measure the measurement pipeline, not the method. They are kept because the pipeline
> behaviour (tracker, MOT parsing, aggregation) is what they demonstrate. The post-fix
> numbers come from `run_intra_long` and are reported in §3b.

Four configurations, identical data (MOT17 02/04/10/11/13), identical 900 iterations,
identical clips (09@1, 09@251, 05@1 — 200 frames each) and identical frozen
YOLOv8s+ByteTrack, re-instantiated per clip. Means over the three clips:

| config | q=0.5 MOTA | q=0.5 HOTA | q=1.5 MOTA | q=1.5 HOTA | q=4.0 MOTA |
|---|---|---|---|---|---|
| neither (no gate, no task) | 42.29 | 39.45 | 35.95 | 34.40 | −0.15 |
| gate only | 41.47 | 39.32 | 27.10 | 27.99 | −0.03 |
| task only | 38.78 | 38.60 | 34.41 | 33.92 | −2.03 |
| gate + task | 39.25 | 40.03 | 36.50 | 37.15 | 9.66 |
| raw video | 32.03 | 46.08 | — | — | — |
| x265 CRF 28 | 31.60 | 45.00 | — | — | — |
| x265 CRF 44 | 34.14 | 40.98 | — | — | — |

Rate of the learned codec on the same clip (MOT17-09@1): q=0.5 → **3.74 bpp**,
q=1.5 → 3.12 bpp, q=4.0 → 0.33 bpp, with PSNR 19.8 → 15.4 → 10.9 dB. x265 CRF 28 is
0.121 bpp at ≈35 dB under the same protocol.

### 3b. Post-fix run

`run_intra_long`: 4000 iterations, frozen CompressAI I-frames, five quantisation steps,
six x265 CRFs, same three clips. Numbers are filled from the kernel log by
`scripts/log_to_results.py` + `scripts/plot_curves.py`; see
[`figures/tracking-vs-bpp.png`](figures/tracking-vs-bpp.png) and the paired table from
`scripts/paired_analysis.py`.

`run_intra_long`: 4000 iterations, frozen CompressAI I-frames (quality 3), five
quantisation steps, six x265 CRFs, the same three clips and the same frozen tracker.
Means over the three clips (raw video: MOTA 31.69, HOTA 45.84):

| method | point | bpp | PSNR | MOTA | HOTA |
|---|---|---:|---:|---:|---:|
| x265 | CRF 24 | 0.1615 | — | 30.83 | 45.31 |
| x265 | CRF 28 | 0.1004 | — | 31.22 | **44.75** |
| x265 | CRF 32 | 0.0636 | — | 31.07 | 45.42 |
| x265 | CRF 36 | 0.0403 | — | 33.49 | 44.20 |
| x265 | CRF 40 | 0.0255 | — | 31.04 | 43.03 |
| x265 | CRF 44 | 0.0159 | — | 33.24 | 40.91 |
| TA-DVC | q=0.5 | 0.1132 | 22.70 | 32.20 | 41.55 |
| TA-DVC | q=1.0 | 0.0842 | 22.61 | 30.86 | 40.39 |
| TA-DVC | q=1.5 | 0.0756 | 22.54 | 31.21 | 39.96 |
| TA-DVC | q=2.5 | 0.0660 | 22.39 | 30.79 | 38.36 |
| TA-DVC | q=4.0 | 0.0549 | 22.20 | 30.69 | 38.89 |

Curve: [`figures/tracking-vs-bpp.png`](figures/tracking-vs-bpp.png) (regenerate with
`scripts/plot_curves.py runs/kaggle/tadvc-run-intra-long/results.json`). x265 PSNR is
blank because the kernel logged only its rate and tracking numbers; the protocol value
for CRF 28 at this resolution is ≈35 dB, i.e. **≈12 dB above the codec at the same
rate**, which is the interesting part: pixels are far worse, tracks are not.

### Paired comparison (`scripts/paired_analysis.py`, same clip, matched bpp)

| clip | bpp | ΔMOTA | ΔIDF1 | ΔHOTA |
|---|---:|---:|---:|---:|
| 05@1 | 0.0925 | +3.21 | −1.32 | −1.72 |
| 09@1 | 0.0858 | −1.07 | −2.94 | −4.81 |
| 09@251 | 0.0581 | −1.79 | −7.40 | −6.68 |
| **mean** | | **+0.11 ± 3.06** | **−3.89 ± 3.56** | **−4.40 ± 2.83** |

Against raw video at the codec's own operating points: ΔMOTA −0.49 ± 3.51,
ΔIDF1 −5.36 ± 6.05, ΔHOTA −5.88 ± 4.74 (0/3 clips positive on all three).

**Reading.** At matched bitrate the fixed codec is *at parity on MOTA* (+0.11, CI covers
zero) and **behind on HOTA and IDF1** (−4.4 and −3.9, all three clips negative, which is
the strongest signal n=3 can produce: sign test p=0.25 is the floor). So the honest
statement is "same detection score, worse association", not the factor-of-30 rate gap
that the dead codec produced. PSNR is 12 dB below x265 at the same rate while MOTA is
unchanged — the task-aware premise in miniature, and also what denoising alone would do.



### What that says

1. **The rate axis works and is coarse.** 3.74 → 0.33 bpp on one clip (11×) with PSNR
   19.8 → 10.9 dB. The deck's "0.18–0.24 bpp at every point" is gone.
2. **The codec is far from competitive at this budget.** At equal MOTA (≈37 on 09@1),
   TA-DVC spends 3.7 bpp where x265 CRF 28 spends 0.121 — a factor of 30, against the
   2.7–3.7× the mid-term reported. The training log shows why: `rate_bpp` oscillates
   between 0.6 and 3.3 across iterations of a single run, i.e. the entropy model has
   not converged after 900 iterations. This is a compute result, not a method result.
3. **BD-rate was not computed, deliberately.** It needs ≥4 monotone points per curve;
   the sweep produced 3, and the implementation raises instead of inventing a number.
   With 3 points the honest statement is the factor-of-30 gap in (2).
4. **The ablation has no effect beyond noise.** Spread across the four configurations
   at q=0.5 is 3.5 MOTA points; two clips of the *same* raw sequence differ by 10.4
   points. With n=3 the t-based 95% CI on a difference exceeds every pairwise gap, so
   "gate helps" and "task loss helps" are both unsupported. The one consistent pattern
   is q=4.0 collapsing tracking (0–13 detections survive): *too few bits* is
   detectable, *which* bits is not, at this budget.
5. **Moderate compression can help the tracker.** On 05@1, raw MOTA is 11.14 while
   TA-DVC q=1.5 reaches 24.01 and x265 CRF 44 reaches 19.26 — denoising removes false
   positives, the same phenomenon the deck reported (FP 331 → 100 as CRF rises). It is
   not evidence for the codec.

## 4. Broader evaluation (`fb-broad`)

**Not delivered.** The MOT20 stage is wired (train 02/05, hold-out 03, plus the assert
that refuses a leaky split) and was run twice; both attempts died before the first
clip. Cause, found afterwards by listing the mount: `nghanguyntrn/mot20-dataset`
ships `MOT20/test/MOT20-0x` images plus `annotations/*.json` and **no**
`train/*/img1`, so the train sequences the config asks for do not exist there, while
`MOT20Labels.zip` only supplies the `gt.txt` side. Two further mirrors were surveyed
afterwards — `ismailbouknify/mot-20` (no `img1`/`gt.txt` exposed, archive only) and
`malakgendy/mot20traintest` (despite the name, only `MOT20/test/MOT20-04/img1` is
present) — so no public Kaggle MOT20 mirror tested carries `train/*/img1` plus GT. The next step is a data step, not a
code step: mount a mirror that has `MOT20/train/MOT20-02|03|05/img1` (or upload those
images as a private dataset) and re-push `mot20`.
KITTI Tracking and Cityscapes Video are in the same position — no Kaggle mirror carries
MOT-format annotations — so they stay visual-only and are **not** reported as tracking
numbers.

## 5. Why MOTA can exceed the raw baseline

Compression cannot add information, yet TA-DVC q=0.5 scores MOTA 51.67 against raw
video's 37.26 on MOT17-09@1. It is a property of MOTA, not a bug: at a fixed detector
threshold the raw tracker emits 1982 boxes for 1645 objects (precision 0.66), the codec
emits 1344 (precision 0.82), and MOTA charges `FP + FN`, so a 438-box drop in false
positives outweighs a 200-box rise in misses. IDF1 barely moves and **HOTA falls**
(49.7 → 45.3) because HOTA also counts association. x265 CRF 44 shows the same shape
(MOTA 41.2, HOTA 44.5), so it is not evidence for the codec. Full decomposition,
including the arithmetic and the per-clip table: [`anomaly-mota.md`](anomaly-mota.md)
(`python scripts/explain_mota.py`).

## 6. What would make the deck's claim testable

1. Train until the entropy model stops oscillating, then re-run these four
   configurations. Today's numbers measure the pipeline, not the method.
2. Four or more rate points per curve so BD-rate exists, reported with its CI.
3. A real arithmetic coder before claiming a bitrate win — the likelihood proxy is
   optimistic for the neural method.
4. More clips (or full sequences) so the MOTA CI drops below the effect claimed; at
   n=3 no tracking conclusion is defensible. Until then use the paired analysis
   (`python scripts/paired_analysis.py`) rather than a difference of means: it removes
   the between-clip variance that dominates the unpaired comparison.
5. Replace the single `conf=0.25` operating point with a confidence sweep (or AP-style
   reporting); the MOTA-above-raw artefact disappears with it.
