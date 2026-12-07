# Cross-check summary: three independent audits, what they found, what was changed

Three subagents audited the work without writing any of it:

| audit | file | scope |
|---|---|---|
| spec | [`xcheck-spec.md`](xcheck-spec.md) | does the code implement the mid-term deck, and can its numbers be trusted |
| metrics | [`xcheck-metrics.md`](xcheck-metrics.md) | independent reimplementation of bpp / PSNR / MS-SSIM / MOTA / IDF1 / HOTA / BD-rate |
| eval | [`xcheck-eval.md`](xcheck-eval.md) | is the codec-vs-x265-vs-raw comparison fair and correctly measured |

## Net result of the audits

The first pass of the pipeline could not have produced a trustworthy number. Three
defects alone made every tracking metric meaningless, and one made the central
post-mid-term experiment a no-op:

1. `evaluate_mot` called an API that does not exist in motmetrics 1.4 (`mm.metrics.summarize`) → any run died at the first clip.
2. The MOT writer emitted class `-1` while the reader filtered class `1` → **every prediction row was dropped**, so MOTA/IDF1/HOTA would have been 0 for every method including raw video.
3. `hota()` computed and then ignored its identity-pair table, so `AssA ≡ DetA`: a perfect detector with permuted IDs scored 100.
4. The objective was `lambda_vis * (rate + visual + ...)`, i.e. a global rescale. Under Adam plus gradient clipping, `cos(∇L(λ=0.25), ∇L(λ=4)) = 1.0000` — the five-arm λ sweep trained the identical model five times and then measured a correlation on it.

All four are fixed and pinned by tests; the mapping is in the changelog of
[`../docs/future-work.md`](../docs/future-work.md) (F1–F17).

## Findings → disposition

| finding (auditor) | severity | disposition |
|---|---|---|
| λ sweep is scale-invariant, rate never moves (spec) | high | fixed: `L = R + λ_vis·D + …`; `tests/test_lambda_control.py` asserts the gradient direction moves with λ |
| MOT predictions silently dropped (spec, metrics) | high | fixed: writer emits class 1, predictions read with `class_ids=None`; test pins the round trip |
| `mm.metrics.summarize` does not exist (spec, metrics) | high | fixed: `mm.metrics.create().compute(...)` |
| HOTA identity-blind (spec, metrics) | high | fixed: per-identity AssA, frame-local matching; independent reimplementation agrees to 0.00 on synthetic, ≤0.2 on real GT |
| MOTA and HOTA scored on different prediction sets (eval) | high | fixed: one `drop_ignore_predictions` used by both |
| TA-DVC `bpp` from the whole sequence, PSNR from the clip (eval) | high | fixed: per-frame bpp exported, the clip's rate is the mean over the clip's own frames, with an assert that the windows match |
| `i_bpp` never averaged; `mv_bpp` diluted by intra frames (spec) | medium | fixed: intra mean over intra frames, motion/residual over inter frames |
| gate divisor unclamped → 20× error amplification (spec) | medium | fixed: clamped to the entropy-model floor |
| motion latent ungated although the deck says gated MV (spec) | medium | fixed: gate computed from the reference before flow, passed to the motion entropy model |
| YOLO feature walk breaks on `Concat` layers (spec) | high | fixed: forward hooks around a normal forward pass |
| `use_gate=False` checkpoint cannot reload (spec) | medium | fixed: checkpoint stores the resolved codec config |
| `seq_dirs: []` in every config (spec) | high | fixed: resolved from the mounted dataset at run time |
| eval clips beyond sequence length, "6 clips" ≠ 6 (spec, eval) | medium | fixed: clipped windows, 4 clips of 250 frames on native-resolution sequences |
| train/eval overlap possible (spec) | high | fixed: `assert` on the intersection, plus a MOT20 split that actually holds out a sequence |
| MOT ignore regions not handled → negative MOTA (metrics, eval) | medium | fixed: predictions answering only an ignore region are removed before scoring; test pins it |
| `std()` returned 0.0 for n<2 (eval) | low | fixed: returns nan, and a t-based 95% CI is reported |
| `kbps` assumed 30 fps for a 14 fps sequence (eval) | low | fixed: fps read from `seqinfo.ini` |
| x265 anchor weaker than it should be (eval) | medium | changed to `-preset medium`; the 4:2:0 chroma penalty (0.39 dB @35 dB ≈ 10% rate) is documented as a known pro-x265 bias |
| TA-DVC rate is a likelihood proxy, x265's is bytes (all) | high | not fixable inside this scope: reported in separate columns, labelled in every table |
| I-frame is self-coded, not the frozen CompressAI hyperprior (spec) | medium | documented as a deviation in [`../docs/future-work.md`](../docs/future-work.md) |
| motmetrics switch convention vs devkit IIR (metrics) | medium | documented; difference measured at 0.04–0.16 MOTA on real MOT17 |
| MS-SSIM channel-averaging convention (metrics) | low | documented; gap to `pytorch_msssim` ≤ 3.5e-3 |
| BD-PSNR sign reported as wrong by the metrics audit | — | **refuted**: direct probe gives +1.000000 dB for a +1 dB shift and `bd_rate` matches the closed form to 1e-12; the auditor's harness had the two curves swapped |
| 05 is 640×480 upscaled to 1024×576, anisotropic boxes (eval) | medium | not changed (it is the protocol), reported per sequence so the reader can separate 09 from 05 |

## What is still not credible, stated plainly

* Any difference of a few MOTA points between two methods: with 4 clips and a
  per-clip σ of 6–12, the 95% CI of a difference is ±9–18 points. The report prints
  the CI next to every mean for exactly this reason.
* ByteTrack cold-starts at the first frame of every clip, which costs FP and FN
  equally for all methods. It biases absolute MOTA, not the ranking.
* The rate axis mixes an entropy estimate with measured bytes. A TA-DVC advantage
  measured this way would have to be re-measured with a real coder before being
  claimed; the bias direction (a mismatched real coder needs more bits) is against
  the neural method, which is the only reassuring thing about it.
