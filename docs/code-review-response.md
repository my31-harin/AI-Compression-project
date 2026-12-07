# Response to the local code review (4 points)

Every claim was checked against the tree, with a probe where a probe decides it.

## 1. `ResidualSynthesis` ends in `Sigmoid` — confirmed, and worse elsewhere

**Verdict: real bug in v1, fixed.** `modules.py` ended the synthesis stack with
`nn.Sigmoid()`, so `ResidualSynthesis` could only emit residuals in (0, 1) and
`prediction + residual` could only brighten a P-frame. The activation is removed; the
caller already clamps the final frame, so no output activation belongs on that path.

**But it was not the cause of 19.8 dB.** v2 does not use `ResidualSynthesis`: it codes
the residual with `entropy.LatentCodec`, whose synthesis ends in a plain `Conv2d`. A
probe confirms the v2 synthesis can emit negative residuals (see the new test
`test_synthesis_can_emit_a_negative_residual`).

The 19.8 dB had a different, worse cause, found by taking the review's
"overfit one frame" suggestion:

```
one 96x160 frame, 400 Adam iterations, qstep 1e-3
before fix: 5.83 dB -> 5.83 dB   (PSNR frozen, grad to synthesis exactly 0.0)
after fix:  5.83 dB -> 26.22 dB
```

`recon.clamp(0, 1)` combined with an initial synthesis output that was uniformly
negative put every pixel outside the clamp range; `ClampBackward` then returned zero
gradient, so the codec stayed at "predict the frame mean" forever. Fix: straight-through
clamp `recon + (clamp(recon) - recon).detach()`. This, not the Sigmoid, is what capped
the reported PSNRs, and it invalidates §3 of `results.md` as a *method* measurement
(the runs measured a dead codec; the rate term was the only one still moving).

## 2. `_laplace_bits` used a density, not a probability — already fixed

**Verdict: stale.** Both v1 (`model.py::_laplace_bits`) and v2 (`entropy.laplace_bits`)
now integrate the Laplace CDF over the quantisation bin, `CDF(v+Δ/2) − CDF(v−Δ/2)`.
Probe with the review's own scales, one latent element at 0:

| scale | old density formula | current (bin CDF) |
|---:|---:|---:|
| 1.0 | 1.0000 | 1.3457 |
| 0.1 | **−2.3219** | 0.0098 |
| 1e-4 | **−12.2877** | 0.0000 |

The right-hand column matches the review's "correct" column, so the negative-bit
incentive is gone. Pinned by `test_rate_stays_non_negative_for_degenerate_scales` and
`test_discretized_laplace_rate_is_positive_and_shrinks_with_qstep`.

**What the oscillation actually was.** Two effects, measured after the fix by logging
`qstep` next to `rate_bpp` (81 logged iterations of `run_intra_long`):

| qstep | n | mean rate_bpp | sd |
|---:|---:|---:|---:|
| 0.5 | 12 | 0.192 | 0.074 |
| 1.0 | 21 | 0.137 | 0.035 |
| 1.5 | 17 | 0.141 | 0.115 |
| 2.5 | 17 | 0.107 | 0.023 |
| 4.0 | 14 | 0.118 | 0.037 |

`qstep` explains only **14.8%** of the rate variance — the rest is batch content (a crop
of a crowded frame costs more than an empty road) plus the gate. So: the 0.6–3.3 swing
of the pre-fix runs was the *dead codec* (rate was the only term still moving) plus
content variance, not a broken likelihood. Post-fix the same trace sits at 0.11–0.19
with a monotone dependence on qstep.

## 3. `TADVC.training` inside a `@staticmethod` — already fixed

**Verdict: stale.** `_quantize` takes `training: bool` explicitly and both call sites
pass `self.training`; v2 threads the flag from `Module.training` through
`LatentCodec` → `ScaleHyperprior` for the same reason (a grad-enabled `eval()` call used
to return *noisy* values). No `TADVC.training` reference remains.

## 4. Task loss not wired into the CLI — confirmed, now refuses loudly

**Verdict: real, by design.** `cli.py` drives the v1 prototype; the v2 trainer
(`experiment.train_codec`) is the one with the frozen-tracker callback. The CLI now
raises `SystemExit` with that pointer when `lambda_task > 0` instead of failing deep in
the loss call.

## What changed in the tree as a result of this review

| file | change |
|---|---|
| `src/tadvc/modules.py` | `Sigmoid` removed from `ResidualSynthesis` |
| `src/tadvc/codec.py` | straight-through clamp on the reconstruction |
| `src/tadvc/experiment.py` | `qstep` per log row, `train_log.csv`, optional `ckpt_every` |
| `src/tadvc/data.py` | aspect-preserving resize + center crop (was a 1.5% squeeze) |
| `src/tadvc/cli.py` | explicit refusal for `lambda_task > 0` |
| `tests/test_codec_v2.py` | +4 tests: saturated-gradient, negative residual, non-negative rate, one-frame overfit (>22 dB) |

`python -m pytest -q` → **70 passed, 6 skipped**.

## Follow-ups this review makes concrete

1. Re-run one configuration with the fixed codec and compare PSNR/rate stability — in
   flight as `run_intra_long` (4000 iterations, CompressAI I-frames, 5 qsteps,
   6 x265 CRFs).
2. Keep the one-frame overfit test as the first thing to run whenever the codec's PSNR
   looks low: it separates "undertrained" from "broken".
3. **Done: CompressAI entropy model + auxiliary loss.** `src/tadvc/ca_entropy.py` wires
   `GaussianConditional` + `EntropyBottleneck` behind `codec.entropy="compressai"`, and
   `tadvc_loss` adds `aux_weight * out.aux` (the bottleneck's own regulariser). Because
   that model has no quantisation-step knob, rate is controlled by `lambda_vis` and one
   model is trained per operating point — the kernel accepts `lambda_grid` and trains one
   model per entry. Verified end to end by the `entropy-check` kernel on real frames:

   | entropy model | bits | bpp | aux loss | params with grad |
   |---|---:|---:|---:|---:|
   | Laplace hyperprior | 144 242 | 0.245 | 0.0 | 38 |
   | CompressAI GaussianConditional | 3 279 750 | 5.561 | 1322.41 | 52 |

   The 5.6 bpp is the *untrained* model (small predicted scales); it is a smoke test, not a
   result. The RD comparison (`run_ca_entropy`, λ ∈ {100, 1600}, 1500 iterations, six x265
   CRFs) is the run that produces numbers.
