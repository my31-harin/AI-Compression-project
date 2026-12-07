# Cross-check notes: what each audit changed, in one page

Open this file when someone asks "how do you know the numbers are right?".

1. **Three independent audits, none written by the author of the code.**
   `xcheck-spec.md` (code vs. the mid-term deck), `xcheck-metrics.md` (a from-scratch
   reimplementation of every metric), `xcheck-eval.md` (is the comparison fair).
   `xcheck-summary.md` maps every finding to its disposition.

2. **Four defects made the first pipeline's numbers meaningless** and were fixed before
   any run was reported:
   * `mm.metrics.summarize` does not exist → the evaluator crashed on the first clip.
   * MOT writer emitted class `-1`, reader filtered class `1` → every prediction dropped
     (all MOTA/IDF1/HOTA would have been 0, including for raw video).
   * `hota()` built an identity-pair table and never used it → `AssA ≡ DetA`, so permuted
     identities scored 100.
   * the loss was `lambda_vis * (rate + visual + …)`: a global rescale that Adam ignores.
     All five "λ settings" trained the identical model.

3. **Independent agreement after the fixes:**
   * HOTA vs the auditor's reference implementation: 0.00 on synthetic, ≤0.20 on real GT.
   * PSNR: 1.3e-6 dB. bpp/kbps: exact. BD-rate: both match the closed form to 1e-12.
   * MS-SSIM differs by ≤3.5e-3 because of a channel-averaging convention (documented).
   * MOTA differs from the MOTChallenge devkit by the motmetrics switch convention
     (0.04–0.16 on real MOT17) — documented, not hidden.

4. **What the audits could not fix** and that the report therefore states:
   the neural rate is an entropy estimate, not bytes; the I-frame is self-coded rather than
   the deck's frozen CompressAI hyperprior; 4-clip means have a ±9–18 point CI on MOTA
   differences, which is larger than several effects in the deck's own table.
