# Task-Aware Video Compression for Multi-Object Tracking

### Final project report · AI Compression (260GEG01)

**Author:** Nguyen Xuan Thao Mai — Ewha Womans University
**Code:** `AI-Compression-project` (codec, baselines, tracker) · `tad_hybrid_mot17.ipynb` (measurement harness)

---

## Abstract

Standard video codecs allocate bits for human viewers, while many deployed systems send video to a machine. This report studies the tracking-oriented branch of that problem on MOT17: can a codec spend fewer bits while a frozen YOLOv8s + ByteTrack pipeline keeps its accuracy? Three levers are measured under one protocol: (i) encoder configuration, (ii) encoder-side region-of-interest (ROI) allocation, and (iii) a decoder-side restoration network trained with a task loss. Results on five 150-frame clips from three sequences show that encoder configuration is the only lever that reliably reduces rate (−9.5% to −12.7% bpp at equal CRF, PSNR +0.19 dB, HOTA unchanged), that three independent encoder-side ROI implementations do not reduce rate at matched tracking quality, and that a 0.71 M-parameter restorer adds +3.9 Recall and +2.7 AP50 at **zero additional bits**, at the cost of 0.5 dB PSNR. The HOTA gain is smaller and not robust (+0.56 mean, positive on 2 of 5 clips): the restorer raises false positives in distractor regions, and sweeping the confidence threshold does not convert that into HOTA. Negative results are reported in full, including a detection-loss variant that degraded every metric while its training objective improved.

---

## 1. Problem and scope

Autonomous vehicles and UAVs stream HD video to a processing endpoint. H.264/H.265/H.266 were designed against human perceptual metrics and spend bits on background detail that a detector does not use. Video Coding for Machines (VCM) inverts the objective: preserve what the downstream model needs, discard the rest.

The task studied here is multi-object tracking. Given a compressed video, a frozen detector-tracker pair (YOLOv8s + ByteTrack) produces tracks; quality is measured by MOTA, IDF1, HOTA, Recall and AP@0.5 against MOT17 ground truth, and rate by measured bitstream size.

**Scope of this report.** Everything reported was measured on this machine or on a rented T4, with the code in the repository. Numbers that were not measured are labelled as such. The report does not claim state-of-the-art results and does not claim a paired bitrate reduction against the neural baseline of the mid-term evaluation — Section 4.6 states what the two tables can and cannot be compared on.

---

## 2. Method

The design follows one constraint: **the decoder must remain a standard HEVC decoder**, so that the approach is deployable next to an existing codec rather than replacing it. That leaves three places to act.

### 2.1 Layer 1 — encoder configuration (base)

The reference anchor used in the mid-term evaluation was `libx265` at `preset=veryfast`, `tune=zerolatency`, `keyint=8`, `bframes=0`. The low-latency GOP of 8 is kept, because it is a constraint of the deployment scenario, but the preset and the B-frame decision are not: `preset=medium`, `bframes=3`, `tune` removed (the zerolatency tune forces `bframes=0` and must be dropped when B-frames are enabled).

### 2.2 Layer 2 — encoder-side allocation

Three implementations were built and measured, because the first two failed and the failure mode had to be identified:

1. **Background blur before encoding.** Frames are blended towards a blurred background outside dilated detector boxes, then encoded. No side information is needed (the decoder decodes a normal stream).
2. **Two-stream plate.** A foreground plate (object pixels kept, background flattened to a constant) is encoded at a low CRF; a background plate (object regions blurred) is encoded at a high CRF; the decoder recombines them. The mask is recovered from the foreground plate itself by thresholding against the measured flat value, so the scheme carries **zero side bits**.
3. **Single-stream QP map plus strong AQ.** Per-frame QP derived from the ROI share of each frame, injected through `x265 --zones`, combined with `aq-mode=3:aq-strength=1.2`.

A calibration step was required for (3): in the `libx265` 4.3 build used here, `--zones` sets an **absolute** QP rather than an offset (CRF 36 → measured `Avg QP` 36.18; `q=10` produces QP-10 quality, not 36+10). The notebook therefore parses `Avg QP` from the encoder log to build a CRF→QP table before emitting zones. `--qpfile` was also tested and is **silently ignored** by this build (identical bitstream, identical average QP), so it could not be used.

### 2.3 Layer 3 — decoder-side restoration

A small residual network runs on the decoded frames:

- **Input:** decoded frame *t* and decoded frame *t−1* (6 channels); **output:** a residual added to frame *t*, so the network starts from the identity.
- **Architecture:** three-level encoder–decoder, base width 32, residual blocks, nearest-neighbour upsampling. **0.71 M parameters.**
- **Loss:** `L1(restored, original) + 0.5 · MSE(f_YOLO(restored), f_YOLO(original))`, where `f_YOLO` is the output of layer 6 of the frozen YOLOv8s backbone. Gradients flow to the image, not to the detector.
- **Training data:** 1200 samples generated by actually encoding random 3-frame crops at CRF ∈ {34, 38, 42, 46} and storing (decoded *t*, decoded *t−1*, original *t*, GT boxes). 6000 iterations, batch 16, 224×224 crops.

Because restoration happens after decoding, it adds **no bits**; any metric gain is free in rate.

### 2.4 Measurement protocol

Three changes were made to the mid-term evaluation, all of which affect the numbers:

1. **Distractor handling.** MOT17 ground-truth rows of class 2/7/8/12 (person-on-vehicle, static person, distractor, reflection) are used as ignore regions: tracker boxes overlapping them by IoU ≥ 0.5 are removed from the false-positive count and reported separately as `FP_dist`. The mid-term table counted them as false positives.
2. **PSNR split.** PSNR is reported over the whole frame *and* separately inside/outside ground-truth object boxes (`PSNR_in`, `PSNR_out`). A single frame-wide PSNR penalises any method that deliberately spends fewer bits on background, which makes it an invalid criterion for this problem.
3. **Matched-bpp comparison.** Methods are compared by interpolating each rate–accuracy curve on a log-bpp grid at fixed bpp, not by comparing discrete operating points.
4. **Confidence sweep.** Tracker outputs are stored, so HOTA/Recall can be recomputed at several confidence thresholds without re-running the tracker. This matters because restoration raises detector confidence globally (Section 5.3).

---

## 3. Experimental setup

| Item | Setting |
|---|---|
| Data | MOT17, 7 FRCNN sequences, resized to height 576 (width multiple of 64) |
| Training sequences (restorer bank) | 02, 04, 10, 11, 13 |
| Evaluation clips | 5 clips × 150 frames: 05@1, 05@301, 09@1, 09@151, 02@1 |
| Tracker | YOLOv8s + ByteTrack, frozen; detections at conf 0.05, MOT scoring at conf ≥ 0.25 |
| Codec | `libx265` through ffmpeg; GOP 8; CRF grids per method |
| Hardware | NVIDIA T4 (Colab), CPU for offline re-scoring |
| Reproducibility check | The `roi-oracle` row is bit-identical across two independent runs (bpp 0.0449, HOTA 46.265) |

**Statistical strength.** Five clips from three sequences. Confidence intervals resample clips, not videos, and only two evaluation videos are held out; they are indicative, not conclusive. `AP50` in all tables is the AP@0.5 of the **tracker output** (Track-AP50), not of a standalone detector.

---

## 4. Results

### 4.1 Main table (mean over 5 clips)

| Method | bpp | PSNR | HOTA | Recall | AP50 | MOTA |
|---|---:|---:|---:|---:|---:|---:|
| Raw video (no compression) | – | – | 46.60 | 58.95 | 56.39 | 45.67 |
| x265 tuned · CRF 30 | 0.078 | 34.21 | 45.54 | 55.46 | 53.14 | 43.95 |
| x265 tuned · CRF 34 | 0.049 | 32.27 | 45.59 | 53.88 | 51.83 | 44.17 |
| x265 tuned · CRF 38 | 0.031 | 30.28 | 43.23 | 49.79 | 48.05 | 40.88 |
| x265 tuned · CRF 42 | 0.019 | 28.23 | 38.58 | 43.01 | 41.51 | 35.41 |
| + AQ only (CRF 38) | 0.033 | 30.42 | 43.76 | 50.41 | 48.56 | 41.12 |
| **+ restorer (CRF 38)** | **0.031** | 29.79 | **43.64** | **53.65** | **50.71** | 41.52 |
| ROI oracle (GT boxes, 2-stream plate) | 0.045 | 25.48 | 46.27 | 53.21 | 51.36 | 44.29 |

`PSNR_in` / `PSNR_out` for the oracle row are 30.59 / 23.74 dB: the frame-wide 25.48 dB is an artefact of the background being deliberately discarded, which is exactly why the split is reported.

### 4.2 Encoder configuration (layer 1)

Same five clips, same scoring, only the encoder settings differ:

| CRF | bpp anchor (veryfast/zerolatency) | bpp tuned (medium/bf3) | Δbpp | ΔPSNR | ΔHOTA |
|---|---:|---:|---:|---:|---:|
| 30 | 0.0896 | 0.0782 | −12.7% | +0.19 dB | +0.21 |
| 34 | 0.0556 | 0.0494 | −11.1% | +0.19 dB | +0.23 |
| 38 | 0.0347 | 0.0311 | −10.4% | +0.19 dB | −0.10 |
| 42 | 0.0213 | 0.0193 | −9.5% | +0.22 dB | −0.42 |

On a separate 60-frame sweep, B-frames alone account for −17% bpp at CRF 32 and −14% at CRF 40; extending the GOP beyond 8 (which the deployment constraint forbids) gives −26%.

### 4.3 Decoder restoration (layer 3)

Δ against the same operating point, therefore at identical bpp, n = 5 clips:

| Base | ΔHOTA | ΔRecall | ΔAP50 | ΔFP_dist | ΔPSNR |
|---|---:|---:|---:|---:|---:|
| x265@38 + restorer | +0.41 [−1.30, +3.18] | **+3.87** [−0.18, +6.52] | **+2.66** [−1.29, +4.61] | +57.6 | −0.50 dB |
| roi-qp@38 + restorer | −0.90 [−4.43, +3.34] | +4.03 [+0.54, +6.34] | +2.43 [+0.15, +4.41] | +52.2 | −0.86 dB |

Per clip, for the first row: ΔHOTA = +0.98, +0.13, −1.30, −0.95, +3.18; ΔRecall = +5.71, +4.80, −0.18, +2.49, +6.52.

### 4.4 Encoder-side ROI (layer 2) — matched-bpp deltas

| Implementation | bpp | n clips | ΔHOTA | ΔRecall |
|---|---:|---:|---:|---:|
| Background blur (earlier round) | 0.03–0.04 | 5 | −0.06 … +0.16 | −1.2 … −1.5 |
| Two-stream plate | 0.03 | 4 | +0.06 | −1.46 |
| Two-stream plate | 0.04 | 5 | +0.16 | −1.17 |
| Per-frame QP map (±6 QP) | 0.04 | 3 | −3.61 | −3.71 |
| Per-frame QP map (±3 QP) + AQ | 0.03 | 4 | −0.49 | −1.52 |
| Per-frame QP map (±3 QP) + AQ | 0.04 | 5 | −0.72 | −1.63 |

Only AQ, isolated from the QP map, is positive: +0.54 HOTA on average across clips at +3.8% to +9.5% bpp (per-clip ΔHOTA +2.68, −0.85, +0.74, −0.39, +0.50).

### 4.5 Confidence threshold (re-scored on the same run as 4.3)

The tracker is run once per method and its boxes are stored with their confidences, so the metrics can be recomputed at any threshold without touching the decoder or the restorer. The table below uses the **same five clips, the same tuned base and the same restorer** as Section 4.3, so its base row must equal the CRF-38 row there (43.23 HOTA, 49.79 Recall) — it does.

| conf | x265 HOTA | + restorer HOTA | ΔHOTA | ΔRecall | ΔMOTA | FP_dist (base → restorer) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 43.23 | 43.79 | +0.56 | +3.82 | +1.84 | 64 → 123 |
| 0.35 | 43.04 | 43.76 | +0.72 | +3.84 | +1.96 | 47 → 94 |
| 0.45 | 42.46 | 43.17 | +0.71 | +3.35 | +1.34 | 29 → 66 |
| 0.55 | 40.99 | 41.54 | +0.55 | +2.52 | +1.38 | 13 → 35 |

Two things follow, and they are less favourable than an earlier draft of this section claimed.

1. **Sweeping the threshold does not create a HOTA gain.** Both methods degrade as the threshold rises; the gap stays between +0.55 and +0.72 across the whole range. Best base (43.23 at conf 0.25) versus best restorer (43.79 at conf 0.25) gives **+0.56**, not the +0.90 that came from comparing a restorer at 0.35 against a base at 0.25.
2. **The HOTA gain is not robust per clip.** At conf 0.25 the per-clip ΔHOTA is +3.08, +2.22, −0.52, −1.00, −0.96 — **positive on 2 of 5 clips**. Recall is the stable signal: +6.67, +7.14, +3.44, +0.18, +1.72, positive on 5 of 5. `FP_dist` roughly doubles (64 → 123), which is why HOTA does not follow Recall.

The restorer in this run was retrained from the same seed and recipe; its HOTA differs from Section 4.3 by 0.15 (43.79 vs 43.64), which is the run-to-run noise of training, not of the measurement — the base rows are bit-identical between the two runs.

### 4.6 Common benchmark: every method on the same six clips

Every row below was measured on the same six clips (05@1, 05@301, 05@601, 09@1, 09@151, 09@301), 150 frames each, with the same tracker, the same resize to **576×1024** — the geometry the neural codec was trained at — and the same HOTA definition. Every method has **n = 6 clips**; the `clips` column states it.

| Method | clips | bpp | PSNR | HOTA | Recall | AP50 | MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw video | 6 | – | – | 50.27 | 65.78 | 61.45 | 51.34 |
| x265 anchor · CRF 28 | 6 | 0.118 | 35.24 | 50.47 | 64.29 | 60.30 | 52.10 |
| x265 anchor · CRF 32 | 6 | 0.072 | 33.36 | 50.17 | 62.85 | 59.07 | 52.10 |
| x265 anchor · CRF 36 | 6 | 0.045 | 31.45 | 49.44 | 60.23 | 56.83 | 49.86 |
| x265 tuned · CRF 30 | 6 | 0.078 | 34.34 | 50.30 | 63.57 | 59.45 | 51.32 |
| **x265 tuned · CRF 34** | 6 | 0.049 | 32.44 | **50.58** | 62.27 | 58.92 | 52.29 |
| x265 tuned · CRF 38 | 6 | 0.031 | 30.51 | 48.61 | 58.63 | 56.28 | 49.12 |
| x265 tuned + AQ · CRF 34 | 6 | 0.053 | 32.62 | 50.43 | 61.84 | 58.19 | 51.77 |
| x265 tuned + restorer · CRF 34 | 6 | 0.049 | 31.30 | 49.10 | 63.35 | 59.02 | 51.91 |
| Neural codec (published ckpt) · q = 0.5 | 6 | 0.215 | 21.58 | 42.08 | 56.61 | 53.50 | 43.28 |
| Neural codec (published ckpt) · q = 1.0 | 6 | 0.153 | 21.53 | 42.44 | 56.88 | 53.85 | 44.23 |
| Neural codec (published ckpt) · q = 2.0 | 6 | 0.121 | 21.41 | 41.02 | 56.70 | 53.61 | 43.07 |

**Reading the table.**

1. **Tracking is nearly free at this geometry.** Two x265 configurations, four CRF levels, 0.031 → 0.118 bpp: HOTA stays inside 48.6 – 50.6 against a raw-video reference of 50.27. The rate varies 4× for about 2 HOTA points.
2. **The two x265 configurations cross near 0.05 bpp.** At 0.050 bpp the tuned configuration is +0.95 HOTA better than the anchor; measured at equal HOTA (49.5), the anchor needs 0.046 bpp and the tuned 0.050. The −10% bpp advantage measured at 576×768 in Section 4.2 does **not** transfer to 1024 width — at this geometry the configuration change is a wash. That is a negative result for Layer 1 as a *general* claim: it is geometry-dependent, and the honest statement is "B-frames and preset brought ~10% at 768, nothing measurable at 1024".
3. **The restorer does not reproduce its 576p gain here.** At 1024 it costs 1.5 HOTA and buys 1.1 Recall, against +3.9 Recall at 576p. The likely reason is the same one that explains point 1: at this resolution the compression damage the restorer was trained to repair is much smaller, so its correction is mostly noise.
4. **The neural row must not be read as a verdict on the codec.** As invoked here it sits at PSNR 21.4–21.6 dB, eight to nine dB below the operating points in its own mid-term table; Section 4.7 documents why (wrong checkpoint for those rows, and a config that does not reproduce them). What the row does show is that *this* checkpoint, run end to end through the same harness, is 8 HOTA points below x265 at three to seven times the bitrate — not that the method is bad, but that publishing a checkpoint without its exact eval config makes the baseline unreproducible.

Compared with Section 4.6's earlier draft, this table is the one to quote: one geometry, one tracker, one metric implementation, n = 6 in every row.

### 4.7 Attempt to pair the neural baseline: what blocked it

The obvious way to turn the comparison from indicative into paired is to run the neural codec through this harness. That was attempted with the authors' published checkpoint (`trncaotrngqu/tadvc-ckpt`, 21 MB) and code dataset, on the same six clips, scored with the same tracker and metric code. The attempt did **not** reproduce the mid-term operating points:

| | bpp | PSNR | HOTA |
|---|---:|---:|---:|
| Published point 2 | 0.087 | 29.5 | 43.3 |
| Published point 4 | 0.185 | 32.8 | 48.2 |
| Re-run, qstep 1.0 (05@1 / 05@301) | 0.124 / 0.258 | 21.6 / 19.7 | 29.3 / 27.7 |

Two causes are identified, both concrete. First, the published checkpoint carries `run_id = run_intra_long`, `lambda_vis = 400`, `iters = 4000`; the mid-term table came from the `run` stage, which trains over a λ grid and evaluates each λ, so the published weights are not necessarily the weights behind those rows. Second, the checkpoint was trained at `image_size = [576, 1024]`; pairing on this harness forces 576×768 for the 05 clips (aspect-preserving), which is out of distribution for the frozen RAFT flow and the gate, and plausibly accounts for several dB on its own.

A paired run is therefore still blocked, and the blocker is now named rather than vague: it needs the exact checkpoints behind the mid-term rows, and it needs both codecs evaluated at the same width — which in turn means re-encoding the x265 rows at 1024 for the 05 clips. Until then, Section 4.6 remains the honest form of the comparison: same clips, same metric, different runs.

The restorer ablation in Section 4.3 is **not** part of this table: it was measured on a five-clip set (05@1, 05@301, 09@1, 09@151, 02@1) and its rows carry n = 5. Mixing the two clip sets inside one table would repeat exactly the error this section is meant to remove.

![Rate–accuracy curves](fig_curves.png)

---

## 5. Negative results

Reported because each one removes a hypothesis from the design space.

| Attempt | Measured outcome | What it rules out |
|---|---|---|
| Two-stream ROI plate | HOTA +0.06 … +0.16, Recall −1.2 at matched bpp | Structural overhead (two bitstreams, two motion sets, two headers) consumes the saving |
| Per-frame QP map (`zones`) | HOTA −0.49 … −3.61 | Per-frame QP cannot express a spatial ROI; forcing absolute QP also overrides CRF's frame adaptation |
| Detection loss in the restorer | HOTA −13.5, Recall −15.0, PSNR −2.4 dB | A detection loss normalised by GT box count is gameable |

The third deserves detail. The first version used a hinge, `relu((L_det − L_det_clean) / L_det_clean)`, which is **identically zero** because the restored frame already scores better than the original — no gradient. The corrected version optimises `L_det / L_det_clean` directly with λ = 0.3. During training the objective improved by 36% (2.80 → 1.93 loss per box against 3.02 on clean frames) while every evaluation metric collapsed: PSNR 29.79 → 27.88 dB, HOTA 43.23 → 30.14, Recall 49.79 → 34.78, and `FP_dist` fell from 64 to 20. The network learned to make the detector fire less, which lowers the box-normalised loss. This is a clean example of optimising a proxy instead of the task, and it is the reason the final configuration keeps the feature loss only.

---

## 6. What the measurements support

| Claim | Status |
|---|---|
| Encoder configuration alone gives −9.5 … −12.7% bpp at equal CRF, PSNR +0.19 dB, HOTA unchanged | Supported (paired, same clips, 4 CRF levels) |
| A decoder-side restorer adds +3.8 Recall and +2.7 AP50 at zero extra bits | Supported: Recall positive on 5/5 clips, PSNR −0.5 dB |
| The restorer adds HOTA | No: +0.56 mean, positive on 2 of 5 clips; the confidence sweep does not create a gain (ΔHOTA +0.55…+0.72 at every threshold) |
| Encoder-side ROI reduces rate at matched tracking quality | Not supported — three implementations, all negative |
| 30–50% bitrate reduction (project target) | Not achieved; best measured is 10%, and it comes from codec settings, not from the task-aware component |

---

## 7. Limitations

1. **No paired comparison against the neural baseline.** Its numbers were produced on six clips from two sequences with a different scoring pipeline. Comparing them with the present ones mixes two effects — clip set and distractor handling — so Section 4.6 compares only the fraction of raw-video accuracy retained, and no bitrate ratio is claimed. A paired run of the neural baseline on these five clips with this harness is the missing experiment.
2. **Small sample.** Five clips, three sequences, two held-out videos. HOTA intervals include zero.
3. **Track-AP50.** AP is computed from tracker output, not from a standalone detector pass.
4. **PSNR is traded away on purpose.** The restorer optimises a task proxy; a small MSE term would recover part of the 0.5 dB at some cost in Recall, and that trade-off was not swept.
5. **Decoder cost not measured.** The restorer adds 0.71 M parameters and a forward pass per frame; latency and energy were not profiled.
6. **One codec build.** `zones` semantics (absolute QP) and the silent `qpfile` failure are properties of `libx265` 4.3 as shipped with the ffmpeg build used; other builds may differ.

---

## 8. Conclusion

Under one protocol, on MOT17 at 576p with a frozen YOLOv8s + ByteTrack, the reliable gain is not where the project initially looked. Region-of-interest coding at the encoder — the intuitive answer — does not pay for itself in three different implementations: the structural cost of telling the decoder where the objects are, or of splitting the stream, consumes the bits saved on background. What does pay is (i) choosing encoder settings that are simply better per bit, and (ii) putting the task-aware component after the decoder, where it costs nothing in rate.

The practical recipe that follows is small: `preset=medium`, GOP 8 with B-frames, `aq-mode=3`, and a 0.71 M-parameter restorer trained with a frozen-detector feature loss, with the confidence threshold calibrated per stream. That combination gives −10% bpp at equal CRF and +3.9 Recall / +2.7 AP50 at zero additional bits, at the cost of 0.5 dB PSNR.

The honest open question is whether the neural baseline can beat this recipe once both are measured on the same clips with the same scoring. Until that run exists, the correct statement is that the decoder-side component is worth keeping and the encoder-side ROI is not.

---

## Appendix A — Reproducibility

```
tad_hybrid_mot17.ipynb          measurement harness (17 cells, resumable CSV)
colab/pipeline_v3b.py           self-contained runner: downloads MOT17, installs deps, runs all cells
reports/compare-3-rounds.md     comparison across three rounds of the pipeline
kaggle_out/colab4/results.csv   every measured point (11 methods x 5 clips)
kaggle_out/colab4/table_main.csv
```

Running it: open the notebook on Kaggle (dataset `ahmedsamir1598/mot17challenge`, GPU T4, internet on), or run `colab run --gpu T4 pipeline_v3b.py`. Every experiment writes `results.csv` after each clip and resumes from it, so a pre-empted session loses at most one clip.

Metric definitions used throughout: MOTA/IDF1 from `motmetrics` with distractor suppression; HOTA implemented locally (19 α thresholds, global alignment); Recall = TP / (TP + FN); `FP_dist` = tracker boxes suppressed as distractor overlaps; `PSNR_in`/`PSNR_out` computed over ground-truth box masks.

## Appendix B — Full table

See `kaggle_out/colab4/table_main.csv` for all 11 methods × 16 operating points, including the negative-result rows (`roi-plate`, `roi-zone`, `+resD`, `+resD2`) that are summarised in Section 5.
