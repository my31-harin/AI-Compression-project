# Cross-check: is the learned-codec vs x265 vs raw comparison fair and correctly measured?

Independent protocol audit of `/home/noble-tran/xuanthao/AI-Compression-project`.
Reference protocol: slide 7 of `Mai Nguyen Xuan Thao - Mid Presentation.pdf` (MOT17 train 02/04/10/11/13, eval 09/05, x265 CRF 28–44 GOP 8 low-latency, frozen YOLOv8s+ByteTrack, bpp/kbps/PSNR/MS-SSIM/MOTA/IDF1/HOTA/FP/FN/IDsw). No repo file was modified.

---

## Verdict

**The image-quality axis is close to fair; the rate axis and the tracking axis are not.** The code, x265 and raw paths do consume byte-identical input frames at identical resolution and frame order (`run.py:442` writes `clips/<label>/000001.png`…, `run.py:447` tracks it raw, `run.py:467` feeds the very same `clip_dir` to `x265_sweep`, `run.py:460` re-slices the codec decode onto the same indices; the PNG written by `prepare_frames` is RGB24 and both PIL and ffmpeg read it unmodified), and the ground truth is scaled and sliced correctly — I reproduced the smoke run's MOTA denominator exactly (`160` scored boxes in frames 1–24, `runs/.../MOT17-09-FRCNN/gt/gt.txt`). But three structural problems survive that.

1. **The `bpp` column mixes two different physical quantities and, for TA-DVC, two different sets of frames.** TA-DVC's rate is an ideal Laplace cross-entropy with no coder (`codec.py:156-177`, `entropy.py:43-57`) measured over the **full sequence** (525 or 837 frames, `run.py:455-457`), while its PSNR/MOTA/HOTA are measured on the **clip** (24–250 frames); x265's rate and quality both come from the clip (`baselines.py:97`). A 3 % optimistic rate estimate moves BD-rate by **2.84 pp** and an 8 % rate/content mismatch by **6.80 pp** — both larger than most effects the study reports.
2. **HOTA and MOTA are computed on different prediction sets.** `evaluate_mot` removes predictions that answer ignore regions (`tracker.py:244-256`); `hota` does not (`tracker.py:279-334`). Measured on the real gt: the same prediction file scores **MOTA 100.00 and HOTA 68.50 — a 31.50 point gap** produced purely by that omission. In the eval clip 181 of 341 gt rows (53 %) are ignore rows, so this is not a corner case.
3. **The tracking differences reported in the deck are inside the noise it already declares.** With n = 6 clips and σ = 6–12 points (deck slide 9), the 95 % CI on a difference of two clip-means is **±8.9 to ±17.8 points**. The deck reports and interprets differences of 0.7–3.5 points, and its own table has compressed video beating raw video (x265 CRF 28 MOTA 43.6 vs raw 41.1), which is impossible as a real effect and identifies the column as cold-start tracker noise.

Net: the PSNR-vs-bpp curve can be salvaged with the fixes in §"Three fixes". The MOTA/IDF1/HOTA columns as currently produced cannot support any claim about the codec, in either direction.

Also worth stating plainly: **x265 runs `-preset veryfast` with no x265 parameter pinning at all** (`baselines.py:88-90`), so the anchor is a deliberately cheap encoder whose efficiency depends on whatever libx265 the Kaggle image ships, and it is additionally docked the 4:2:0 chroma penalty that the RGB-domain learned codec never pays. The two handicaps together are plausibly the majority of any claimed gain.

---

## Headline numbers used in this report

| quantity | value | how obtained |
|---|---|---|
| 4:2:0 round-trip PSNR ceiling at 1024×576, real MOT17-09 frames | **45.27 dB** (box/box), 49.15 dB (box/bilinear), 44.85 dB (BT.709) | `/tmp/xa` RGB→YUV420→RGB on the 19 real clip PNGs |
| same, 4:4:4 round trip (matrix+range only) | 87.42 dB (601) / 121.31 dB (709) | same script — proves the colour matrix cancels |
| x265 PSNR docked by that ceiling at the deck's operating points | 0.13 dB @ 27.0 dB, 0.27 dB @ 33.1 dB, **0.39 dB @ 35.0 dB** | `10⁻ᴾ + 10⁻⁴⁵·²⁷` in MSE domain |
| …converted to rate with the deck's own x265 slope (9.15 dB/decade, 0.121→0.075 bpp for 35.0→33.1 dB) | **+3.1 % / +7.0 % / +10.3 % rate** | `10^(Δ/9.15)−1` |
| MOTA vs HOTA on the same prediction file (ignore regions) | **100.00 vs 68.50 → 31.50 point gap** | `/tmp/xa/hota_gap.py` case A |
| local `hota()` vs official TrackEval HOTA | **≤ 0.61 points** (good 0.00, mid 0.61, bad 0.38) | `/tmp/xa/hota_gap.py` case B |
| gt rows, frames 1–24 of MOT17-09 | 341 total = **160 scored + 181 ignore** | `runs/kaggle/tadvc-prep/labels/.../gt/gt.txt` |
| MOTA back-solve of the smoke artefact | `(85+51+2)/(1−0.1375) = 160.0` exactly | `smoke.json` + gt |
| gt scale factors | 1024/1920 = 576/1080 = **0.53333** (uniform) | computed |
| MOT17-05 resample | 640×480 → 1024×576, **sx = 1.600, sy = 1.200, anisotropy 1.333** | seqinfo.ini + `data_mot.py:95` |
| median pedestrian area fed to the tracker | 09: 32 775 → **9 323 px**; 05: 12 474 → **23 950 px** (2.57× apart) | gt statistics |
| eval frames actually run | **1 276**, not 1 500 (85.1 %) | clip clamp arithmetic |
| clip-mean 95 % CI for a difference, n=6 | ±8.9 (σ=6) … ±17.8 (σ=12) | t(0.975,5)=2.571 |
| BD-rate sensitivity | ±0.1 dB on one point → 0.19–0.91 pp; +3 % rate → 2.84 pp; +8 % rate → 6.80 pp | `/tmp/xa/num.py` |

---

## Findings

### F1 — TA-DVC's `bpp` and its PSNR are measured on different frames. **severity: high**

**Evidence.** `run.py:455-457` encodes the *whole* sequence once per (sequence, qstep) with `max_frames=None` (525 frames for 09, 837 for 05) and `run.py:464-465` writes `"bpp": point["bpp"]` into the row, then `**q_metrics` overwrites only `psnr`/`msssim` with the *clip* value from `quality(clip_dir, clip_pred)`. x265's row (`run.py:480-481`) takes `row.bpp` from `baselines.py:97`, i.e. the same 24–250 frames that produced its PSNR. So the two methods' RD points are (rate over content A, quality over content B) vs (rate and quality over content B).
`_aggregate` (`run.py:396-400`) then averages those mismatched pairs and `bd_rate` integrates them.

**Why it matters.** The clip is a fixed 250-frame window; the sequence average includes the other 2–3× as many frames. The direction of the bias is not fixed but it is not small: a ±8 % content-rate difference moves BD-rate by **6.80 pp** (`/tmp/xa/num.py`), and it is a pure artefact — no codec property is being measured.

**Fix.** Encode only the clip, or re-encode the clip and report its own rate. Concretely, in `stage_run` replace the full-sequence `evaluate_sequence(..., max_frames=None)` with a per-clip encode (`prepare_frames` → `copy_clip` → `evaluate_sequence` on the clip) and keep `point["bpp"]` from *that* run. If a full-sequence encode must be kept for speed, report `point["frames"]` alongside and add `assert point["frames"] == spec["n"]` so the mismatch can never silently reappear.

---

### F2 — `bpp` is an ideal-entropy lower bound for TA-DVC and a muxed file size for x265, in one unlabelled column. **severity: high**

**Evidence.** `entropy.py:3-5` and `entropy.py:43-57`: rate is `−log2 p` under a discretized Laplace, summed over latents, with no arithmetic coder, no header, no rounding of the bitstream. `codec.py:156-177` accumulates those floats. `baselines.py:93-97` uses `out_path.stat().st_size` — the whole MP4, including `ftyp`/`moov`/`stsz`/`stss` table overhead.
Deck slide 9 presents a single `bpp` column for both, with no note. The disclosure does exist, but only in `scripts/collect_results.py:162-164` ("`bpp` for TA-DVC is an entropy-model estimate (no arithmetic coder), x265 `bpp` is measured bytes"), i.e. in the regenerated markdown, not in the artefact anyone will read.

**Magnitude.** Container overhead: ≈1 KB over 24 frames of 1024×576 is `8000/(24·1024·576)` = **5.6e-4 bpp**, i.e. 0.3–1.1 % of the operating rates (0.018–0.239 bpp) — real but small. The entropy-model side is the larger term: an ideal code length is a lower bound, and a real coder (context modelling, finite-precision CDF, per-latent adaptation) typically costs 2–5 % more. Net bias is therefore **in TA-DVC's favour by roughly 1.5–6 % on the rate axis**, which at the deck's own slope is worth 1.5–6 pp of BD-rate.

**Fix.** Two columns, never one: `bpp_est` (entropy model) and `bpp_meas` (bytes on disk). For x265 report the elementary-stream size, not the MP4: `ffprobe -show_packets` and sum `size`, or `-f hevc` to a raw ES. Add a `bpp_theoretical` note to the deck table. If a single comparable number is needed, report the *coded* size of TA-DVC — which requires actually writing bits; until then do not put TA-DVC's estimate in the same column as a measured size.

---

### F3 — `hota()` has no ignore-region handling, so HOTA and MOTA in the same table describe different predictions. **severity: high**

**Evidence.** `evaluate_mot` calls `_ignore_boxes` and deletes predictions matching a distractor/`mark==0` row above IoU 0.5 (`tracker.py:244-256`). `hota` reads the same prediction file with `read_mot_txt(pred_txt, class_ids=None, conf_keep=0.0)` (`tracker.py:292`) and never calls `_ignore_boxes`. `tests/test_mot_eval.py:90` asserts this behaviour for `evaluate_mot` only — there is no test for `hota`.

**Measured, on the real gt and clip length used by the smoke run.** Predictions = every scored pedestrian box plus a detection on every one of the 181 ignore boxes in frames 1–24:
```
MOTA (drop_ignore=True) = 100.00
HOTA (no ignore filter)  = 68.50     gap = 31.50 points
```
(`/tmp/xa/hota_gap.py`, case A; sanity check: perfect-only predictions give 100.00 / 100.00 for both.)

**Why it matters.** 181 of 341 gt rows (53 %) in that clip are ignore regions, and YOLOv8s *does* fire inside them — the ignore filter exists precisely because of that. The bias is not uniform across methods: the noisier the reconstruction, the more spurious detections land on ignore regions, so HOTA is penalised hardest exactly where MOTA is protected. The deck's HOTA and MOTA columns therefore cannot be read together, and the HOTA column systematically favours the cleaner input.

**Fix.** Give `hota()` the same `drop_ignore` preprocessing as `evaluate_mot()` (lift `tracker.py:244-256` into a shared helper), add the assertion from `tests/test_mot_eval.py:90` for HOTA, and re-run. Expect the HOTA column to move up by O(1–30) points, non-uniformly across methods.

---

### F4 — The reported MOTA/IDF1/HOTA differences are far inside the study's own uncertainty. **severity: high**

**Evidence.** Deck slide 9: "Standard deviation across clips is about ±6–12 points for MOTA and HOTA", n = 6 clips. `t(0.975, 5) = 2.571` ⇒ 95 % CI on one clip-mean is ±6.3 (σ=6) to ±12.6 (σ=12); on a *difference* of two such means, ±8.9 to ±17.8. The differences the deck interprets:
* raw 41.1 MOTA vs x265 CRF 28 **43.6** → 2.5 points, *wrong sign for the claim that compression costs tracking*;
* codec point 1 39.8 vs baseline point 2 39.1 → 0.7 points;
* HOTA raw 49.6 vs x265 CRF 28 49.6 → 0.0 points.

Non-monotonicity in the same table confirms it: x265 CRF 32 MOTA 44.2 > CRF 28 43.6, while CRF 44 falls to 34.7. A monotone rate→quality ladder cannot produce a non-monotone task curve unless the task metric is noise-dominated.

**Additional cause, quantified.** `run_tracker` cold-starts ByteTrack on frame 1 of every clip (`tracker.py:159-169`) and drops every detection for which `boxes.id is None`, i.e. every unconfirmed track. On a 24-frame clip that is a large fraction of the clip; on a 250-frame clip it is amortised. The smoke artefact shows the size of the effect: **85 FP and 51 FN against 160 gt boxes in 24 frames** (MOTA 13.75). Reporting a per-clip MOTA over windows of 24–250 frames therefore mixes a warm-up transient into the method comparison, and the warm-up depends on detection quality, so it is not a constant offset that cancels.

**Fix.** (a) Evaluate tracking on the *whole* 525/837-frame sequence per qstep/CRF, not on clips — this is what the deck's protocol claims anyway. (b) Report a paired difference per clip with its own CI, not two marginal means. (c) Discard the first 30 frames of every clip (ByteTrack `track_buffer`) before accumulating. (d) If n must stay at 6, report `mean ± CI` and stop quoting single-clip differences.

---

### F5 — Two of six eval clips are silently truncated, and the four clips from MOT17-05 are upsampled with 1.33× aspect distortion. **severity: high**

**Evidence.** `run.py:435-440` clamps `n` when the clip overruns the sequence and skips only below 10 frames. `seqinfo.ini` (verified in `runs/kaggle/tadvc-prep/labels/MOT17/train/*/seqinfo.ini`):

| clip | seqLen | requested | actual |
|---|---|---|---|
| 09@1 | 525 | 250 | 250 |
| 09@251 | 525 | 250 | 250 |
| 05@1 | 837 | 250 | 250 |
| 05@300 | 837 | 250 | 250 |
| **05@600** | 837 | 250 | **238** |
| **05@800** | 837 | 250 | **38** |

Total **1 276 frames, not 1 500 (85.1 %)**; clip 05@800 is 38 frames = 15 % of a nominal clip, yet it carries 1/6 = 16.7 % of the weight in `_aggregate` (`run.py:375-402`) while contributing 3.0 % of the frames. The 38-frame clip also has the worst cold-start penalty from F4.

**Second, larger problem with the same sequence.** MOT17-05 is 640×480; `prepare_frames` resizes to 1024×576 (`run.py:138`), so **sx = 1.600, sy = 1.200 — a 1.333× anisotropic stretch** because `data_mot.py:95` derives `scale_x` and `scale_y` independently. Verified effect on the gt:
* 05: median box 66×189 → **105.6×226.8** px, median aspect 0.349 → **0.466** (+33.6 %); median area 12 474 → **23 950** px.
* 09: median box 115×285 → **61.3×152.0** px, aspect unchanged, median area 32 775 → **9 323** px.

So a single "576p" pipeline feeds the frozen detector pedestrians whose median area differs by **2.57×** between the two sequences, and 4 of 6 clips (60.8 % of frames) come from the *upsampled* one. The detector was trained on undistorted humans; `imgsz=640` then rescales them again. Any MOTA/HOTA difference between sequences is confounded with object-scale distortion, and the clip-mean is dominated by the distorted sequence.

**Fix.** Cap `spec["n"]` at `seqLen - start + 1` in the config itself — for 05 (837 frames) use `05@1, 05@300, 05@588, n=250` and drop the 38-frame clip — or better, use two non-overlapping 400-frame windows. Either upscale 05 isotropically (`resize` with a single scale plus a pad/crop) or exclude 05 from the 576p comparison and report it separately at native 640×480. Report frames-per-clip next to every clip-mean.

---

### F6 — `kbps` is 2.143× too high for 60.8 % of the eval frames. **severity: medium**

**Evidence.** `baselines.py:98`: `kbps = n_bytes*8/1000/(n_frames/fps)` with `fps` defaulting to 30 and passed through `x265_sweep`/`encode_x265` unchanged (`baselines.py:171-180`). MOT17-05 is **14 fps** (`seqinfo.ini: frameRate=14`). So every 05 clip reports `30/14 = 2.143×` the true kbps. Since 05 is 60.8 % of the eval frames, the aggregate kbps column is roughly 1.7× too high.
`bpp` is unaffected (per-pixel, fps-free) — so the RD *curve* is safe; only the kbps column, which the deck also reports as a metric (slide 7 expects "bpp/kbps"), is wrong. `-framerate 30` on the encoder input (`baselines.py:87`) does not change CRF-mode bits materially.

**Fix.** Read `frameRate` from `seqinfo.ini` and thread it into `x265_sweep`; use it for `kbps` and for `-framerate`. Assert `fps == seqinfo.frameRate`.

---

### F7 — `configs/kaggle/mot20.json` is self-contradictory and aborts at the first assert. **severity: medium**

**Evidence.** Config: `"train_seqs": ["02","03","05"]`, `"eval_clips"` = 02@1, 02@400, 05@1, 05@400. `run.py:424-426` computes `eval_seqs & set(train_seqs)` = `{"02","05"}` and raises. The guard is correct and does its job — but the shipped MOT20 config can never produce a number, and the deck's "MOT20" claim has no runnable configuration behind it.
Also note `prep.json` shows `"MOT20": "unavailable: MOT20 not mounted under /kaggle/input"`, so no MOT20 data has ever been staged.

**Fix.** Eval on MOT20 sequences that are not trained on (07, 08 for a 02/03/05 split), or train on 03 only. Add a config-schema test that runs the overlap assertion over every file in `configs/kaggle/`.

---

### F8 — `std()` fabricates a zero when n < 2, and `±` is only defined for three keys. **severity: medium**

**Evidence.** `run.py:389-394`: `if len(vals) < 2: return 0.0`. A bucket with a single surviving clip (guaranteed by the `n < 10` skip at `run.py:438-440`, and by any config with fewer clips) would print `±0.00` — indistinguishable from "measured zero variance". `run.py:399` computes std only for `mota`, `hota`, `psnr`; `bpp`, `msssim`, `idf1`, `fp`, `fn`, `idsw` get a point estimate with no dispersion, and `scripts/collect_results.py:61-73` prints `±` only for MOTA/HOTA.
The std *is* over clips with ddof=1 (n = 6 here), and the comment at `collect_results.py:162-163` correctly says "across clips, not frames" — so the mechanism is honest, but 0.0-for-absent is a silent lie and it will fire as soon as a clip is dropped.

**Fix.** Return `nan` (and print `–`) when `len(vals) < 2`; emit `_std` for every numeric key; add `n` to every printed row (it is already in `clips`, so print it).

---

### F9 — BD-rate: the guard rails are real, but n=4 with a degree-3 fit is an interpolating polynomial and the guard degrades to a missing number. **severity: medium**

**Evidence and what is *fine*.** `metrics._curve` (`metrics.py:140-151`) enforces ≥ 4 points, finite values and strictly increasing rate; `_overlap` (`metrics.py:154-158`) raises on non-overlapping ranges; `bd_rate` also rejects constant curves (`metrics.py:171-172`). `stage_run` requires `len(points) >= 4` and skips `x265`/`raw` (`run.py:488-489`). So the kernel **does** guard against non-overlapping curves — better than most published scripts.
**What is not fine.** `np.polyfit(..., 3)` (`metrics.py:174-175`) with exactly 4 points has 4 free parameters ⇒ residual identically 0 ⇒ the "fit" is an exact interpolating cubic with no smoothing, evaluated over the overlap. And when the guard fires, `run.py:499-501` catches it into `bd["error"]` and the run *continues silently* — the deck's "BD-rate valid" claim then rests on an absent number.
**Measured sensitivity** (`/tmp/xa/num.py`, plausible 4-point codec grid vs the 5-point x265 grid):
```
deg3 (n=4, exactly determined)   -8.18 pct
deg2                             -8.41 pct
deg1                             -7.67 pct
PCHIP (current standard)         -8.27 pct
one point +0.10 dB  -> delta +0.19 .. +0.91 pp
+3 pct rate error   -> delta +2.84 pp
+8 pct rate error   -> delta -6.80 pp
```
So the *fit order* is a ≤0.74 pp effect (deg3 is within 0.09 pp of PCHIP) — not the problem. The problem is that ±0.1 dB of tracking-to-PSNR jitter is already worth 0.19–0.91 pp, and the rate-axis errors from F1/F2 are worth 2.8–6.8 pp, i.e. **the BD-rate is currently limited by rate accounting, not by codec quality**. The deck's codec points span 0.204–0.239 bpp (17 % rate spread) against x265's 0.018–0.121 (570 %): a 17 %-wide rate window with 4 points and a cubic is a single-point comparison dressed as a curve.

**Fix.** Require ≥ 5 points for the codec (add a 5th qstep), switch to PCHIP (`scipy.interpolate.PchipInterpolator`, already a dependency via `scipy`), raise the overlap requirement from "overlaps" to "overlaps by ≥ 20 % of each curve's metric span", and make a BD-rate failure exit non-zero instead of landing in `bd["error"]`.

---

### F10 — Nothing in the pipeline would catch a degenerate entropy model that reports an absurdly small `bpp`. **severity: medium**

**Evidence.** The only rate assertion is `assert metrics["bpp"] > 0` (`run.py:291`). The smoke artefact shows the two ends of the same pipeline disagreeing by **113×**: `train.rate_bpp = 0.2333` vs `codec.bpp = 0.002057` for the same model. That is a 20-iteration smoke and both numbers are junk in isolation — but it demonstrates that a near-collapsed entropy model produces a tiny `bpp` (large learned scale ⇒ probability ≈ 1 ⇒ ≈0 bits) while still passing every assertion, and the reconstruction can be arbitrarily bad. A model that reports 0.002 bpp at 8.87 dB PSNR would place a spectacular, entirely fictitious BD-rate point.
A second smell in the same file: `i_bpp == res_bpp == 0.0012036575418379572` to 16 significant digits (intra total over 1 frame equals the *mean* residual bits over 7 inter frames) — arithmetically it is consistent (`0.0012037 + 7·0.00097468 + 7·0.0012037 = 8·0.0020565`), which means every inter frame emits byte-identical residual rate. Plausible only if the entropy scale is saturated to a constant, which is the degenerate case above. Worth one line of instrumenting before any numbers are quoted.

**Fix.** Add `assert 0.01 < row["bpp"] < 8.0` and `assert row["res_bpp"] > 0` on every evaluated point, plus a `psnr` floor. Better: instrument once on a real checkpoint and print `log_scale.min()/max()` — if the scale is saturated, the rate is not a rate.

---

### F11 — `persist=True` is a latent cross-method tracker-leak, currently harmless only by accident. **severity: low**

**Evidence.** `tracker.py:156` constructs a fresh `YOLO(weights)` on every `run_tracker` call, and `persist=True` (`tracker.py:162`) reuses `self.predictor.trackers` — which is per-`YOLO`-instance. So today each method gets a cold ByteTrack, which is what the protocol wants. But the moment anyone caches the model (the obvious speed optimisation, since `run_tracker` is called ~10×/clip), `persist=True` will carry track IDs from the raw pass into the codec pass and every IDSW/IDF1/HOTA number becomes method-dependent in the wrong direction. `frame_index` (`tracker.py:158-171`) is also incremented per yielded result with **no assertion that the count equals the number of PNGs** — if ultralytics ever skips or reorders a frame, every row after it is attributed to the wrong frame, silently.
Confirmed non-issues: frame naming is 6-digit zero-padded by `copy_clip` (`run.py:155-157`), `_input_args` detects the numbered case and emits `%06d` (`baselines.py:63-69`), and ultralytics' lexicographic sort of 6-digit names equals numeric order — identical for all three methods. Detector settings come from one dict (`CFG["tracker"]`, `run.py:187-194`), identical for every method.

**Fix.** `persist=False`; `assert frame_index == len(sorted(Path(frames_dir).glob("*.png")))` after the loop.

---

### F12 — `decode_frames(image_size=...)` applies a no-op swscale pass, and neither side tags colour. **severity: low**

**Evidence.** `baselines.py:108` appends `-vf scale=1024:576` to a stream that is already 1024×576, forcing a swscale instance for no benefit. Neither `encode_x265` nor `decode_frames` sets `-colorspace`/`-color_primaries`/`-color_range`, so ffmpeg's untagged-input heuristic decides the RGB↔YUV matrix on each side independently.
Measured: the matrix/range convention **does cancel** — a 4:4:4 round trip on the real frames gives 87.42 dB (BT.601 coefficients) and 121.31 dB (BT.709), i.e. loss below 1e-4 of full scale. The residual is purely chroma subsampling (F13).

**Fix.** Drop the `scale` when the size already matches; pin `-colorspace bt709` on encode and `-colorspace bt709` on decode so a libavcodec version bump cannot flip the heuristic at 576p.

---

### F13 — The 4:2:0 anchor penalises x265 by up to 10 % of rate; the RGB-domain codec never pays it. **severity: medium**

**Evidence.** `baselines.py:80,90` hardwire `-pix_fmt yuv420p`; `decode_frames` returns `rgb24` (`baselines.py:116`). The learned codec is 4:4:4 in RGB (`codec.py`, `experiment.py:169-178`) — no chroma subsampling anywhere in its pipeline. So x265's decoded output is compared against the source after passing through a chroma-subsampling bottleneck that the codec never sees.
**Measured on the 19 real clip frames** (1024×576, RGB→YUV420→RGB):
```
4:2:0 box/box     mean 45.27 dB   (min 45.21, max 45.35)
4:2:0 box/bilinear mean 49.15 dB
4:2:0 BT.709       mean 44.85 dB
4:4:4 round trip   mean 87.42 / 121.31 dB
```
That is a hard wall on x265's measurable PSNR. Mapped onto the deck's own operating points, using the deck's own x265 slope (9.15 dB/decade between its CRF 28 and CRF 32 rows):
```
x265 measured PSNR   PSNR docked   rate penalty to recover
27.0 dB              0.13 dB        +3.1 pct
33.1 dB              0.27 dB        +7.0 pct
35.0 dB              0.39 dB       +10.3 pct
```
So **3–10 % of BD-rate, on a claimed 30–50 % gain**, is format, not coding.

**Fix.** Report a second x265 arm at `-pix_fmt yuv444p` (identical encoder, no subsampling). The gap between the 4:2:0 and 4:4:4 arms *is* the format penalty; quote the codec's gain against the 4:4:4 arm and note the realistic 4:2:0 number separately. This costs one extra encode per CRF and settles the question completely.

---

### F14 — The x265 anchor is under-specified and deliberately cheap. **severity: medium**

**Evidence.** `baselines.py:88-90`: `-preset veryfast -crf N -g 8 -keyint_min 8 -sc_threshold 0 -bf 0 -pix_fmt yuv420p -x265-params log-level=error:info=0`. No `-tune`, no `aq-mode`, `sao`, `deblock`, `psy-rd`, `rd`, `subme`, `ref`, `me`, `merange` pinning. x265's `veryfast` implies roughly `rd=2, subme=2, ref=1` — a deliberately weak search. Typical `veryfast`→`medium` gap at equal CRF is 5–15 % rate. Combined with F13's 3–10 %, the anchor carries a **~10–25 % structural handicap** before any coding-efficiency claim is made, and the deck's slide 7 protocol says only "x265 CRF 28–44 GOP 8 low-latency" — no preset — so a reader will assume a standard configuration.
"GOP 8 low-latency" **is** achieved: `-g 8` sets `keyframeMax = 8`, `-keyint_min 8` sets `keyframeMin = 8`, so the I/P cadence is exactly 8 frames regardless of scene cuts, and `-bf 0` eliminates reordering (so "b-pyramid" is moot — there are no B frames to pyramid). `-sc_threshold 0` is most likely a no-op (ffmpeg's libx265 wrapper does not reliably forward `scenechange_threshold`), which is harmless here precisely because `keyintMin == keyintMax`.
No VBV/HRD is configured, which is correct for an RD curve (CRF is a quality target; a VBV would make bitrate resolution-dependent and break the comparison). CRF itself is resolution-independent, so at a single 576p target there is nothing to scale — but note that these CRF numbers are *not* transferable to the deck's implied native 1080p.

**Fix.** Pin the preset in the protocol text and pin the encoder: `-preset medium` (or state `veryfast` explicitly in the deck) plus `-x265-params log-level=error:info=0:aq-mode=2:psy-rd=2.0:rdoq=2`, and record `x265 --version` in the run artefacts. If runtime forbids `medium`, say "x265 veryfast" on the slide — an honest cheap anchor is defensible, an unnamed one is not.

---

### F15 — `raw video` is not a baseline on the rate axis, and its row is the giveaway that the task column is noise. **severity: low (diagnostic)**

**Evidence.** `run.py:448-449` writes `bpp=nan, psnr=inf, msssim=1.0` for raw. `_aggregate` filters nan out of the bpp mean (`run.py:386`) and `plot_curves` drops non-finite bpp (`run.py:520`), so raw never enters a curve or a BD-rate — correct. But `summary.csv` (`run.py:505-507`) serialises `inf`/`nan` verbatim.
The substantive point: the deck's raw row is MOTA 41.1 / IDF1 62.6 / HOTA 49.6, and x265 CRF 28 is **43.6 / 63.9 / 49.6** — compressed video scoring *better* than the uncompressed source. A lossy codec cannot improve tracking; this row is the clearest single piece of evidence that the tracking column is dominated by tracker warm-up and clip sampling, not by codec quality (see F4).

**Fix.** Report raw only as an un-rateable reference row, blank the numeric cells rather than `inf`/`nan`, and treat "x265 > raw" as a self-test that must fail the run.

---

## Three fixes, ranked by credibility gained per unit of work

1. **Build the tracking evaluation on whole sequences with a warm-up discard, and give `hota()` the same ignore-region preprocessing as `evaluate_mot()` (F3 + F4).** This is the single change that makes the task column mean anything: it removes the 31.50-point HOTA/MOTA inconsistency, removes the cold-start transient that currently lets compressed video beat raw video, and raises n from 6 short clips to 2 full sequences so the ±8.9–17.8 point CI collapses. Cost: one preprocessing refactor plus moving the tracker calls out of the clip loop. Without this, no MOTA/IDF1/HOTA claim in the deck survives review.
2. **Measure TA-DVC's rate on the same frames as its quality, and report `bpp_est` and `bpp_meas` as separate columns (F1 + F2).** Currently a codec point is (rate over 525–837 frames, PSNR/MOTA over 24–250) and the rate is an ideal lower bound while the anchor's is a muxed file size. The measured cost of getting this wrong is 6.80 pp of BD-rate for the frame mismatch and 1.5–6 % for estimate-vs-measured — comparable to the entire effect being reported. Cost: change one `max_frames=None`, add one column, strip the MP4 header with `-f hevc`.
3. **Add an x265 `yuv444p` control arm and pin the encoder (F13 + F14).** One extra encode per CRF converts an unquantified format handicap (measured here at 3–10 % of rate) plus an unpinned preset (5–15 %) from an objection into a number. Either the codec's gain survives against `yuv444p -preset medium`, in which case the result is real and much stronger, or it does not, in which case the deck's 8–25× and 27.6–32.8 dB claims need rewriting before they are presented.

F5 (clip clamping + 05's 1.333× anisotropic upscale, with median object area differing 2.57× between the two eval sequences) is the next one to fix — it is cheap, it removes a 285-frame claim/reality gap, and it is the most likely explanation for any sequence-level asymmetry in the tracking numbers.

---

## Commands run

All read-only; scripts written to `/tmp/xa/`, no repo file touched except this report.

```bash
# structure / configs
find . -path ./.venv -prune -o -name '*.py' -print
for f in configs/kaggle/*.json; do cat "$f"; done
cat runs/kaggle/tadvc-smoke-cpu/smoke_cpu/smoke.json
cat runs/kaggle/tadvc-prep/prep/prep.json

# sequence metadata (resolution + fps), all 7 MOT17 train sequences
python3 -c "...glob seqinfo.ini..."   # -> 02/04/09/10/11 1920x1080, 05 640x480@14fps, 13 1920x1080@25fps
cat runs/kaggle/tadvc-prep/labels/MOT17/train/MOT17-09-FRCNN/seqinfo.ini

# gt verification on the real files
.venv/bin/python  # scale_mot_txt(1024/1920, 576/1080) + slice_gt(1,24) + class/mark filter
#   -> 341 rows in frames 1..24 = 160 scored + 181 ignore; sx=sy=0.53333; 0 boxes dropped by the 2px rule
#   -> (85+51+2)/(1-0.1375) = 160.0 exactly: the smoke MOTA denominator is reproduced
#   -> ignore rows: class 8 x72, 9 x48, 12 x48, 7 x13, all mark==0

# 4:2:0 vs 4:4:4 round-trip PSNR on the 19 real clip PNGs
.venv/bin/python  # /tmp/xa -> 45.27 / 49.15 / 44.85 dB (420), 87.42 / 121.31 dB (444)

# HOTA: ignore-region asymmetry + gap to the official TrackEval implementation
.venv/bin/python /tmp/xa/hota_gap.py
#   case A: MOTA 100.00 vs HOTA 68.50 on the same file (gap 31.50)
#   case B: local vs TrackEval HOTA deltas -0.00 / -0.61 / -0.38

# BD-rate sensitivity + clip geometry + CI
.venv/bin/python /tmp/xa/num.py   # deg1/2/3/PCHIP spread; +-0.1 dB -> 0.19..0.91 pp; +3% rate -> 2.84 pp
.venv/bin/python /tmp/xa/geo.py   # 1276 vs 1500 frames; anisotropy 1.333; area 9323 vs 23950 px; CI table

# official TrackEval source, for the HOTA comparison
curl -sSL https://raw.githubusercontent.com/JonathonLuiten/TrackEval/master/trackeval/metrics/hota.py
```

Not executed (unavailable by design in this environment, reasoned from source instead): `ffmpeg`/`libx265` encodes, `ultralytics` tracker runs.

Artefact caveat: the task points at `runs/kaggle/tadvc-smoke-cpu/smoke_cpu/source/` for the real frames and scaled gt. **That directory does not exist in this checkout** — `smoke_cpu/` contains only `smoke.json` and `smoke/clip/`, and `clip/` holds **19 of the 24** frames (`000001.png`…`000019.png`, all 1024×576 RGB). All frame-level measurements above therefore use those 19 real frames, and the scaled gt was regenerated from `runs/kaggle/tadvc-prep/labels/MOT17/train/MOT17-09-FRCNN/gt/gt.txt` with the repo's own `scale_mot_txt`, which reproduces the kernel's arithmetic exactly (row 1: `260,450,102,262 → 138.67,240.00,54.40,139.73`). The smoke run's own 24-frame numbers cannot be reproduced from the shipped artefacts; only the gt-side denominator (160) can, and it does.
