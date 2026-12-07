# Cross-check audit — TA-DVC v2 code vs. the mid-project presentation

Auditor: independent (did not write this code). Date of audit: 2026-12-04.
Target: `/home/noble-tran/xuanthao/AI-Compression-project` (working tree, not HEAD).
Reference for intent: `Mai Nguyen Xuan Thao - Mid Presentation.pdf` (slides 5–14).
Method: full read of `src/tadvc/{entropy,motion,gate,codec,losses,experiment,tracker,metrics,baselines}.py`,
`kernels/tadvc/run.py`, `configs/kaggle/*.json`, `tests/*`; plus runnable probes in `/tmp` against
`.venv/bin/python` (CPU torch 2.x, motmetrics 1.4.0, scipy 1.18.1; **no torchvision, no ultralytics, no
ffmpeg**). Nothing in the repo was modified.

---

## Verdict

The design in `src/` is a coherent and in several places genuinely careful implementation of the
*architecture slide* — GOP=8 with an intra first frame, a decoder-derivable gate, a scale hyperprior whose
`sigma` is multiplied by that gate so that bits really do fall, a discretized-Laplace rate that is a proper
bin mass, frozen-flag discipline on both RAFT and YOLO, and a task loss that distils features from the
original frame into the reconstruction. It is also honest about the one thing that matters most for the
write-up: `entropy.py:3-5`, `codec.py:4-5`, `docs/method.md:7,21` and `README.md:5` all state plainly that
the reported `bpp` is a likelihood proxy, not a bitstream. **But the measurement half of the repo does not
work, and the slide's central methodological claim is algebraically impossible as coded.** Three
independent defects make every task-metric number in the deck unproducible from this code: (a)
`evaluate_mot` calls `mm.metrics.summarize`, which does not exist in motmetrics 1.4.0 → `AttributeError`
on the first call (`tracker.py:195`); (b) `run_tracker` writes prediction rows with class field `-1`
(`tracker.py:103`) while both readers filter on `class_ids=(1,)` (`tracker.py:94,186,222`), so every
prediction is discarded and MOTA/IDF1/HOTA are identically zero — verified, `pred == {}`; (c) the local
`hota()` is identity-blind by construction (`pairs` at `tracker.py:225,240-241` is computed and never
used; `AssA` at `:268` equals `DetA`), and returns 100.0 for a perfect detector whose identities are
permuted every frame. Separately, `losses.py:77` multiplies *rate and distortion together* by `lambda_vis`,
so the rate–distortion trade-off is provably invariant to `lambda_vis`: gradient norms scale exactly with
λ and `cos(g_0.25, g_4.0)=1.0000`, which means `stage_rate`'s five-arm λ sweep (`run.py:301-325`) retrains
the identical model five times and then reports a Spearman correlation on it. Finally, nothing in the
repository can have produced the deck's table: all four `run` configs and `rate.json` ship
`"seq_dirs": []`, so `train_codec` dies in `sample_batch` with `RuntimeError: random_ expects 'from' to be
less than 'to'`; `bd_rate` is imported twice and called zero times; `rate_points` is never called; and the
only archived Kaggle log (`runs/kaggle/tadvc-prep/tadvc-prep.log:15`) is a crash at config load. The
*results* are therefore not reproducible, and the honest reading of the deck's own numbers is that the
λ-control failure it reports at slide 10 is exactly the failure this code implements.

---

## Checklist

| # | Item | Verdict | Evidence (file:line) | Fix (one line) |
|---|---|---|---|---|
| 1 | **Frame types**: GOP=8, intra first frame, I-frame via *frozen CompressAI hyperprior* per slide 5 | **FAIL** | GOP correct: `codec.py:35` (`gop: int = 8`), `codec.py:154` (`if t % gop == 0: reference = None`), `configs/kaggle/run_gate_task.json:8`. But intra = zero reference through the *same trained* residual codec: `codec.py:85-93` (`reference = torch.zeros_like(frame)`; `zero_flow`, `prediction = reference`), `codec.py:108`. No CompressAI anywhere in the repo — the only occurrence is a presence probe: `kernels/tadvc/run.py:117`. Repo itself lists intra coding as a TODO: `README.md:80` ("Add intra-frame coding, GOP/keyframe policy"). Deviation is described as *mechanism* (`codec.py:3-4`, `docs/method.md:5`) but never as a deviation from the slide. | Add a real I-frame path (frozen CompressAI bmshj2018 hyperprior or a separately trained intra model) and state in `docs/method.md` that "zero-reference P-frame" was the v2 stand-in. |
| 2 | **Gate information flow**: gate from decoder-available data only; GT never touched at decode | **PASS** | Gate inputs are the previous *reconstruction* and its warp: `codec.py:102` (`self.gate(reference, prediction)`), `gate.py:38` (`torch.cat((reference, warped), dim=1)`), with `prediction = warp(reference, flow_hat)` at `codec.py:97` using the *decoded* flow. `encode_sequence` passes `mask=None` (`codec.py:162`), and the `mask` argument of `forward` (`codec.py:81`) is never referenced in the body — grep-verified, so it cannot leak. GT mask is used only in the objective (`losses.py:64,72-73`), exactly as slide 6 states. Note: the unused `mask` parameter at `codec.py:81` is a decoy — `experiment.py:106` passes `mask=masks[:, t]` and it is silently dropped. | Delete the dead `mask` parameter so the training call site does not imply a leak that the code does not have. |
| 3 | **Does the gate actually reduce rate**, or can the learned sigma absorb it? | **PARTIAL** | Wiring is real: `codec.py:107` (`sigma_gate = gate if ... gate_rate`), `entropy.py:124-126` (`sigma = sigma * gate.clamp(1e-3, 1.0)`), and the signal is also squashed `codec.py:103` (`res_in = residual * gate`). Probe (fixed weights, fixed input): sigma-gate 0.05-bg/1-fg saves 2.7→2.5 bits; codec-level gate on vs off 36.4→35.5 bits (−2.5 %). But the saving is *exactly* the log2(1/g) you get from squashing the residual, i.e. the gate is a spatially varying quantizer, not an extra signalling channel; the bits are paid back in background error amplified by `1/gate` at `codec.py:111` — and `gate` there is the **unclamped** bilinear map (floor 0.05 ⇒ up to 20× error amplification), while the entropy model clamps at 1e-3 (`entropy.py:126`). Also the gate is applied only to the residual: `motion.py:96-103` passes no `sigma_gate`, so MV bits are ungated, contradicting slide 5's "MV coding: hyperprior + gate". | Document that gating ≡ per-pixel quantizer step 1/g (and its 1/g error cost); clamp the divisor at `codec.py:111` to the same floor the entropy model uses; gate the motion latent too if the slide's claim is kept. |
| 4 | **Frozen modules**: RAFT frozen, YOLOv8s frozen, gradients still reach reconstructed pixels | **PARTIAL** | Freezing is coded: `motion.py:33-34` (`param.requires_grad_(False)`), `motion.py:74` (`torch.no_grad()`), `motion.py:52-56` (train() forces eval), `tracker.py:40-41` + `tracker.py:43-46`. Gradients reach pixels, not the tracker: `tracker.py:68` (`feats_rec = extractor(reconstructed)`, no `no_grad`) vs teacher under `no_grad` at `:69-70`. **But** (a) the "pretrained" RAFT weights are not guaranteed: `motion.py:29` passes the enum *class* `RaftSmall_Basic` where torchvision's `verify` expects a member/string, and the `except Exception` at `motion.py:30-31` silently falls back to `weights=None` → randomly initialised RAFT producing garbage flow, with **no log line**; (b) torchvision is not installed in this venv, so *every* committed config (`"flow": "raft"`) cannot run here at all; (c) `FrozenYOLOFeatures.forward` (`tracker.py:48-58`) pushes a plain tensor through the whole `model.model` Sequential — YOLOv8 contains `Concat` layers that expect a list, so this walk very likely raises; no test in `tests/` touches `tracker.py`, so it is unpinned. | Use `weights=RaftSmall_Basic.DEFAULT` and **log loudly** on the fallback (or refuse); rewrite the extractor walk to stop before the first `Concat` (or use `model.model.forward`'s own feature returns); add a test that a dummy list-consuming layer does not break the loop. |
| 5 | **Task loss** = distillation original→reconstruction; GT mask not misused | **PASS** (direction) / **PARTIAL** (runtime) | Direction is right: `losses.py:68-69` (`task_fn(out.recon, original)`), `experiment.py:117` (`feature_distill_loss(extractor, rec, orig)`), `tracker.py:68-77` (student = recon, teacher = original under `no_grad`, MSE normalised by teacher variance). GT mask appears only in `D_vis` (`losses.py:64`) and `L_gate` (`losses.py:72-73`), both slide-sanctioned, and never at encode/decode (`codec.py:162`). Runtime caveats: `reference = out.recon.detach()` (`experiment.py:108`) means no gradient crosses frames; the proxy is a variance-normalised MSE at two arbitrary backbone taps `(-4,-2)` (`tracker.py:35,49`) with no detection head, no confidence threshold and no association — a very weak stand-in for MOTA; and the extractor is unverified (see item 4). | Keep the direction; report the taps and the normalisation in the method doc, and state that the proxy carries no association signal (which is why the gate/task ablation cannot be expected to move MOTA). |
| 6 | **Rate accounting**: I / motion / residual split, consistent per-pixel normalisation, no double counting, matches slide 6's `L = R(m)+R(y)+λ1 D+λ2 L_task+λg L_gate` | **FAIL** | Split exists (`codec.py:121-129`, `entropy.py:172` returns `bits_y + bits_z` so each stream carries its own hyper bits — no double count), and `bpp` is correct: `bits/(B·H·W)` per frame (`codec.py:166-167`) averaged over frames (`codec.py:177`). But: **`i_bpp` is never averaged** — `codec.py:170-171` accumulates and `codec.py:174-177` explicitly skips it in the loop; probe on 16 frames at gop 8 gives `i_bpp = 2 ×` the true mean I-frame bpp (0.002438 vs 0.001219), i.e. at gop 8 over 120 frames it is 15× the real value, and `experiment.py:190` exports it as-is. `mv_bpp`/`res_bpp` are averaged over *all* frames including intra frames where MV = 0 (`codec.py:168-169`), diluting motion cost by 1/gop. The objective is not the slide's: `losses.py:77` (`total = lambda_vis * (rate + visual + lambda_task*task + lambda_gate*gate)`) turns the slide's independent (1, λ1, λ2, λg) into (λ_vis, λ_vis, λ_vis·λ_task, λ_vis·λ_gate). Worst consequence: rate is in bpp (≈0.2) and D_vis in MSE (≈9e-4…2.3e-3), so at the deck's own points the rate term is **98.9–99.6 % of the loss** (probe: 0.204/0.002344 = 87×; 0.239/0.000891 = 268×) — the codec is effectively rate-only and cannot be rebalanced, because λ_vis scales both terms. | Divide `i_bpp` by the number of intra frames; report `mv_bpp` over inter frames only; rewrite the objective as `rate + λ1*visual + λ2*task + λg*gate` with rate in bits-per-pixel and an explicit λ1 ≈ 1e3-scale to fix the unit mismatch. |
| 7 | **D_vis**: object regions 5× per slide 6 | **PARTIAL** | Implemented and exact: `losses.py:33-39` (`weight = 1.0 + (object_weight - 1.0) * mask`, default 5.0) — probe with one isolated error pixel gives ratio **5.000**. But the "object region" is not an object: `data_mot.py:137-148` rasterises **axis-aligned GT boxes, dilated by 8 px** (`dilate=8`, `max_pool2d(2*8+1)`), so background *inside* each pedestrian box and an 8-px ring around it also get 5×, and in MOT17 crowds the union of dilated boxes can cover most of the frame. `mask_from_boxes` is pinned by `tests/test_data_mot.py:158-171`; `weighted_mse` itself is pinned by no test. | Use the GT visibility/segmentation or at least shrink the box, and report mask coverage (% of pixels at weight 5) per sequence so the reader can judge the effective weighting. |
| 8 | **Rate control**: can `lambda_vis` change the bitrate (slide 14, "next step 1")? Is `lambda_task = rho*lambda_vis` plumbed everywhere? | **FAIL** | `lambda_task = rho_task * lambda_vis` exists (`losses.py:65-66`) and is pinned by `tests/test_codec_v2.py:100-116` (asserts 0.5 for λ=2, ρ=0.25) — but that test only checks the scalar, never that bits move. `losses.py:77` multiplies `rate` **and** `visual` by λ_vis, so the R/D trade-off is λ-invariant: probe gives `total = 0.040579 / 0.162314 / 0.649258` for λ = 0.25/1/4 (exactly `0.162314·λ`), rate:visual ratio constant at 0.022230, gradient norms exactly proportional (`‖g‖/λ = 0.975783` for all three), `cos(g_0.25, g_4.0) = 1.0000`. With Adam (scale-invariant) and `clip_grad_norm_` (`experiment.py:124`) the five arms of `run.py:301-325` are the **same optimisation five times**, and `run.py:323-325` then reports `spearman_lambda_bpp` on it. The real rate knob is `qstep` (`experiment.py:199-209`, `run.py:373-380`), admitted honestly at `experiment.py:6-9`. Plumbing is also not everywhere: the v1 path (`losses.py:10-30`, `trainer.py:49-57`) ignores ρ, and `rate_points` touches no λ. | Move rate outside the λ_vis factor and give it its own weight (`rate + λ1*visual + …`) so λ actually trades rate for quality; delete or re-label the λ-sweep experiment, which currently measures nothing. |
| 9 | **Train/eval leakage** | **FAIL** | The train list is not in the repo: `"seq_dirs": []` in `configs/kaggle/run_gate_task.json:84`, `run_gate_only.json`, `run_task_only.json`, `run_neither.json`, `mot20.json`, `rate.json:10` → `experiment.py:84-85` builds `clips = []` → `experiment.py:48` `torch.randint(0, ...)` → probe: `RuntimeError: random_ expects 'from' to be less than 'to', but got from=0 >= to=0`. So "train 02,04,10,11,13 / eval 09,05" is *intent*, not code. No guard enforces disjointness, and `find_sequences` (`data_mot.py:53-56`) returns the FRCNN/DPM/SDP variants of the *same* footage as separate sequences with no de-duplication — the classic MOT17 self-leak if ever used to populate `seq_dirs`. Eval clip windows also exceed the data: `run.py:365-366` slices `files[start-1 : start-1+n]` with no length check, so for MOT17-09 (525 frames) the config's `start: 800, n: 300` (`run_gate_task.json:65`) yields an **empty** clip and `start: 400` yields 125 frames — "means over 6 clips" is over ≤4 real clips. Finally `run.py:375-376` encodes `max_frames = start+n-1` frames, so codec PSNR/bpp are averaged over frames 1…start+n-1 while tracking is scored on start…start+n-1 (window mismatch for start≠1). | Ship the actual `seq_dirs` lists, assert train∩eval = ∅ and per-sequence frame counts, clamp clip windows to the sequence length, and compute PSNR/bpp on the same window that is tracked. |
| 10 | **Determinism / reproducibility** | **FAIL** | `torch.manual_seed(cfg.get("seed", 0))` (`experiment.py:67`) but no kaggle config carries a `seed` key, so it is always 0 — fine but unrecorded (`results.json` writes `cfg`, no seed). `torch.backends.cudnn.benchmark = True` (`experiment.py:68`) → non-deterministic kernel selection; no `torch.use_deterministic_algorithms`. `quantize` selects noise-vs-round from `torch.is_grad_enabled()` rather than `module.training` (`entropy.py:28-29`) → calling the codec in eval mode inside a grad-enabled block silently returns *noisy* values (probe: grad-enabled result ≠ `round`, while the no_grad path is deterministic). RAFT may be random-init depending on download success (`motion.py:29-31`). Training only ever sees lag 0–3 (`train_frames: 4` vs `gop: 8`, `configs/kaggle/run_gate_task.json:8,13`, `experiment.py:89`) while evaluation runs lag up to 7 — a systematic train/eval mismatch on top of run-to-run noise. | Branch quantisation on `self.training`; set and persist the seed; disable cudnn benchmark (or record it); train with `train_frames >= gop+1`. |
| 11 | **Evaluation correctness**: MOT parsing, IoU matching, MOTA via motmetrics, HOTA vs TrackEval | **FAIL** | Three independent breakages. (a) `evaluate_mot` calls `mm.metrics.summarize` (`tracker.py:195`) — **does not exist** in motmetrics 1.4.0 (only `mm.metrics.create`); probe → `AttributeError`. (b) The writer emits class `-1` (`tracker.py:103`, `…,{score},-1,-1,-1`) while the readers filter `class_ids=(1,)` (`tracker.py:94`, callers `:186` and `:222`) → **every prediction row is dropped**; probe on a 2-row file that obviously contains detections: `read_mot_txt(...) == {}`, so MOTA = IDF1 = HOTA = 0 for every method including raw. (c) `hota()` is identity-blind: `pairs` is filled (`tracker.py:225,240-241`) and never used, and `AssA = tpa/(tpa+fna+fpa)` (`:268`) is frame-local, which is algebraically `DetA`, so `HOTA = mean_alpha DetA`; probe — perfect boxes with stable IDs, IDs swapped every frame, and a *single* ID used for both people all score **100.0** identically. The docstring (`tracker.py:214-217`) claims "replaced by an identity-based association score": false. Minor: `linear_sum_assignment(-iou)` runs *before* the alpha threshold (`:237`, `:252`) instead of zeroing sub-threshold pairs first; GT class filtering drops MOT17 distractors (classes 2/7/8/12) instead of treating them as ignore regions, which inflates FP for every method. `_iou_matrix` (`:166-178`) is correct xywh arithmetic. | Replace (a) with `mm.metrics.create().compute(acc, metrics=[...])`; write/read the class column consistently (or pass `class_ids=()` for predictions); replace `hota()` with TrackEval or a real per-identity AssA; handle distractor classes as ignore regions. |
| 12 | **Honesty of claims** | **FAIL** | The repo is honest about proxy-vs-real (`entropy.py:3-5`, `codec.py:4-5`, `docs/method.md:7,21`, `README.md:5,79`) and contains no hard-coded result numbers (grep: none; `docs/experiments.md:25-27` is a TBD template). The problem is the opposite direction — **nothing in the repo can produce the deck's table**: no training run can start (item 9), `bd_rate`/`bd_psnr` are imported and never called (`kernels/tadvc/run.py:232,286`), `rate_points` (`experiment.py:199`) has zero call sites, no code computes a mean or std across clips (grep `std|statistics|aggregate`: nothing), the `kitti` stage advertised at `run.py:11` is absent from the dispatch dict at `run.py:409`, and the only archived Kaggle log is a crash before config load (`runs/kaggle/tadvc-prep/tadvc-prep.log:15`, `FileNotFoundError: '/kaggle/src/config.json'`). Meanwhile the deck (slide 9) prints proxy-Laplace bpp in the same column as x265's measured bytes with no marker; the bias direction is *against* the deck's own conclusion (a real arithmetic coder with a mismatched model needs ≥ the proxy), so the neural numbers there are optimistic. Also `git status` shows `losses.py`, `metrics.py`, `model.py` modified and every v2 module untracked — the code behind the "open source PyTorch codebase" claim is not even committed. | Label the neural column "estimated bpp (proxy)" in the deck, commit the v2 tree, and either produce the table from a run that completes or remove the numbers until one does. |

---

## Highest-risk defects, ranked by how much they can invalidate the reported numbers

1. **The MOT evaluation cannot run, and if it ran it would score zeros.** `mm.metrics.summarize` missing
   (`tracker.py:195`) and the class-column mismatch (`tracker.py:103` vs `:94`) are independent hard stops.
   Every MOTA/IDF1/HOTA/FP/FN number in the deck (slides 9, 12, 13) has no producer in this repository.
2. **HOTA is not HOTA.** `AssA == DetA` frame-locally (`tracker.py:268`), so the metric degenerates to
   mean detection accuracy and is invariant to identity. Probe: IDs permuted every frame, and one shared ID
   for two people, both score 100.0. The deck's "preserve HOTA" claim and the suspicious coincidence of
   HOTA = 49.6 for both raw video and x265-CRF28 (while MOTA/IDF1 differ) are consistent with this.
3. **`lambda_vis` provably cannot change the bitrate.** `losses.py:77` folds rate and distortion into the
   same factor; gradients are exactly proportional to λ (`cos = 1.0000`), and Adam + gradient clipping are
   scale-invariant. Therefore the deck's "rate does not follow λ" (slides 10, 13) is not an empirical
   finding about the model — it is a property of the loss as written, and the λ-sweep experiment that was
   supposed to investigate it (`run.py:301-325`) is vacuous by construction.
4. **No run can start from the committed configs** (`"seq_dirs": []` in all six configs) and the only
   archived Kaggle log is a crash at config load. The "Done: full pipeline on Kaggle" claim (slide 8) is
   unsupported by artifacts, and the reported bpp/PSNR/MOTA values cannot be regenerated.
5. **The rate axis is generated at qsteps the entropy model was never trained for.** Training fixes
   `qstep_res=1.0` (`configs/kaggle/run_gate_task.json:21`) but every RD/T point is produced at
   `qstep ∈ {0.5,1,2,4}` (`run.py:373-380`), while `sigma` is reused unscaled (`entropy.py:127-128`).
   Probe on an untrained model: bpp falls 0.08747 → 0.01686 → 0.00130 → 1e-5 → 0.0 as qstep goes
   0.25→4, i.e. points 2–4 can be "residual ≈ 0" rather than genuine operating points. Without retraining
   per qstep (or sigma conditioned on qstep) the RD/T curve is not a curve.
6. **The "I-frame" is a P-frame against black through the shared residual model, and `i_bpp` is
   unnormalised.** No CompressAI anywhere (`run.py:117` is a presence probe); the repo's own README lists
   intra coding as a TODO (`README.md:80`); `i_bpp` is a raw sum (`codec.py:170-177`), 15× too large at
   gop 8 over 120 frames. Slide 5's "I-frames use the CompressAI hyperprior (frozen)" is unimplemented.
7. **RAFT may be silently random.** `motion.py:29` passes the weights enum class instead of a member and the
   `except Exception` at `:30-31` swaps in `weights=None` with no log; torchvision is absent from the venv,
   so no committed config can run locally. Motion quality — hence PSNR and residual rate — depends on an
   unlogged download success.
8. **Eval clips exceed the sequence lengths.** MOT17-09 has 525 frames; the configs request
   `start=800, n=300` and `start=400, n=300` (`run_gate_task.json:60-66`), producing one empty and one
   125-frame clip with no length guard (`run.py:154-162`). "Means over 6 clips" cannot be over 6 clips, so
   any per-clip std or mean in the deck is over a different population than stated.
9. **The gate ablation's "off" arm cannot be reloaded.** `build_codec` injects `use_gate` into
   `codec_cfg` (`experiment.py:30`) but `train_codec` persists the *unmodified* cfg (`experiment.py:142`),
   so `_load_codec` (`run.py:267-272`) rebuilds a gated model from a gateless checkpoint → probe:
   `RuntimeError ... Missing key(s) ... "gate.net.*"`. The gate-only/task-only/neither comparison
   (slides 8, 14 step 3) has no working checkpoint round-trip for the gate-off configurations.
10. **Train/test horizon mismatch.** `train_frames: 4` with `gop: 8` (`experiment.py:89`, configs) means the
    model only ever learns reference lags 0–3, while evaluation chains lags up to 7. Any residual-drift
    error at lag 4–7 is out-of-distribution, which is a plausible contributor to the low PSNR the deck
    reports but is never controlled.
11. **Unit imbalance inside the objective.** rate ≈ 0.2 bpp vs `D_vis` ≈ 1e-3 MSE in the same unweighted sum
    (`losses.py:62-64,77`) → 98.9–99.6 % of the gradient comes from the rate term (probe at the deck's own
    points). The codec is a rate-only optimiser, so "26.3 dB at 0.204 bpp" is what the objective asks for,
    not a failure of capacity.
12. **The smoke gate cannot fail.** `run.py:245` asserts `bpp > 0 and psnr > 5`; an untrained, randomly
    initialised codec measures PSNR 6.01 dB (probe) and passes. A broken codec ships green.

---

## Presentation content that the code does not implement at all

| Slide claim | Status |
|---|---|
| "I-frames use the CompressAI hyperprior (frozen)" (slide 5) | **Absent.** No `import compressai` in the repo (only string probed at `run.py:117`). Intra frames reuse the trained residual codec against a zero reference (`codec.py:85-93,108`). `README.md:80` still lists intra coding as future work. |
| "MV coding: hyperprior + gate" (slide 5) | **Half absent.** Motion latents go through the hyperprior but never the gate (`motion.py:96-103`, no `sigma_gate` argument). |
| "Optimize … R–D–Task" with independent λ1, λ2, λg (slide 6) | **Not implemented.** λ1 and λg are folded inside λ_vis (`losses.py:77`); the effective weights are λ_vis, λ_vis·λ_task, λ_vis·λ_gate. |
| "Rate controllable by λ … scale λ_task together with λ_vis so each setting gives a different bitrate" (slides 8, 14) | **Implemented but inert.** `losses.py:65-66` exists; `losses.py:77` makes it a no-op for rate (probe: identical gradients). |
| BD-rate (slides 11, 13) | **Not computed.** `bd_rate`/`bd_psnr` exist in `metrics.py:161-191` and are imported at `run.py:232,286` but have zero call sites; `rate_points` (`experiment.py:199`) is never called. |
| HOTA "per TrackEval" (slides 7, 9) | **Not implemented.** Hand-rolled `hota()` (`tracker.py:211-269`), identity-blind, and its own docstring mis-describes it; `hota_trackeval` is a hard-coded `nan` placeholder (`run.py:196`). |
| "Means over 6 clips. Standard deviation across clips ±6–12" (slide 9) | **No aggregation code exists.** Per-clip rows only (`run.py:396-403`); grep for `std`/`statistics`/aggregation finds nothing. |
| "Ablation: gate vs task loss … compared at matched bpp" (slides 8, 14) | **Configs exist** (`run_gate_only.json`, `run_task_only.json`, `run_neither.json`) but the gate-off arms crash on reload (defect 9), training never starts (defect 4) and no bpp-matching code exists (matching is asserted to be "what BD-rate assumes" at `experiment.py:8-9`, but BD-rate is never run). |
| "Evaluation: … MOT20, KITTI Tracking, Cityscapes Video" (slides 7, 8, 14) | **MOT20 config exists** (`configs/kaggle/mot20.json`) but depends on a dataset whose mount is unverified; **KITTI and Cityscapes have no code and no config**, and the `kitti` stage named in `run.py:11` is missing from the dispatch dict at `run.py:409` (would `KeyError`). |
| "30–50 % lower bitrate … same tracking accuracy" (slide 4) | **Not claimed by the repo** (`README.md:5` says the target is a research goal); the deck itself reports the opposite sign on slide 13. Consistent, but note the deck's slide 11 "8–25× lower bitrate than v1" compares a v2 proxy against a v1 proxy and cannot be checked: no v1 numbers are archived. |

---

## Probe log (all run outside the repo, `/tmp/probe`)

Every claim marked "probe" above is reproducible with `.venv/bin/python`:

1. **pred round-trip** — write two rows with `write_mot_txt`, read back with `read_mot_txt(..., class_ids=(1,), conf_keep=0.0)` → `{}`; the written line is `1,7,10.00,…,0.9100,-1,-1,-1`.
2. **motmetrics API** — `hasattr(mm.metrics, "summarize") == False` on 1.4.0; `mm.metrics.create` exists.
3. **HOTA identity-blindness** — stable IDs / IDs swapped every frame / one shared ID → `100.0 / 100.0 / 100.0`.
4. **λ invariance** — `total = 0.162314·λ` for λ ∈ {0.25, 1, 4}; `‖g‖/λ = 0.975783` in all three arms; `cos(g_0.25, g_4.0) = 1.0000`.
5. **`i_bpp`** — 16 frames, gop 8: `i_bpp = 0.002438` vs true mean intra bpp `0.001219` (exactly 2×).
6. **D_vis** — isolated object error vs isolated background error under `weighted_mse` → ratio `5.000`.
7. **Rate/distortion units** — at 26.3 dB/0.204 bpp: rate term 98.9 % of the loss (87× the distortion term).
8. **Gate effect** — sigma-gate 0.05-bg/1-fg on a fixed latent: 2.7 → 2.5 bits; codec gate on/off: 36.4 → 35.5 bits; gate map at intra input (all zeros) is constant at 0.5196–0.5257.
9. **qstep sweep on an untrained model** — bpp 0.08747 / 0.01686 / 0.00130 / 1e-5 / 0.0 at qstep 0.25/0.5/1/2/4; PSNR flat at 6.01 dB.
10. **`use_gate=False` reload** — `RuntimeError: Missing key(s) … "gate.net.*"`.
11. **`seq_dirs=[]`** — `RuntimeError: random_ expects 'from' to be less than 'to', but got from=0 >= to=0`.
12. **`quantize`** — grad-enabled path ≠ `round` (eval-mode codec silently stochastic).
13. **Smoke threshold** — random-init codec PSNR 6.01 dB > the `psnr > 5` assertion at `run.py:245`.
