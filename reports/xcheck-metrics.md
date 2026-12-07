# Cross-check: independent metric implementation vs `tadvc`

Auditor: independent reference implementation, written from the published definitions only
(Bjøntegaard/VCEG-M33, CLEAR-MOT, TrackEval HOTA, Wang MS-SSIM) **before** reading
`src/tadvc/metrics.py` or `src/tadvc/tracker.py`. Date: 2026-12-04.
Target: `/home/noble-tran/xuanthao/AI-Compression-project` (working tree).
Nothing in the repo was modified; everything produced lives under `reports/xcheck/`.
Audited revisions (the tree is being edited concurrently, so pin them):
`src/tadvc/metrics.py` md5 `f900d95e8ad605c09b5a87a085861eda`, `src/tadvc/tracker.py` md5
`f45356278e0bd1a7d4e05b68caa211ac` — both mtimes precede this audit's first read.

---

## 1. Verdict

**`bpp`, `kbps`, PSNR, BD-rate and HOTA reproduce an independent implementation exactly.
MS-SSIM does not — it is biased low, increasingly so as frames shrink. MOTA and IDF1 carry
two convention gaps: one that shows up whenever a tracker fires on non-pedestrians (up to
126 points), and one in how track switches are counted (25 points on a constructed clip).**

| family | agreement | worst measured delta |
|---|---|---|
| `bpp`, `kbps` | identical | 0 |
| PSNR | identical up to float32 rounding | 1.3e-6 dB |
| BD-rate | identical, and both equal the closed form | 0.0 (1e-9 %) |
| BD-PSNR | identical magnitude, **opposite sign convention** | 2.0 dB on a +1 dB shift |
| MOTA / IDF1 (synthetic, tie-free) | identical | 0 |
| MOTA / IDF1 (real MOT17, switch-heavy) | differ through motmetrics' switch rule | 0.04–0.16 pts |
| HOTA | identical (same matching, same AssA) | 0.0000 |
| HOTA vs TrackEval-exact | repo deviates by the amount it documents | 0.20 pts |
| MS-SSIM | **differs systematically, repo always lower** | 1.6e-4 @224² → 3.5e-3 @16² |
| MOTA with ignore regions present | **repo has no ignore-region handling** | **−126.5 pts** |

Four findings deserve to be stated plainly:

1. **The repo's MOTA/IDF1 will be badly wrong for any tracker that fires on non-pedestrians.**
   On the real MOT17 labels, an oracle detector that reports every annotated box scores
   **MOTA −27.11** under the repo's pipeline and **+99.44** under the MOTChallenge
   ignore-region convention. This is not an arithmetic bug — my reference reproduces the
   repo's number *exactly* when I adopt the repo's convention — it is a missing convention.
   MOTA is unbounded below, so the failure surfaces as a negative number rather than a crash.
   (The measured magnitude is an upper bound: it is "detect every ignore box". How much a
   real ByteTrack run loses depends on how many of its boxes land on ignored people, which
   cannot be measured here because no prediction files exist — see §2.)

2. **HOTA is faithful.** AssA, the alpha grid (19 thresholds, 0.05…0.95), DetA and the
   final `sqrt(DetA·AssA)` mean all match the TrackEval reference source exactly. The only
   deviation is the global-alignment step the repo's own docstring already flags, measured
   at **≤0.20 HOTA points** across all seven MOT17 sequences (0.0000 on five of them).
   This is the metric the repo got most nearly right.

3. **MS-SSIM is not the reference number.** The repo averages the contrast-structure maps
   over colour channels *before* the weighted geometric product; the Wang/pytorch_msssim
   convention exponentiates per channel and averages afterwards. On noisy 16×16 pairs that
   is **0.0035 MS-SSIM** — three digits of a five-digit table. Every reported MS-SSIM is
   biased low, by more the smaller the frame.

4. **`motmetrics` counts track switches differently from CLEAR-MOT.** Its accumulator
   re-establishes each ground-truth object's *previous* hypothesis before solving the
   remainder, so it under-counts switches by construction. On a two-frame, two-person
   witness that costs **25 MOTA points** (25.00 vs 50.00); on real MOT17 with clean
   predictions it is 0.04–0.16 points, always in the optimistic direction.

And one correction against this audit, recorded because it shows the exercise worked:
my first AssA formula (unweighted mean over ground-truth ids) is **wrong**. TrackEval's
source — fetched and read during this audit — computes `sum(matches·A)/TP`, match-count
weighted, which is exactly what the repo does. The two formulas differ by **17.47 HOTA
points** on an asymmetric case, so the repo's choice here is load-bearing and correct.

### What could not be checked

No `results.json`, no `summary.csv`, no per-run logs, no reconstructed frames and no
prediction files exist in the tree (see §2), so **no reported bpp/PSNR/MS-SSIM/MOTA/IDF1/HOTA
number from a real run could be reproduced**. PSNR, MS-SSIM and BD-rate are therefore
cross-checked on synthetic frame pairs only; the tracking metrics are additionally
cross-checked on the real MOT17 `gt.txt` artefacts that do exist.

---

## 2. What artefacts actually exist

```
find runs reports -type f -not -path '*/.venv/*'
  runs/kaggle/tadvc-prep/tadvc-prep.log              (JSON-lines log, prep stage only)
  runs/kaggle/tadvc-prep/prep/prep.json              (env fingerprint, 1760 B)
  runs/kaggle/tadvc-prep/labels/MOT17/train/*/{gt/gt.txt,det/det.txt,seqinfo.ini}
  reports/xcheck-spec.md                             (a prior prose audit, no numbers table)
```

* `results.json` — **absent**. `summary.csv` — **absent**. `reports/*.md` — only the prior
  audit document, which reports no metric values.
* The single archived log ends cleanly (`[NbConvertApp] Writing 409969 bytes`) — it is a
  **prep** stage that fingerprints the environment and downloads MOT17 labels. It contains
  no metric of any kind. `prep.json` confirms `compressai: missing`, `pytorch_msssim: missing`.
* 21 `gt.txt` files exist but ship **byte-identical across detector variants** (7 unique
  sequences × DPM/FRCNN/SDP), verified by md5. `det.txt` exists for each.
* MOT17 `gt.txt` here is the **9-column** layout
  `frame, id, x, y, w, h, mark, class, visibility` — not the 10-column MOTChallenge result
  layout. This matters: column 7 read as "confidence" is actually the `mark`/validity flag.

So, as the brief anticipated: the numbers do not exist. The comparison below is therefore
the algorithm diff plus a head-to-head on data both implementations can consume.

---

## 3. Head-to-head

Reference values from `reports/xcheck/ref_metrics.py`; repo values from
`src/tadvc/metrics.py` / `src/tadvc/tracker.py` called on identical bytes. The PSNR and
MS-SSIM rows come from `ms_diagnose.py` (one deterministic ladder per size); `head2head.py`
draws a different random pair and reproduces the same deltas to within 5e-5.

### 3.1 Rate and fidelity

| quantity | ref | repo | delta | who is right (the definition that decides) |
|---|---|---|---|---|
| `bpp(8000 bits, 64, 64, 10)` | 0.1953125000 | 0.1953125000 | 0 | agree (bits/(H·W·N)) |
| `kbps(1000 B, 10 frames, 30 fps)` | 24.0000000000 | 24.0000000000 | 0 | agree (8·B·fps/N/1000) |
| PSNR, identical frames | `inf` | `inf` | 0 | agree (MSE = 0 ⇒ +inf) |
| PSNR, +30 offset, 64×64×3 | 18.931431773 | 18.931430817 | −9.57e−7 | agree; residual is float32 cast inside the repo |
| PSNR, σ=10 noise | 32.625096644 | 32.625095367 | −1.28e−6 | agree |
| MS-SSIM 224×224 | 0.99727160 | 0.99710935 | −1.62e−4 | **ref**: per-channel product then channel mean (Wang / pytorch_msssim) |
| MS-SSIM 128×128 | 0.99752579 | 0.99680728 | −7.19e−4 | same cause |
| MS-SSIM 64×64 | 0.99840516 | 0.99666578 | −1.74e−3 | same cause |
| MS-SSIM 32×32 | 0.99951212 | 0.99656242 | −2.95e−3 | same cause |
| MS-SSIM 16×16 | 0.99998451 | 0.99646962 | −3.51e−3 | same cause |
| MS-SSIM, antiphase (`y = 255−x`) | 0.0 (clamped) | 0.0 (clamped) | 0 | agree; both clamp, without clamping the fractional power is NaN |
| MS-SSIM, 8×8 | raises `ValueError` | raises `IndexError` | — | both refuse; the repo crashes instead of erroring cleanly |

Decomposition of the MS-SSIM gap (`ms_diagnose.py`). Holding everything else fixed and
changing only the channel-averaging order moves the reference to within

| frame | ref (per-channel) − repo | channel-first − repo | 
|---|---|---|
| 224² | 1.62e−4 | 5.0e−5 |
| 128² | 7.19e−4 | 8.1e−5 |
| 64² | 1.74e−3 | 2.5e−4 |
| 32² | 2.95e−3 | 3.7e−4 |
| 16² | 3.51e−3 | 7.7e−5 |

i.e. the channel order explains the entire gap *including its growth as frames shrink*; what
is left (2.5e−4…8e−5) is boundary handling — Wang's `filter2(…,'valid')` crop versus
the repo's reflect padding — and the two padding choices bracket the repo value. Boundary
handling is defensible either way; the channel order is the one that contradicts the
definition the weights come from.

### 3.2 BD-rate / BD-PSNR

| quantity | ref | repo | delta | who is right |
|---|---|---|---|---|
| BD-rate, curve B = curve A + 1 dB over `psnr = 4·log10(bpp)+38` | −43.765867 % | −43.765867 % | 0.0 | agree; both equal the closed form `(10^(−1/4)−1)·100 = −43.765867481 %` to 1e-9 |
| BD-rate, identical curves | 0.0 | 0.0 | 0 | agree |
| BD-PSNR, same input | +1.000000 dB | −1.000000 dB | −2.0 | **sign convention**: repo reports "positive = A better" for both metrics; ref reports BD-rate as B's rate change and BD-PSNR as B−A. Same magnitude, so swapping one for the other inverts every BD-PSNR claim. |
| BD-rate, descending rates | −43.765867 % | `ValueError: rates must be strictly increasing` | — | repo is stricter (reasonable); ref is permutation-invariant because a polynomial fit is |
| BD-rate, 3 points | `ValueError` | `ValueError` | — | agree, both refuse to silently drop to a quadratic |
| BD-rate, disjoint metric ranges | `ValueError` | `ValueError` | — | agree |

Integrator: both use `polyint` of the fitted cubic evaluated at the overlap bounds — i.e.
Bjøntegaard's analytic integral, not a trapezoid. Neither is `np.trapz`-based, so there is
no hidden difference from the "BD-rate with trapezoid" variant in circulation.

### 3.3 Tracking — synthetic, where the answer is known

| scenario | quantity | ref | repo | delta |
|---|---|---|---|---|
| identical predictions | MOTA / IDF1 / HOTA | 100 / 100 / 100 | 100 / 100 / 100 | 0 |
| every track dropped | MOTA / IDF1 / HOTA | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| identities swapped every frame | MOTA | 5.0000 | 5.0000 | 0 |
| " | IDF1 | 50.0000 | 50.0000 | 0 |
| " | HOTA | 57.7350 | 57.7350 | 0 |
| one id shared by two people | MOTA | 100.0000 | 100.0000 | 0 |
| " | IDF1 | 50.0000 | 50.0000 | 0 |
| " | HOTA | 70.7107 | 70.7107 | 0 |
| asymmetric track lengths (AssA) | HOTA | 96.5307 | 96.5307 | 0 |
| same, with **my first** AssA formula | HOTA | 79.0569 | 96.5307 | **+17.47** ← my error, repo right |
| 2-frame sticky case | MOTA | 25.0000 | 50.0000 | **+25.00** |
| " | IDF1 | 50.0000 | 75.0000 | **+25.00** |
| " | IDSW | 1 | 0 | −1 |

The 2-frame case is the minimal witness for the only tracking disagreement, and it is worth
stating exactly: frame 1 both people matched perfectly; in frame 2 person 1 walks onto
prediction 2 (IoU 1.00) while prediction 1 still overlaps it at IoU 0.60. A plain LAP — which
is what CLEAR-MOT specifies — pairs gt1→pred2 and records one identity switch. `motmetrics`
first re-establishes "gt1 → its previous hypothesis 1" for every pair still above threshold
(`motmetrics/mot.py:224–245`, "1. Try to re-establish tracks from previous correspondences") and *then*
solves the remainder; it therefore reports zero switches. That pre-pass is not in the
CLEAR-MOT paper. It biases MOTA **upward**, by exactly `ΔIDSW/n_gt`.

### 3.4 Tracking — real MOT17 `gt.txt`, clean predictions

Predictions = the pedestrian boxes translated 3 px (identity preserved), scored against the
pedestrian GT set. Only sequences with a non-zero delta are shown; **MOT17-04, -09, -10, -11,
-13 all give delta 0.0000 on every quantity**.

| sequence | quantity | ref | repo | delta | cause |
|---|---|---|---|---|---|
| 02 (18 581 rows) | MOTA | 99.9569 | 100.0000 | +0.0431 | 8 switches ⇒ 8/18581 |
| 02 | IDF1 | 99.8385 | 100.0000 | +0.1615 | same switches |
| 02 | IDSW | 8 | 0 | −8 | sticky pre-pass |
| 02 | HOTA | 86.5266 | 86.5266 | 0.0000 | identical algorithm |
| 02 | HOTA (TrackEval-exact) | 86.7233 | 86.5266 | −0.1967 | global-alignment weighting |
| 05 (6 917 rows) | MOTA | 99.9422 | 100.0000 | +0.0578 | 4 switches |
| 05 | IDF1 | 99.9711 | 100.0000 | +0.0289 | |
| 05 | IDSW | 4 | 0 | −4 | |
| 05 | HOTA (TrackEval-exact) | 91.3071 | 91.2724 | −0.0347 | |
| 04/09/10/11/13 | HOTA (TrackEval-exact) | — | — | 0.0000 | |

The GT filter is **correct** and I initially misread it: dropping `mark=0` rows plus
`class≠1` rows removes exactly the non-pedestrian rows (classes 2,3,4,5,7,8,9,10,11,12 —
verified per class: 02 drops 1 549×cls2, 1 559×cls4, 5 271×cls7, 1 200×cls8, 1 843×cls9;
04 drops 1 050×cls3, 11 550×cls4, 1 050×cls5, 4 798×cls7, 23 100×cls10, 18 900×cls11).
Every `class==1` row has `mark==1`, and **visibility is not filtered** (min visibility 0.00
survives on all sequences). So no partially-visible pedestrian is lost, and 11–56 % of the
file is correctly excluded as non-pedestrian. The defect is the *next* step: those rows are
dropped instead of becoming ignore regions.

### 3.5 Tracking — real MOT17, predictions that also fire on ignore regions

`ref_absorbed` = my implementation with MOTChallenge ignore-region absorption (a detection
matching a `mark=0`/non-pedestrian box at IoU ≥ 0.5 is neither TP nor FP). With the repo's
convention my reference returns **byte-identical** FP counts (11 422; 60 448; 1 096; 5 086;
4 611; 1 181; 8 560), so the column below is a convention gap, not an implementation gap.

| sequence | repo MOTA | ref MOTA (devkit, ignore absorbed) | delta | repo FP |
|---|---|---|---|---|
| MOT17-02 | 38.5286 | 98.7030 | −60.17 | 11 422 |
| MOT17-04 | **−27.1064** | 99.4428 | **−126.55** | 60 448 |
| MOT17-05 | 84.1550 | 99.8988 | −15.74 | 1 096 |
| MOT17-09 | 4.4883 | 99.6244 | −95.14 | 5 086 |
| MOT17-10 | 64.0860 | 100.0000 | −35.91 | 4 611 |
| MOT17-11 | 87.4841 | 100.0000 | −12.52 | 1 181 |
| MOT17-13 | 26.4731 | 99.4932 | −73.02 | 8 560 |

MOTA below −100 % on MOT17-04 is the shape of the failure: with 56 % of the file excluded
from GT and none of it treated as ignore, one false positive per excluded box is charged
against 47 557 real pedestrians. My `ref_absorbed` also carries 3–265 spurious FN in five of the seven sequences because
my absorption is the crude "drop the prediction" form rather than the devkit's
"match real GT first, then check ignore" — that only makes the gap look smaller.

---

## 4. Algorithm diff, line by line

`src/tadvc/metrics.py`:

| line | repo | ref | consequence |
|---|---|---|---|
| 68–72 `psnr` | `[B,C,H,W]` tensors, `data_range=1.0` default, casts back to input dtype | frames, `data_range=255` for uint8 | numerically equal if the caller normalises; **a uint8-scale caller silently loses 48 dB** (probe: 0.0 vs 48.13) |
| 86–115 `msssim` | means the cs/ssim maps over C,H,W per level, single product | exponentiates per channel, then channel mean | the 1.6e-4…3.5e-3 delta (§3.1) |
| 98–99 | `break` when `min(H,W) < 11` at level start | stops before downsampling below 22 | agrees on the number of scales for 16…224 px (checked) |
| 49–50 `_windows` | window clamped to `min(11,H,W)`, forced odd | window fixed at 11, raises if the frame is smaller | repo computes a *different* statistic for frames < 11 px; ref refuses |
| 57–58 `_blur` | reflect padding, full-size map | `'valid'` crop (Wang) | ~1e-4 residual |
| 105, 115 | `clamp_min(0.0)` on cs and the final term | ref clamps too (added during this audit) | without clamping, the fractional power of a negative cs is NaN |
| 118–123 `bits_to_bpp` | takes **bits** | takes bytes by default, `unit="bits"` explicit | a bytes-passing caller is 8× low, silently (0.0244 vs 0.1953) |
| 126–132 `kbps` | identical formula | identical | — |
| 140–151 `_curve` | requires strictly increasing rates, ≥4 points, finite | requires ≥4 points, non-zero rate, finite; no ordering requirement | repo raises where ref returns the same value |
| 161–177 `bd_rate` | `(int_b − int_a)/(hi−lo)` → `100·(10^avg−1)`, "positive = A better" | numerically identical, documented as "B's rate change" | **numbers agree exactly** |
| 180–191 `bd_psnr` | `(int_a − int_b)/(hi−lo)` | `(int_b − int_a)/(hi−lo)` | **sign flipped**; magnitude agrees |
| 145–146 | raises below 4 points | raises below 4 points | agree |
| 171–172 | rejects constant metric values | rejects constant abscissa | agree |
| 208–219 `spearman` | no reference counterpart | not implemented | unchecked |

`src/tadvc/tracker.py`:

| line | repo | ref | consequence |
|---|---|---|---|
| 86–113 `read_mot_txt` | returns `{}` for a missing file; defaults `class_ids=(1,)`, `conf_keep=1.0` | caller supplies rows | **silent empty dict** — §5 |
| 197–222 `evaluate_mot` | motmetrics `MOTAccumulator`, `dist>1−0.5 → nan`, then `create().compute(...)` | own CLEAR-MOT | see below |
| 208–209 | forbids sub-threshold pairs *before* the LAP | same (`order="pre"`) | agree — this is the CLEAR-MOT restricted-graph order, and the order matters (a hand-built 2×2 matrix gives TP=2 "pre" vs TP=1 "post") |
| motmetrics internals | sticky re-establish pass before the remainder LAP | plain LAP | **−8 / −4 switches**, +0.04…+0.16 MOTA/IDF1 on 02/05 |
| 201 | GT filtered to `class==1, conf≥1` | ref takes the GT set as given | correct (§3.4); no visibility filter in either |
| 201 | no ignore region for `mark==0` / other classes | `absorb_ignore` available | the −126 pt gap (§3.5) |
| 225–278 `hota` | own LAP per alpha on IoU, filter `iou ≥ alpha`; AssA `Σ(c·A)/TP` | same grid, same filter order, same AssA | **identical to 0.0000** |
| 234 | `arange(0.05,0.96,0.05)` → 19 thresholds | same | agree (and `arange(0.05,1.0001,…)` would wrongly give 20 — I hit that bug first) |
| 234–277 | no global-alignment weighting | optional `align=True` | ≤0.20 HOTA points |
| 262–274 | AssA denominator `max(union,1)`, union `= matched + (gt_len−matched) + (pred_len−matched)` | `max(1, gt_len + pred_len − c)` — algebraically the same | agree |
| 264–266 | `tp += len(matched_g)` | same | agree |
| 272 | weighted by `matched` count | `Σ(c·A)/TP` | agree (verified against TrackEval source) |
| 197–222 vs 225–278 | MOTA/IDF1 from motmetrics (sticky matching), HOTA from own plain LAP | one matcher for both | **the repo's two tracking numbers assume different association rules** |

---

## 5. Silent failure modes

Each returns a plausible-looking value instead of raising. All reproduced by
`reports/xcheck/degenerate_probe.py`.

| # | input | what comes back | why it is dangerous |
|---|---|---|---|
| 1 | `evaluate_mot` with a **missing** gt or pred path | `{'mota': nan, 'idf1': nan, ..., 'frames': 0.0}` | `read_mot_txt` returns `{}` for a non-existent file (`tracker.py:98–99`); a typo'd artefact path writes NaN into `results.json` with no warning |
| 2 | **empty** GT file, non-empty predictions | `mota: -inf`, `idf1: 0.0` | `-inf` is not valid JSON — `json.dumps` emits the non-standard `-Infinity` and strict readers reject the file |
| 3 | GT present, **zero** predictions | `mota: 0.0` | correct, not a defect |
| 4 | `read_mot_txt` on a **valid** prediction file with default args | `{}` | prediction files carry `score < 1` and class `-1`; the defaults `conf_keep=1.0, class_ids=(1,)` drop every row. `evaluate_mot` passes the right args (`class_ids=None, conf_keep=0.0`), so any *other* caller is silently scoring an empty file |
| 5 | `hota()` with empty or missing GT | `0.0` | a wrong path and a genuinely failing tracker are indistinguishable |
| 6 | `msssim` on frames < 11 px | `IndexError: list index out of range` (from `used[-1]` on an empty list) | crashes a results loop instead of refusing the input; the message names no file or size |
| 7 | `psnr` on 0…255 floats with the default `data_range=1.0` | 0.0 dB instead of 48.13 dB | a 48 dB error that looks like a plausible bad result |
| 8 | `bits_to_bpp(bytes)` | 8× low | the signature says `total_bits`; nothing checks the caller's unit |
| 9 | `psnr_float` over a batch containing one identical pair | `inf` | the batch mean is poisoned by a single perfect frame; `psnr()` also returns `inf` per element rather than flagging it |
| 10 | `bd_rate` with `<4` points, unsorted rates, no overlap, constant metric | raises `ValueError` | **not** a defect — the one family that fails loudly on every degenerate input |

Reference behaviour deliberately differs on 1, 4, 5 and 7: `tracking_scores` raises
`ValueError("no ground-truth rows")`; `bpp`/`psnr`/`bd_*` validate dimensions, units and
overlap. The reference also exposes `mean` (inf if any frame is identical) *and*
`mean_finite` (ignoring those frames) so the reporting choice is explicit.

---

## 6. Reference self-check

`reports/xcheck/ref_check.py` — **41/41 PASS**, exit 0. Cases with closed-form answers:

```
(a) identical predictions ................. MOTA=100.0000000000  IDF1=100.0000000000  HOTA=100.0000000000
(a) HOTA alpha grid ....................... 19 thresholds, 0.05..0.95
(b) every track dropped ................... MOTA=0  IDF1=0  HOTA=0   FN=60=n_gt
(c) identities swapped every frame ........ MOTA=5.0000  IDF1=50.0000  HOTA=57.7350 (<100)
(c)                                   DetA=100.0000  AssA=33.3333  (detector perfect, association not)
(d) one id shared by two people ........... IDF1=50.0000  HOTA=70.7107  MOTA=100.0000 (MOTA is id-blind)
(e) PSNR identical ........................ inf
(e) PSNR +30 offset ....................... 18.5883785143 == 10·log10(255²/900)
(h) bpp(1000 B, 64×64, 10) ................ 0.1953125
(h) kbps(1000 B, 10 f, 30 fps) ............ 24.0
(f) BD-rate(+1 dB, a=4) ................... −43.765867481 % == (10^(−1/4)−1)·100
(f) BD-PSNR(+1 dB) ........................ +1.0000000000 dB
(f) BD-rate(curve, curve) ................. 0.0
(g) degenerate inputs ..................... raise ValueError (6 cases)
(i) MS-SSIM(x,x) = 1.0, decreases with noise
(j) threshold before vs after the LAP ..... pre=[(0,0),(1,1)] vs post=[(0,1)]
```

Iterating to green exposed three bugs **in my own code**, all fixed and recorded here
because they are the same traps a reviewer should look for in the repo: (i) the BD integral's
sign (`pa−pb` instead of `pb−pa`, which reported **+33 %** for a curve needing 44 % *fewer*
bits); (ii) the HOTA grid `arange(0.05, 1.0001, 0.05)` producing 20 thresholds including an
impossible α=1.00; (iii) masking forbidden pairs with weight 0 instead of a prohibitive cost,
which silently degenerates `"pre"` back into `"post"`. A fourth error — the AssA weighting —
is documented in §1 and was corrected against TrackEval's source.

---

## 7. Exact commands

```bash
cd /home/noble-tran/xuanthao/AI-Compression-project

# reference self-validation (41 checks, closed-form answers)
.venv/bin/python reports/xcheck/ref_check.py                      # -> 41/41 PASS, exit 0

# head-to-head: synthetic tracking + image + BD + rate helpers
.venv/bin/python reports/xcheck/head2head.py

# head-to-head incl. the seven unique MOT17 gt.txt artefacts (ignore-region comparison)
.venv/bin/python reports/xcheck/head2head.py --real

# MS-SSIM gap decomposition (channel order vs boundary padding)
.venv/bin/python reports/xcheck/ms_diagnose.py

# silent-failure catalogue
.venv/bin/python reports/xcheck/degenerate_probe.py
```

Captured output: `reports/xcheck/{ref_check,head2head,ms_diagnose,degenerate_probe}.out`,
machine-readable deltas in `reports/xcheck/head2head.json`.

Files, all under `reports/xcheck/`:

| file | role |
|---|---|
| `ref_metrics.py` | independent implementation: `bpp`, `kbps`, `psnr`, `bd_rate`, `bd_psnr`, `ms_ssim`, `tracking_scores` (MOTA/IDF1/HOTA/FP/FN/IDSW), `match_iou`, `iou_matrix` |
| `ref_check.py` | 41 self-checks against closed-form answers |
| `head2head.py` | calls the repo on identical bytes, prints deltas |
| `ms_diagnose.py` | separates channel-order from boundary-padding in the MS-SSIM gap |
| `degenerate_probe.py` | degenerate-input behaviour of the repo entry points |
| `head2head.json` | every measured value |

---

## 8. Fix list, ordered by how much the number moves

1. **Ignore regions** (`tracker.py:201`): keep `mark==0` / non-pedestrian boxes as ignore
   regions and suppress matches to them before scoring. Worth up to **126 MOTA points** on
   the artefacts in this repo; without it every MOTA/IDF1/HOTA is only valid for a tracker
   that never fires on a bicycle, a reflection or a seated person.
2. **MS-SSIM channel order** (`metrics.py:101–115`): move the channel mean after the
   weighted product. Worth **0.0002–0.0035** MS-SSIM, always in the same direction.
3. **MOTA/IDF1 matching** (`tracker.py:197–222`): pick one association rule and say which.
   motmetrics' sticky pre-pass is worth 0.04–0.16 points on MOT17 and 25 points on a
   switch-heavy clip, and it is inconsistent with the repo's own HOTA matching.
4. **BD-PSNR sign** (`metrics.py:180–191`): document or align with `bd_rate`'s orientation
   so a caller cannot mix conventions — a silent 2× sign flip on every BD-PSNR claim.
5. **Silent returns** (`tracker.py:98–99, 201`): raise on a missing MOT file, raise when GT
   is empty, and make `read_mot_txt`'s defaults safe for prediction files.
