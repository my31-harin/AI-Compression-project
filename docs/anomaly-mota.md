# Why MOTA can exceed the raw-video baseline (and how much it should worry you)

The anomaly: on MOT17-09@1, TA-DVC at q=0.5 scores **MOTA 51.67** while the *uncompressed*
video scores **37.26**. Compression cannot add information, so either the metric or the
protocol is doing something. It is the metric, and the reason is that MOTA pays for
precision and charges for recall at a fixed detector threshold.

Regenerate this table with `python scripts/explain_mota.py` (reads the archived kernel
logs in `runs/kaggle/logs/`, GT counts from the official `MOT17Labels.zip`).

## The identity

```
MOTA = 1 − (FN + FP + IDSW) / N_gt
```

With `N_gt` the number of scored pedestrian boxes in the clip and `det` the number of
detections the tracker emitted:

```
FN + FP + IDSW = (1 − MOTA)·N_gt
FP = det − TP        FN = N_gt − TP
⇒ TP = (N_gt + det − (1 − MOTA)·N_gt) / 2
```

IDSW is folded into the residual, so the FP/FN columns below are **implied**, not logged
(runs made after the `FP=`/`FN=`/`IDSW=` logging change print them exactly, and the new
`run_intra_long` kernel does).

## MOT17-09@1, N_gt = 1645 boxes, 14 identities

| method | detections | TP* | FP* | FN* | precision* | recall* | MOTA | IDF1 | HOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw video | 1982 | 1297 | **685** | 348 | 0.655 | 0.789 | 37.26 | 60.42 | **49.73** |
| TA-DVC q=0.5 (gate+task) | 1344 | 1097 | **247** | 548 | 0.816 | 0.667 | **51.67** | 62.24 | 45.26 |
| TA-DVC q=1.5 | 1131 | 891 | 240 | 754 | 0.788 | 0.542 | 39.57 | 53.11 | 37.44 |
| TA-DVC q=4.0 | 143 | 102 | 41 | 1543 | 0.713 | 0.062 | 3.71 | 8.28 | 6.61 |
| x265 CRF 28 | 1871 | 1241 | 630 | 404 | 0.664 | 0.755 | 37.20 | 61.49 | 49.73 |
| x265 CRF 44 | 1412 | 1045 | 367 | 600 | 0.740 | 0.635 | 41.22 | 59.79 | 44.50 |

## Reading it

1. **The detector is the noisy part, not the codec.** On raw frames ByteTrack at
   `conf=0.25` emits 1982 boxes for 1645 objects — precision 0.66. 337 of those are
   pure false positives. Compression acts as a mild denoiser: at q=0.5 the same tracker
   emits 1344 boxes, precision rises to 0.82, and FP drops by 438 while FN rises by 200.
   MOTA counts `FP + FN`, so a large FP drop with a smaller FN rise is a MOTA *gain* —
   exactly what the table shows.
2. **The identity metrics disagree, which is the tell.** IDF1 barely moves (60.4 → 62.2)
   and HOTA *falls* (49.7 → 45.3) because HOTA is the geometric mean of detection and
   association accuracy, and the codec loses a third of the recall. A method that truly
   preserved the task would raise all three.
3. **x265 shows the same shape.** CRF 44 on the same clip: FP 367, FN 600, MOTA 41.2
   (above raw) and HOTA 44.5 (below raw). So this is a property of the
   metric + threshold + frame statistics, not of the learned codec.
4. **The 05@1 clip confirms the mechanism at the other extreme.** Raw: precision 0.558,
   recall 0.532, MOTA 11.14, HOTA 38.43. TA-DVC q=0.5 (gate+task): TP 621 of 903
   detections, precision 0.688, recall 0.368, FP 282 (raw: 710), FN 1066 (raw: 790),
   MOTA 20.04, HOTA 35.88. MOTA rises while HOTA falls — the metric is measuring "how few
   boxes did you emit", not "did you keep the objects".

## What this means for the credibility of the other numbers

* **MOTA alone is not usable as the task metric here.** Every comparison in
  `results.md` therefore also reports IDF1 and HOTA, and the ablation conclusion rests on
  the fact that none of the three separates the configurations beyond clip noise.
* **The anomaly does not favour TA-DVC.** At matched precision/recall the learned codec
  is behind x265 on every clip; the MOTA > raw result is available to x265 too (CRF 44
  gets it), so it cannot be read as evidence for the codec.
* **The single conf threshold is the real culprit.** One fixed `conf=0.25`, no low-score
  track recovery, cold start at frame 1. Fixing that (per-method confidence sweep, score
  calibration, or reporting AP-style curves) would remove the artefact; it is listed as
  future work rather than patched silently, because it changes every number in the
  report.
* **What would invalidate the explanation.** If the exact logged `FP/FN/IDSW` (next run)
  disagreed with the implied values by more than a few percent, the residual would be
  larger than the effect and this note would have to be withdrawn. The `run_intra_long`
  kernel prints them per clip for that check.
