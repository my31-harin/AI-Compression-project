# Exported results

_From `run_intra_long` (post-fix codec, 4000 iterations, frozen CompressAI I-frames, 5 qsteps, 6 x265 CRFs, 3 clips)._

| artifact | what it is |
|---|---|
| `results-run_intra_long.csv` | 36 rows: one per (method, point, clip) with bpp/PSNR/MS-SSIM/MOTA/IDF1/HOTA/FP/FN/IDSW |
| `paired-run_intra_long.md` | paired per-clip deltas vs x265 and vs raw, with 95% CI and sign test |
| `fpfn-table.md` | MOTA decomposition: FP/FN implied by the identity vs FP/FN logged by the run |
| `../docs/figures/tracking-vs-bpp.png` | MOTA/HOTA/IDF1 against bpp, mean ± per-clip sd |

## Means over the three clips

| method | point | bpp | PSNR | MOTA | HOTA |
|---|---|---:|---:|---:|---:|
| TA-DVC | q=0.5 | 0.1132 | 22.70 | 32.20 | 41.55 |
| TA-DVC | q=1.0 | 0.0842 | 22.62 | 30.86 | 40.39 |
| TA-DVC | q=1.5 | 0.0756 | 22.54 | 31.21 | 39.96 |
| TA-DVC | q=2.5 | 0.0660 | 22.39 | 30.79 | 38.36 |
| TA-DVC | q=4.0 | 0.0549 | 22.20 | 30.69 | 38.89 |
| x265 | CRF 24 | 0.1615 | — | 30.83 | 45.31 |
| x265 | CRF 28 | 0.1004 | — | 31.22 | 44.75 |
| x265 | CRF 32 | 0.0636 | — | 31.07 | 45.42 |
| x265 | CRF 36 | 0.0403 | — | 33.49 | 44.20 |
| x265 | CRF 40 | 0.0255 | — | 31.04 | 43.03 |
| x265 | CRF 44 | 0.0159 | — | 33.24 | 40.91 |
| raw | — | — | — | 31.69 | 45.84 |
