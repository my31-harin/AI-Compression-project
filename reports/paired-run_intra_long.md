## run_intra_long

### tadvc − x265 at 0.0581 bpp

| clip | bpp | ΔMOTA | ΔIDF1 | ΔHOTA |
|---|---:|---:|---:|---:|
| MOT17-05@1 | 0.0925 | +3.21 | -1.32 | -1.72 |
| MOT17-09@1 | 0.0858 | -1.07 | -2.94 | -4.81 |
| MOT17-09@251 | 0.0581 | -1.79 | -7.40 | -6.68 |

- ΔMOTA: mean +0.11 ± 3.06 (95% CI), median -1.07, 1/3 clips positive, sign-test p=1.000
- ΔIDF1: mean -3.89 ± 3.56 (95% CI), median -2.94, 0/3 clips positive, sign-test p=0.250
- ΔHOTA: mean -4.40 ± 2.83 (95% CI), median -4.81, 0/3 clips positive, sign-test p=0.250

### tadvc − raw at the codec operating points (raw has no bitrate)

| clip | bpp | ΔMOTA | ΔIDF1 | ΔHOTA |
|---|---:|---:|---:|---:|
| MOT17-05@1 | 0.0979 | +2.78 | -1.77 | -1.96 |
| MOT17-09@1 | 0.0764 | -0.85 | -2.81 | -5.40 |
| MOT17-09@251 | 0.0525 | -3.39 | -11.50 | -10.29 |

- ΔMOTA: mean -0.49 ± 3.51 (95% CI), median -0.85, 1/3 clips positive, sign-test p=1.000
- ΔIDF1: mean -5.36 ± 6.05 (95% CI), median -2.81, 0/3 clips positive, sign-test p=0.250
- ΔHOTA: mean -5.88 ± 4.74 (95% CI), median -5.40, 0/3 clips positive, sign-test p=0.250

