# Experiments and benchmark protocol

## Research question

Can a learned inter-frame codec discard redundant spatial-temporal background features while selectively retaining motion and residual information that matters to multi-object tracking?

## Proposed experimental stages

1. **Codec sanity check:** train on a small, legally obtained sequence subset; verify finite losses, reconstruction quality, and decreasing training objective.
2. **Rate-distortion:** sweep `lambda_rate` and plot estimated bpp against PSNR/MS-SSIM. Once an entropy coder exists, repeat using actual bitstream bytes; label proxy-rate results clearly.
3. **Task-aware training:** attach a frozen, version-pinned tracker and annotation adapter. Compare `lambda_task=0` against nonzero task weights. Confirm tracker parameters do not receive gradients while codec parameters do.
4. **Cross-dataset evaluation:** train and test using documented sequence splits on MOT17/MOT20 and Cityscapes Video/KITTI Tracking. Avoid sequence/frame leakage.
5. **Baselines:** evaluate libx265 low-latency/veryfast, DVC, Scale-Space Flow, and OpenDVC at matched frame size, frame rate, GOP, hardware, and downstream accuracy/quality operating points. Record exact versions and commands.

## Metrics

- **Rate:** bits per pixel (total encoded bits / number of coded pixels), kbps (actual bytes × 8 / duration), and encode/decode latency.
- **Visual:** PSNR and MS-SSIM on decoded frames.
- **Tracking/task:** MOTA, HOTA, IDF1, identity switches, and detection mAP@50 where the task/evaluator defines it. Use official benchmark tooling and report the tracker and thresholds.

Do not treat the prototype model's Laplace likelihood as an actual compressed file size. The current CLI's bpp is an estimated latent-rate proxy, not a deployable bitrate.

## Results template

| Dataset / split | Codec + version | Resolution / FPS / GOP | Actual kbps | Actual bpp | PSNR | MS-SSIM | MOTA | HOTA | IDF1 | Latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Reproducibility checklist

- [ ] Dataset release/version, license, split, sequence list, and preprocessing recorded.
- [ ] Codec/tracker commit and checkpoint hashes recorded.
- [ ] Input color space, resizing, frame sampling, GOP, and padding recorded.
- [ ] Actual bitstream bytes and timing measured on stated hardware.
- [ ] Official evaluation scripts and command lines included.
- [ ] Multiple seeds and uncertainty/variation reported.

## v2 protocol actually executed (Kaggle)

| item | value |
|---|---|
| data | MOT17 via Kaggle mirror `ahmedalycess/mot17-zip`; official labels from `motchallenge.net/data/MOT17Labels.zip` |
| resolution | 1024x576 (all methods; x265 encoded as yuv420p from the same PNG source) |
| train sequences | 02, 04, 10, 11, 13 (`train_seqs` in the run config) |
| eval sequences | 09, 05 as six 250-frame clips, clamped to the sequence length |
| GOP | 8 for the codec (first frame intra) and `-g 8 -keyint_min 8 -sc_threshold 0 -bf 0` for x265 |
| tracker | ultralytics YOLOv8s + `bytetrack.yaml`, conf 0.25, IoU 0.5, imgsz 640, re-instantiated per clip |
| rate | TA-DVC: entropy-model estimate. x265: measured file bytes. Reported in separate columns |
| seeds | `seed: 0`, recorded in every `results.json` |
| aggregation | mean and sample std across the six clips (not across frames) |

Known conventions that differ from the official devkit, stated so nobody reads the
numbers as leaderboard numbers:

* MOTA/IDF1 come from `motmetrics`, which re-establishes each GT object's previous
  hypothesis before solving the rest of the frame; that under-counts switches by
  0.04-0.16 on real MOT17 and by ~25 points on a constructed two-frame witness.
* MOT ignore regions (non-pedestrian classes, `mark == 0`) are handled by removing
  predictions that only answer them, not by the devkit's IIR ignore mechanism.
* HOTA uses the per-identity AssA of the TrackEval definition with frame-local
  matching; measured gap to TrackEval-exact is <= 0.2 points on real MOT17 GT.
* MS-SSIM averages the contrast-structure maps over channels+space before the
  weighted product; `pytorch_msssim` exponentiates per channel. Gap <= 3.5e-3.

## Geometry

Every sequence is scaled by height and padded on the right to 1024x576
(`data_mot.fit_aspect`): 1920x1080 lands exactly on 1024x576, while 640x480 (MOT17-05)
becomes 768x576 with 256 black columns instead of being stretched 33% horizontally.
x265 receives the same padded frames, so the comparison stays paired on identical pixels.
