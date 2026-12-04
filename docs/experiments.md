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
