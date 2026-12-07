# Task-Aware Deep Video Compression (TA-DVC)

Research starter for task-aware learned video compression in autonomous-driving and aerial-video settings. The project studies whether a video codec can spend fewer bits on visually redundant background content while retaining the information needed by a frozen downstream perception model, particularly multi-object tracking.

> **Status:** v2 codec + evaluation pipeline. `docs/future-work.md` defines the post-mid-term
> experiments and the deviations that remain (proxy rate, self-coded I-frame); `docs/results.md`
> carries whatever the runs actually produced. Everything below the fold is the v1 scaffold note.
>
> **v1 scaffold note:** The included codec and rate estimates are differentiable experiments, **not** a production entropy coder or a benchmark result. The proposed 30–50% bitrate reduction is a research target, not a result claimed by this repository. Compare only after measuring actual encoded bytes and evaluating the same tracker, data split, and operating conditions for every baseline.

## Research objective

Optimize rate, visual quality, and downstream task performance together:

\[
L = R(\hat m_t) + R(\hat y_t) + \lambda_{vis}D_{vis}(x_t, x'_t)
    + \lambda_{task}L_{task}(f_{track}(x'_{t-k:t}), y_t)
\]

Here, `m` denotes motion information, `y` denotes residual latents, `D_vis` is a visual distortion term, and the optional task loss is computed through a frozen tracker. The tracker weights stay frozen; gradients through its input can still train the codec when the selected tracker/loss supports them.

## What is included

- A compact PyTorch inter-frame prototype: learned optical-flow prediction, reference warping, residual analysis/synthesis, quantization, and a differentiable Laplace rate estimate.
- Rate-distortion-task loss utilities (MSE or MS-SSIM-style extension point, plus a tracker-loss callback).
- A video-folder dataset for frame sequences and a frozen-module wrapper for downstream models.
- Reproducible configuration, command-line training/evaluation entry points, metric helpers, and unit tests.
- Experiment and benchmark guidance for MOT17/MOT20, Cityscapes Video, and KITTI Tracking, with H.265 and learned-codec comparisons.


## Route B (hybrid) — codec kept, task awareness after decoding

A second, orthogonal line to the learned codec: keep HEVC/x265 as the deliverable bitstream, spend encoder effort on configuration and AQ, and put the task-aware component **after** the decoder, where it costs no rate. Measured on MOT17 with a frozen YOLOv8s + ByteTrack.

```
notebooks/tad_hybrid_mot17.ipynb     measurement harness + all three layers (resumable CSV per clip)
notebooks/pipeline_1024.py           self-contained Colab runner (6 clips at 576x1024)
notebooks/sweep_v2.py                confidence-threshold sweep on stored tracker output
notebooks/vis_two_clips.py           per-frame figures for one winning and one losing clip
results/*.csv                        every measured point (768p 5-clip, 1024p 6-clip, sweeps)
reports/final-report.docx|.md        final write-up (8 sections, negative results included)
reports/compare-3-rounds.md          three pipeline generations on one protocol
reports/deck-audit.md                audit of the final slide deck against the raw results
reports/figs/                        curves, per-frame traces, baseline chart
reports/*.pptx                       result deck and final deck with figures
```

Headline numbers (5 clips: 05@1, 05@301, 09@1, 09@151, 02@1):

| | bpp | PSNR | HOTA | Recall | Track-AP50 |
|---|---:|---:|---:|---:|---:|
| x265 tuned · CRF 38 | 0.031 | 30.28 | 43.23 | 49.79 | 48.05 |
| + restorer (0 extra bits) | 0.031 | 29.79 | 43.64 | **53.65** | **50.71** |

Two claims this line supports and two it does not:

- Supported: encoder configuration alone saves 9.5–12.7% bpp at equal CRF (576×768); a 0.71 M-parameter decoder restorer adds +3.8 Recall and +2.7 Track-AP50 at unchanged bitrate.
- Not supported: HOTA gains (mean +0.4…+0.6, positive on 2/5 clips, inside training noise); any stability claim — five clips from three sequences, confidence intervals are indicative.

Encoder-side ROI was implemented three ways (background blur, two-stream plate, per-frame QP map + AQ) and **none** of them reduced rate at matched tracking quality; see `reports/final-report.md` §4.4 and §5 for the numbers and the reasons.

## Quick start

Python 3.10+ is recommended. Install PyTorch appropriate for your CPU/CUDA setup first, then install this project:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Run the tests and inspect available commands:

```bash
pytest
 tadv c --help
```

The second command above should be typed without the space: `tadvc --help`.

Prepare a folder dataset with one directory per sequence, containing RGB frames in temporal order:

```text
data/my_dataset/
  sequence_000/
    000001.jpg
    000002.jpg
  sequence_001/
    000001.png
```

Run a small prototype experiment:

```bash
tadvc train --data data/my_dataset --config configs/default.yaml --output runs/experiment-001

tadvc evaluate --data data/my_dataset --checkpoint runs/experiment-001/checkpoint.pt --config configs/default.yaml
```

The starter evaluator reports reconstruction distortion and estimated bpp. It does not report MOTA/HOTA unless a compatible tracker/evaluator and annotations are integrated. See [`docs/experiments.md`](docs/experiments.md) before interpreting results.

## Repository map

```text
src/tadvc/          Codec, losses, data, metrics, trainer, CLI
configs/            Experiment defaults
scripts/            Convenience wrappers
 tests/              Unit tests
 docs/               Method, data, and evaluation notes
```

## v2 pipeline (what the future-work runs use)

```text
src/tadvc/entropy.py     factorized prior + scale hyperprior, discretized-Laplace rate
src/tadvc/motion.py      frozen RAFT-small flow, motion coded at 1/4 res with its own hyperprior
src/tadvc/gate.py        importance gate predicted from the reference frame only
src/tadvc/codec.py       TADVCCodec: GOP=8, gated residual coding, rate/quality split
src/tadvc/losses.py      L = R + lambda_vis*D + lambda_task*L_task + lambda_gate*L_gate
src/tadvc/tracker.py     frozen YOLOv8s distillation loss, ByteTrack eval, MOTA/IDF1/HOTA
src/tadvc/data_mot.py    MOT17/MOT20 clips, GT scaling, object masks
src/tadvc/baselines.py   x265 anchors through ffmpeg (GOP 8, low-latency)
kernels/tadvc/run.py     Kaggle stages: prep | smoke | rate | run | mot20
scripts/kaggle_push.sh   publish code dataset, inline config, push, poll, fetch output
scripts/collect_results.py  turn run artefacts into the report tables
scripts/explain_mota.py     decompose MOTA into detections / misses / false positives
scripts/paired_analysis.py  per-clip paired deltas + sign test (not a difference of means)
scripts/plot_curves.py      tracking metric vs bpp, x265 sweep included

docs/future-work.md   questions, design, deviations, changelog of audit fixes
docs/results.md       what the Kaggle runs actually produced (pre- and post-fix)
docs/anomaly-mota.md  why MOTA can beat the raw-video baseline, with the arithmetic
docs/code-review-response.md  the four review points, each with a probe and a verdict
docs/figures/         tracking-vs-bpp.png (regenerate with scripts/plot_curves.py)
reports/xcheck-*.md   three independent audits + the summary of what they changed
```

Run it:

```bash
python -m pytest -q                       # 63 offline tests
scripts/kaggle_package.sh                 # publish src/tadvc as the Kaggle code dataset
scripts/kaggle_push.sh smoke              # GPU smoke: train, encode, track, score
scripts/kaggle_push.sh rate               # rate-control diagnostics
scripts/kaggle_push.sh run configs/kaggle/run_gate_task.json
python scripts/collect_results.py         # regenerate the results tables
```

## Current limitations and research TODOs

1. Replace the prototype Laplace rate proxy with a learned entropy model and a real arithmetic/range coder; report actual file sizes and decoding speed.
2. Add intra-frame coding, GOP/keyframe policy, causal bitstream syntax, and robust packet-loss handling.
3. Integrate a pinned, reproducible tracker (for example ByteTrack) and differentiable task supervision or a carefully specified surrogate. Keep tracker weights frozen and verify whether gradients can pass through its preprocessing/postprocessing.
4. Add annotation adapters and official evaluation for MOTChallenge, Cityscapes, and KITTI; report MOTA, HOTA, IDF1, mAP@50 where applicable, PSNR, MS-SSIM, bpp, kbps, latency, and memory.
5. Compare against libx265 low-latency/veryfast and named neural codecs under matched resolution, frame rate, GOP, quality/accuracy operating points, and hardware.
6. Run multiple seeds and rate-distortion-task curves. Do not infer a 30–50% gain from estimated latent rates alone.

## Reproducibility

Record the dataset version and sequence split, frame sampling, resolution, color conversion, tracker/checkpoint hash, codec configuration, PyTorch/CUDA versions, random seed, actual bitstream size, and evaluation command. Do not commit datasets, model weights, or generated experiment artifacts.

## License

MIT. See [`LICENSE`](LICENSE).

## Citation

This repository is a course-project implementation scaffold. Add a citation here if a paper or formal technical report is published.
