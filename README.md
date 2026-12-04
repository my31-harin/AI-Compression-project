# Task-Aware Deep Video Compression (TA-DVC)

Research starter for task-aware learned video compression in autonomous-driving and aerial-video settings. The project studies whether a video codec can spend fewer bits on visually redundant background content while retaining the information needed by a frozen downstream perception model, particularly multi-object tracking.

> **Status:** research prototype scaffold. The included codec and rate estimates are differentiable experiments, **not** a production entropy coder or a benchmark result. The proposed 30–50% bitrate reduction is a research target, not a result claimed by this repository. Compare only after measuring actual encoded bytes and evaluating the same tracker, data split, and operating conditions for every baseline.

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
