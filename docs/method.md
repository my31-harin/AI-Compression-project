# Method and design notes

## Prototype data flow

For each frame, the codec predicts a two-channel flow field from the current input and previous reconstructed reference. It warps the reference, encodes the prediction residual with a learned analysis transform, quantizes latents, and synthesizes a residual added to the prediction. The first frame uses a zero reference and therefore acts as an intra frame in this prototype.

During training, additive uniform noise approximates quantization and provides gradients. Evaluation uses rounding. The rate term is a factorized Laplace likelihood proxy over the quantized motion and residual latents. It is useful for early ablations, but is not entropy coding and must not be presented as measured bitrate.

## Task-aware objective

`rate_distortion_task_loss` combines estimated rate, pixel MSE, and an optional caller-provided task loss. Plug in an annotation-aware tracker loss through `task_loss_fn`; the function should consume reconstructed clips and targets. Freeze tracker parameters, but do not wrap its forward pass in `torch.no_grad()` if the task objective must backpropagate to reconstructed pixels.

## Extension points

- Replace `MotionEstimator` with a scale-space flow or feature-space motion-compensation backbone.
- Replace scalar Laplace scales with context-conditioned entropy models and a real coder.
- Replace MSE with MS-SSIM or a multi-scale perceptual loss.
- Implement tracker-specific training/evaluation adapters separately from codec internals.
