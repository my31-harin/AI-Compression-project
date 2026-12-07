import torch

from tadvc.losses import rate_distortion_task_loss
from tadvc.metrics import psnr
from tadvc.model import TADVC
from tadvc.modules import warp


def test_codec_sequence_shapes_and_finite_rate():
    model = TADVC(latent_channels=8, hidden_channels=16)
    model.eval()
    clip = torch.rand(1, 2, 3, 32, 48)
    reconstructed, rate = model.encode_sequence(clip)
    assert reconstructed.shape == clip.shape
    assert torch.isfinite(rate)
    assert rate.item() > 0
    assert reconstructed.min() >= 0 and reconstructed.max() <= 1


def test_codec_loss_backpropagates():
    model = TADVC(latent_channels=8, hidden_channels=16)
    clip = torch.rand(1, 2, 3, 32, 32)
    reconstructed, rate = model.encode_sequence(clip)
    losses = rate_distortion_task_loss(rate, clip, reconstructed)
    losses["total"].backward()
    assert model.analysis.network[0][0].weight.grad is not None


def test_task_loss_requires_callback_when_enabled():
    image = torch.rand(1, 3, 8, 8)
    try:
        rate_distortion_task_loss(torch.tensor(1.0), image, image, lambda_task=1.0)
    except ValueError as error:
        assert "task_loss_fn" in str(error)
    else:
        raise AssertionError("expected a missing task callback to fail")


def test_psnr_identical_images_is_finite_and_high():
    image = torch.rand(1, 3, 16, 16)
    assert psnr(image, image).item() > 100


def test_warp_zero_flow_is_identity():
    image = torch.rand(1, 3, 8, 12)
    flow = torch.zeros(1, 2, 8, 12)
    assert torch.allclose(warp(image, flow), image, atol=1e-6)
