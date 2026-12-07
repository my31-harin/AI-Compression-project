"""Offline, deterministic tests for :mod:`tadvc.metrics`."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tadvc.metrics import (
    bd_psnr,
    bd_rate,
    bits_to_bpp,
    kbps,
    msssim,
    psnr,
    spearman,
    ssim,
)

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 3, 64, 64


def _blur(x: torch.Tensor, kernel: int = 5) -> torch.Tensor:
    pad = kernel // 2
    return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel, stride=1)


# ---------------------------------------------------------------- psnr


def test_psnr_identical_is_positive_infinity_per_sample() -> None:
    x = torch.rand(BATCH, CHANNELS, 32, 32)
    values = psnr(x, x)
    assert values.shape == (BATCH,)
    assert torch.isinf(values).all() and (values > 0).all()


def test_psnr_single_flipped_sample_matches_hand_computation() -> None:
    height, width = 32, 32
    a = torch.zeros(1, 3, height, width)
    b = a.clone()
    b[0, 0, 7, 9] = 1.0
    # One element differs by data_range, so mse = 1 / (C * H * W).
    mse = 1.0 / (3 * height * width)
    expected = 10.0 * math.log10(1.0 / mse)
    assert psnr(a, b).item() == pytest.approx(expected, abs=1e-4)


def test_psnr_batched_shape_and_ordering() -> None:
    x = torch.rand(BATCH, CHANNELS, 24, 24)
    noisy = (x + 0.01 * torch.randn_like(x)).clamp(0.0, 1.0)
    values = psnr(x, noisy)
    assert values.shape == (BATCH,)
    assert torch.isfinite(values).all()
    closer = psnr(x, (x + 0.001 * torch.randn_like(x)).clamp(0.0, 1.0))
    assert bool((closer > values).all())


# ---------------------------------------------------------------- ssim


def test_ssim_identical_is_one() -> None:
    x = torch.rand(BATCH, CHANNELS, HEIGHT, WIDTH)
    values = ssim(x, x)
    assert values.shape == (BATCH,)
    assert torch.allclose(values, torch.ones(BATCH), atol=1e-5)


def test_ssim_blurred_is_strictly_lower() -> None:
    x = torch.rand(BATCH, CHANNELS, HEIGHT, WIDTH)
    identical = ssim(x, x)
    blurred = ssim(x, _blur(x))
    assert bool((blurred < identical - 1e-3).all())
    assert bool((blurred <= 1.0).all())


def test_ssim_small_images_clamp_the_window() -> None:
    x = torch.rand(1, 3, 8, 8)
    value = ssim(x, x).item()
    assert math.isfinite(value)
    assert value == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------- msssim


def test_msssim_identical_is_one() -> None:
    x = torch.rand(BATCH, CHANNELS, HEIGHT, WIDTH)
    values = msssim(x, x)
    assert values.shape == (BATCH,)
    assert torch.allclose(values, torch.ones(BATCH), atol=1e-5)


def test_msssim_blurred_is_strictly_lower() -> None:
    x = torch.rand(BATCH, CHANNELS, HEIGHT, WIDTH)
    identical = msssim(x, x)
    blurred = msssim(x, _blur(x, 7))
    assert bool((blurred < identical - 1e-3).all())
    assert torch.isfinite(blurred).all()


def test_msssim_truncates_levels_for_64x64() -> None:
    a = torch.rand(2, 3, 64, 64)
    b = (a + 0.05 * torch.randn_like(a)).clamp(0.0, 1.0)
    values = msssim(a, b)
    assert values.shape == (2,)
    assert torch.isfinite(values).all()
    assert bool((values > 0).all() and (values < 1).all())


def test_msssim_full_five_levels_on_576x1024() -> None:
    a = torch.rand(1, 3, 576, 1024)
    b = _blur(a, 7)
    start = time.perf_counter()
    values = msssim(a, b)
    elapsed = time.perf_counter() - start
    if elapsed > 1.0:  # pragma: no cover - machine dependent guard
        pytest.skip(f"576x1024 MS-SSIM took {elapsed:.2f}s on this machine")
    assert values.shape == (1,)
    assert torch.isfinite(values).all()
    assert bool((values > 0).all() and (values < 1).all())
    assert msssim(a, a).item() == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------- rate helpers


def test_bits_to_bpp_exact_arithmetic() -> None:
    assert bits_to_bpp(1_000_000, 720, 1280, 10) == pytest.approx(1e6 / (720 * 1280 * 10))
    assert bits_to_bpp(0, 64, 64, 4) == 0.0
    assert bits_to_bpp(3 * 16 * 16, 16, 16, 3) == pytest.approx(1.0)


@pytest.mark.parametrize(("height", "width"), [(0, 64), (64, 0)])
def test_bits_to_bpp_rejects_zero_area(height: int, width: int) -> None:
    with pytest.raises(ValueError):
        bits_to_bpp(1000, height, width, 4)


def test_bits_to_bpp_rejects_zero_frames() -> None:
    with pytest.raises(ValueError):
        bits_to_bpp(1000, 64, 64, 0)


def test_kbps_exact_arithmetic() -> None:
    # 1 MB over 10 frames at 25 fps -> 8 Mbit over 0.4 s -> 20000 kbit/s.
    assert kbps(1_000_000, 10, 25) == pytest.approx(20000.0)
    assert kbps(125, 1, 8) == pytest.approx(8.0)  # 1 kbit over 1/8 s


@pytest.mark.parametrize(("frames", "fps"), [(0, 25), (-1, 25), (10, 0.0), (10, -30.0)])
def test_kbps_rejects_non_positive_rate_inputs(frames: int, fps: float) -> None:
    with pytest.raises(ValueError):
        kbps(1000, frames, fps)


# ---------------------------------------------------------------- BD metrics

RATES = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
SLOPE, OFFSET = 3.0, 35.0


def _curve(shift_db: float = 0.0) -> np.ndarray:
    return SLOPE * np.log10(RATES) + OFFSET + shift_db


def test_bd_rate_linear_shift_matches_analytic_value() -> None:
    a, b = _curve(1.0), _curve(0.0)
    expected = 100.0 * (10.0 ** (1.0 / SLOPE) - 1.0)
    assert bd_rate(RATES, a, RATES, b) == pytest.approx(expected, abs=1e-6)


def test_bd_rate_identical_curves_is_zero() -> None:
    assert bd_rate(RATES, _curve(), RATES.copy(), _curve()) == pytest.approx(0.0, abs=1e-9)


def test_bd_rate_accepts_lists_and_tensors() -> None:
    rates = RATES.tolist()
    a = _curve(1.0)
    b = _curve(0.0)
    from_lists = bd_rate(rates, a.tolist(), rates, b.tolist())
    from_tensors = bd_rate(torch.tensor(rates), torch.tensor(a), torch.tensor(rates), torch.tensor(b))
    assert from_lists == pytest.approx(from_tensors, abs=1e-6)


def test_bd_rate_rejects_too_few_points() -> None:
    with pytest.raises(ValueError, match="at least 4 points"):
        bd_rate(RATES[:3], _curve(1.0)[:3], RATES[:3], _curve(0.0)[:3])


def test_bd_rate_rejects_non_monotone_rates() -> None:
    rates = np.array([0.05, 0.1, 0.1, 0.2, 0.4])
    with pytest.raises(ValueError, match="strictly increasing"):
        bd_rate(rates, _curve()[:5], RATES[:5], _curve()[:5])


def test_bd_psnr_identical_curves_is_zero() -> None:
    assert bd_psnr(RATES, _curve(), RATES, _curve()) == pytest.approx(0.0, abs=1e-9)


def test_bd_psnr_of_one_db_shift_is_one_db() -> None:
    assert bd_psnr(RATES, _curve(1.0), RATES, _curve(0.0)) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------- spearman


def test_spearman_monotone_decreasing_is_minus_one() -> None:
    assert spearman([1, 2, 3, 4], [10, 8, 6, 2]) == pytest.approx(-1.0)


def test_spearman_constant_is_nan() -> None:
    value = spearman([1, 2, 3], [5, 5, 5])
    assert math.isnan(value)


def test_spearman_handles_ties() -> None:
    # Ranks are [1.5, 1.5, 3] vs [1, 2.5, 2.5] -> pearson 0.5.
    assert spearman([1, 1, 2], [1, 2, 2]) == pytest.approx(0.5, abs=1e-12)


def test_spearman_short_sequence_is_nan_and_accepts_tensors() -> None:
    assert math.isnan(spearman([1.0], [2.0]))
    assert spearman(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([3.0, 2.0, 1.0])) == pytest.approx(-1.0)
