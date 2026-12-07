import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tadvc.baselines import (
    decode_frames,
    encode_x265,
    quality_vs_source,
    x265_sweep,
)


def _have_libx265() -> bool:
    """True when the ffmpeg on PATH can encode H.265 via libx265."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "265" in out.stdout


HAS_X265 = _have_libx265()
needs_x265 = pytest.mark.skipif(not HAS_X265, reason="ffmpeg with libx265 not available")

HEIGHT, WIDTH, N_FRAMES = 64, 96, 9


@pytest.fixture()
def frames_dir(tmp_path: Path) -> Path:
    """9 frames, 96x64, numeric `000001.png` names, square moving left to right."""
    folder = tmp_path / "frames"
    folder.mkdir()
    for i in range(N_FRAMES):
        image = Image.new("RGB", (WIDTH, HEIGHT), (12, 12, 20))
        ImageDraw.Draw(image).rectangle(
            [i * 8, 20, i * 8 + 16, 36], fill=(230, 60 + i * 8, 40)
        )
        image.save(folder / f"{i + 1:06d}.png")
    return folder


def test_empty_folder_raises_file_not_found(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        encode_x265(empty, tmp_path / "out.mp4", crf=30)


def test_missing_folder_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        encode_x265(tmp_path / "nope", tmp_path / "out.mp4", crf=30)


@needs_x265
def test_encode_produces_file_with_matching_bpp(frames_dir: Path, tmp_path: Path):
    result = encode_x265(frames_dir, tmp_path / "c30.mp4", crf=30)
    assert result.path.is_file()
    assert result.n_bytes > 0
    assert result.n_frames == N_FRAMES
    assert (result.height, result.width) == (HEIGHT, WIDTH)
    assert result.bpp == pytest.approx(
        result.n_bytes * 8 / (HEIGHT * WIDTH * N_FRAMES), rel=1e-9
    )
    assert result.kbps == pytest.approx(result.n_bytes * 8 / 1000 / (N_FRAMES / 30), rel=1e-9)


@needs_x265
def test_lower_crf_gives_larger_file(frames_dir: Path, tmp_path: Path):
    low = encode_x265(frames_dir, tmp_path / "c18.mp4", crf=18)
    high = encode_x265(frames_dir, tmp_path / "c45.mp4", crf=45)
    assert low.n_bytes > high.n_bytes


@needs_x265
def test_decode_frames_shape_and_range(frames_dir: Path, tmp_path: Path):
    result = encode_x265(frames_dir, tmp_path / "c30.mp4", crf=30)
    decoded = decode_frames(result.path, image_size=(HEIGHT, WIDTH))
    assert decoded.shape == (N_FRAMES, 3, HEIGHT, WIDTH)
    assert float(decoded.min()) >= 0.0 and float(decoded.max()) <= 1.0


@needs_x265
def test_decode_frames_reads_size_from_stream(frames_dir: Path, tmp_path: Path):
    result = encode_x265(frames_dir, tmp_path / "c30.mp4", crf=30)
    decoded = decode_frames(result.path)
    assert decoded.shape == (N_FRAMES, 3, HEIGHT, WIDTH)


@needs_x265
def test_quality_vs_source_returns_finite_psnr(frames_dir: Path, tmp_path: Path):
    result = encode_x265(frames_dir, tmp_path / "c30.mp4", crf=30)
    scores = quality_vs_source(frames_dir, result.path, (HEIGHT, WIDTH))
    assert set(scores) == {"psnr", "msssim", "n_frames"}
    assert scores["n_frames"] == N_FRAMES
    assert 0.0 < scores["psnr"] < 100.0


@needs_x265
def test_x265_sweep_returns_one_file_per_crf(frames_dir: Path, tmp_path: Path):
    results = x265_sweep(frames_dir, [40, 30, 20], tmp_path / "sweep")
    assert [r.crf for r in results] == [40, 30, 20]
    assert len({r.path for r in results}) == 3
    assert all(r.path.is_file() and r.n_bytes > 0 for r in results)
