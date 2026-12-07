"""MOT17/MOT20 sequence discovery, clip loading and mask helpers (torch/PIL/numpy only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
GT_CANDIDATES = ("gt/gt.txt", "gt.txt", "det/gt.txt")


@dataclass
class MotClip:
    """One clip: ``frames`` [T,3,H,W] RGB in [0,1]; per-frame ``boxes`` [N,4] xywh pixels,
    ``ids``/``classes`` [N] int64, ``vis`` [N] float32; ``orig_size`` source (W, H)."""

    seq: str
    frames: Tensor
    boxes: list[Tensor]
    ids: list[Tensor]
    classes: list[Tensor]
    vis: list[Tensor]
    orig_size: tuple[int, int]


def _is_sequence(path: Path) -> bool:
    return (path / "img1").is_dir() and any((path / name).is_file() for name in GT_CANDIDATES)


def _frame_paths(seq_dir: Path) -> list[Path]:
    paths = [p for p in (seq_dir / "img1").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(paths, key=lambda p: (0, int(p.stem), "") if p.stem.isdigit() else (1, 0, p.stem))


def find_sequences(
    root: str | Path, dataset: str = "MOT17", split: str = "train"
) -> dict[str, Path]:
    """Discover sequence dirs anywhere below ``root`` (arbitrary nesting).

    The scan starts at ``root/<dataset>/<split>`` or ``root/<split>`` when that exists;
    dirs without ``img1`` are skipped and GT may be at ``<seq>/gt.txt`` or
    ``<seq>/det/gt.txt``. Returns ``{seq_name: seq_dir}`` sorted by path.
    """
    root = Path(root)
    root = next((p for p in (root / dataset / split, root / split) if p.is_dir()), root)
    sequences: dict[str, Path] = {}
    for seq_dir in sorted(p for p in root.rglob("*") if _is_sequence(p)):
        sequences.setdefault(seq_dir.name, seq_dir)
    prefixed = {name: path for name, path in sequences.items() if name.startswith(f"{dataset}-")}
    return prefixed or sequences


def load_frames(seq_dir: str | Path, indices: list[int], image_size: tuple[int, int]) -> Tensor:
    """Load only the requested frame indices as ``[len,3,H,W]`` float32 in ``[0,1]``."""
    paths = _frame_paths(Path(seq_dir))
    if not paths:
        raise ValueError(f"no frames found in {Path(seq_dir) / 'img1'}")
    frames = []
    for index in indices:
        with Image.open(paths[index]) as image:
            pixels = image.convert("RGB").resize(image_size[::-1], Image.BILINEAR)
            frames.append(torch.from_numpy(np.asarray(pixels, dtype=np.float32) / 255.0))
    if not frames:
        return torch.zeros(0, 3, *image_size)
    return torch.stack(frames).permute(0, 3, 1, 2).contiguous()


def load_clip(
    seq_dir: str | Path,
    image_size: tuple[int, int] = (576, 1024),
    max_frames: int | None = None,
    class_ids: tuple[int, ...] = (1,),
    min_visibility: float = 0.0,
    conf_keep: float = 1.0,
) -> MotClip:
    """Load one MOT sequence as a resized clip with scaled, filtered boxes.

    GT rows (``frame,id,x,y,w,h,conf,class,visibility``) are kept when the class is in
    ``class_ids``, ``conf >= conf_keep`` and ``visibility >= min_visibility``; boxes are
    scaled to ``image_size``, clipped and dropped below 2 px. Frames without boxes yield
    empty ``[0,4]`` / ``[0]`` tensors, so all lists stay aligned with ``frames``.
    """
    seq_dir = Path(seq_dir)
    paths = _frame_paths(seq_dir)[:max_frames]
    if not paths:
        raise ValueError(f"no frames found in {seq_dir / 'img1'}")
    with Image.open(paths[0]) as first:
        orig_size = first.size
    scale_x, scale_y = image_size[1] / orig_size[0], image_size[0] / orig_size[1]
    position = {int(p.stem): i for i, p in enumerate(paths) if p.stem.isdigit()}

    gt = next(p for p in (seq_dir / n for n in GT_CANDIDATES) if p.is_file())
    rows: dict[int, list[tuple[float, float, float, float, int, int, float]]] = {}
    for line in gt.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.strip().split(",")
        try:
            if len(fields) < 9:
                continue
            frame, track, x, y, w, h, conf, cls, visibility = (float(v) for v in fields[:9])
        except ValueError:
            continue
        index = position.get(int(frame))
        if index is None or int(cls) not in class_ids:
            continue
        if conf < conf_keep or visibility < min_visibility:
            continue
        rows.setdefault(index, []).append(
            (x * scale_x, y * scale_y, w * scale_x, h * scale_y, int(track), int(cls), visibility)
        )

    boxes, ids, classes, vis = ([] for _ in range(4))
    height, width = image_size
    for index in range(len(paths)):
        frame_rows = rows.get(index, [])
        raw = torch.tensor([r[:4] for r in frame_rows], dtype=torch.float32).reshape(-1, 4)
        x0, y0 = raw[:, 0].clamp(0, width), raw[:, 1].clamp(0, height)
        x1 = (raw[:, 0] + raw[:, 2]).clamp(0, width)
        y1 = (raw[:, 1] + raw[:, 3]).clamp(0, height)
        keep = (x1 - x0 >= 2) & (y1 - y0 >= 2)
        boxes.append(torch.stack([x0, y0, x1 - x0, y1 - y0], dim=1)[keep])
        ids.append(torch.tensor([r[4] for r in frame_rows], dtype=torch.long)[keep])
        classes.append(torch.tensor([r[5] for r in frame_rows], dtype=torch.long)[keep])
        vis.append(torch.tensor([r[6] for r in frame_rows], dtype=torch.float32)[keep])

    return MotClip(
        seq=seq_dir.name, frames=load_frames(seq_dir, list(range(len(paths))), image_size),
        boxes=boxes, ids=ids, classes=classes, vis=vis, orig_size=orig_size,
    )


def mask_from_boxes(boxes: Tensor, size: tuple[int, int], dilate: int = 8) -> Tensor:
    """Rasterize ``xywh`` pixel boxes into a dilated ``[1,H,W]`` mask in ``{0,1}``."""
    height, width = size
    mask = torch.zeros(height, width, dtype=torch.float32)
    for x, y, w, h in boxes.reshape(-1, 4).tolist():
        x0, y0 = max(0, min(width, int(round(x)))), max(0, min(height, int(round(y))))
        x1, y1 = max(0, min(width, int(round(x + w)))), max(0, min(height, int(round(y + h))))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 1.0
    if dilate > 0:
        mask = F.max_pool2d(mask[None, None], 2 * dilate + 1, stride=1, padding=dilate)[0, 0]
    return mask[None]


def gop_batches(n_frames: int, gop: int = 8) -> list[list[int]]:
    """Split frame indices into GOP groups from 0, appending a lone tail frame to the
    previous group so the last group keeps at least two frames (``[[0]]`` for n=1)."""
    if n_frames <= 0 or gop <= 0:
        return []
    groups = [list(range(s, min(s + gop, n_frames))) for s in range(0, n_frames, gop)]
    if len(groups) > 1 and len(groups[-1]) == 1:
        groups[-2].extend(groups.pop())
    return groups


def fit_aspect(width: int, height: int, target: tuple[int, int]) -> tuple[int, int]:
    """Scale ``(width, height)`` to fit ``target`` (H, W) preserving aspect, no pad.

    MOT17 mixes 1920x1080 (16:9) and 640x480 (4:3) sequences. Forcing both into
    1024x576 stretches the 4:3 frames by 33% horizontally, which distorts every box and
    every pixel the tracker sees. Scaling by height and padding the remainder keeps the
    geometry intact and costs a few padded columns.
    """
    target_h, target_w = target
    scale = target_h / height
    new_w = min(int(round(width * scale)), target_w)
    return max(new_w, 1), target_h
