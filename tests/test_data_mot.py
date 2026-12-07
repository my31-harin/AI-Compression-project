"""Offline tests for :mod:`tadvc.data_mot` using synthetic MOT trees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tadvc.data_mot import (
    MotClip,
    find_sequences,
    gop_batches,
    load_clip,
    load_frames,
    mask_from_boxes,
)

ORIG_W, ORIG_H = 32, 64
IMAGE_SIZE = (32, 16)  # isotropic 0.5 scale
N_FRAMES = 6


def _write_sequence(seq_dir: Path, gt_rows: list[str], det_subdir: bool = False) -> Path:
    """Create ``img1`` with deterministic frames plus a 9-column ``gt.txt``."""
    img_dir = seq_dir / "img1"
    img_dir.mkdir(parents=True)
    for index in range(N_FRAMES):
        array = np.zeros((ORIG_H, ORIG_W, 3), dtype=np.uint8)
        array[:, :, 0] = index * 40
        array[10, 10] = (255, 0, 0)
        Image.fromarray(array).save(img_dir / f"{index + 1:06d}.png")
    gt_dir = seq_dir / "det" if det_subdir else seq_dir
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / "gt.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")
    return seq_dir


def _build_tree(root: Path) -> tuple[Path, Path]:
    """Build a Kaggle-like ``root/MOT17/train`` tree with two sequences."""
    gt_a = [
        # frame,id,x,y,w,h,conf,class,visibility
        "1,1,4,8,16,24,1,1,0.9",        # kept, scaled 0.5 -> 2,4,8,12
        "1,2,28,56,8,8,1,1,0.5",        # clipped at the frame border -> 14,28,2,4
        "1,3,0,0,2,2,1,1,0.9",          # 1x1 after scaling -> dropped (w,h < 2)
        "1,4,0,0,10,10,1,7,0.9",        # non pedestrian class -> dropped
        "1,5,0,0,10,10,0,1,0.9",        # conf 0 -> dropped
        "1,6,0,0,10,10,1,1,0.0",        # visibility 0 -> kept only at min_visibility 0
        "2,1,4,8,16,24,1,1,0.9",
        "2,2,28,56,8,8,1,1,0.5",
        "3,1,4,8,16,24,1,1,0.9",
        "4,1,4,8,16,24,1,1,0.9",
        "5,1,4,8,16,24,1,1,0.9",
        "6,1,4,8,16,24,1,1,0.9",
    ]
    train = root / "MOT17" / "train"
    seq_a = _write_sequence(train / "MOT17-02-FRCNN", gt_a)
    # 10-column row: the extra field must be ignored, not fatal
    seq_b = _write_sequence(
        train / "MOT17-04-FRCNN", ["1,1,4,8,16,24,1,1,0.9,0"], det_subdir=True
    )
    (train / "not-a-sequence").mkdir(parents=True)
    (train / "det-only" / "img1").mkdir(parents=True)
    (root / "MOT17" / "test").mkdir(parents=True, exist_ok=True)
    return seq_a, seq_b


def test_find_sequences_discovers_nested_and_skips_decoys(tmp_path: Path) -> None:
    seq_a, seq_b = _build_tree(tmp_path)

    found = find_sequences(tmp_path)

    assert set(found) == {"MOT17-02-FRCNN", "MOT17-04-FRCNN"}
    assert found["MOT17-02-FRCNN"] == seq_a
    assert found["MOT17-04-FRCNN"] == seq_b
    assert all((path / "img1").is_dir() for path in found.values())
    assert find_sequences(tmp_path / "missing") == {}
    assert find_sequences(tmp_path, split="test") == {}


def test_find_sequences_handles_flat_and_split_layouts(tmp_path: Path) -> None:
    gt = ["1,1,4,8,16,24,1,1,0.9"]
    flat = _write_sequence(tmp_path / "flat" / "MOT17-09-FRCNN", gt)
    split = _write_sequence(tmp_path / "split" / "train" / "MOT17-11-FRCNN", gt)
    other = _write_sequence(tmp_path / "split" / "test" / "MOT17-11-FRCNN", gt)

    assert find_sequences(tmp_path / "flat") == {"MOT17-09-FRCNN": flat}
    assert find_sequences(tmp_path / "split") == {"MOT17-11-FRCNN": split}
    assert find_sequences(tmp_path / "split", split="test") == {"MOT17-11-FRCNN": other}


def test_load_clip_shapes_scaling_and_filtering(tmp_path: Path) -> None:
    seq_a, _ = _build_tree(tmp_path)

    clip = load_clip(seq_a, image_size=IMAGE_SIZE)

    assert isinstance(clip, MotClip)
    assert clip.seq == "MOT17-02-FRCNN"
    assert clip.frames.shape == (N_FRAMES, 3, *IMAGE_SIZE)
    assert clip.frames.dtype == torch.float32
    assert 0.0 <= clip.frames.min() and clip.frames.max() <= 1.0
    assert clip.orig_size == (ORIG_W, ORIG_H)
    assert all(len(part) == N_FRAMES for part in (clip.boxes, clip.ids, clip.classes, clip.vis))

    first = clip.boxes[0]
    assert first.shape == (3, 4) and first.dtype == torch.float32
    assert torch.allclose(first[0], torch.tensor([2.0, 4.0, 8.0, 12.0]))
    # the border box is clipped into the resized frame, keeping at least 2 px
    assert torch.allclose(first[1], torch.tensor([14.0, 28.0, 2.0, 4.0]))
    assert torch.equal(clip.ids[0], torch.tensor([1, 2, 6]))
    assert clip.ids[0].dtype == torch.int64
    assert torch.equal(clip.classes[0], torch.tensor([1, 1, 1]))
    assert torch.allclose(clip.vis[0], torch.tensor([0.9, 0.5, 0.0]))

    # frame 3 holds a single pedestrian; frames 4-6 reuse the same id
    assert clip.boxes[2].shape == (1, 4)
    assert torch.equal(clip.ids[2], torch.tensor([1]))

    # non-pedestrian id, conf=0 id and the 1x1-after-scaling box are gone
    ids = torch.cat(clip.ids).tolist()
    assert 4 not in ids and 5 not in ids and 3 not in ids

    # min_visibility drops the zero-visibility track that the default keeps
    visible = load_clip(seq_a, image_size=IMAGE_SIZE, min_visibility=0.1)
    assert 6 not in torch.cat(visible.ids).tolist()
    assert visible.boxes[0].shape == (2, 4)

    # empty frames stay aligned with [0,4] / [0] tensors
    empty = load_clip(seq_a, image_size=IMAGE_SIZE, class_ids=(99,))
    assert all(box.shape == (0, 4) for box in empty.boxes)
    assert all(tensor.shape == (0,) for tensor in empty.ids)
    assert empty.frames.shape[0] == N_FRAMES


def test_load_clip_respects_max_frames_and_box_bounds(tmp_path: Path) -> None:
    seq_a, _ = _build_tree(tmp_path)

    clip = load_clip(seq_a, image_size=IMAGE_SIZE, max_frames=3)

    assert clip.frames.shape[0] == 3
    assert len(clip.boxes) == 3
    height, width = IMAGE_SIZE
    for boxes in clip.boxes:
        assert (boxes[:, 0] >= 0).all() and (boxes[:, 1] >= 0).all()
        assert (boxes[:, 0] + boxes[:, 2] <= width).all()
        assert (boxes[:, 1] + boxes[:, 3] <= height).all()


def test_load_clip_reads_gt_from_det_subdirectory(tmp_path: Path) -> None:
    _, seq_b = _build_tree(tmp_path)

    clip = load_clip(seq_b, image_size=IMAGE_SIZE)

    assert clip.boxes[0].shape == (1, 4)


def test_mask_from_boxes_non_empty_clipped_and_dilated() -> None:
    boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0], [-8.0, -8.0, 4.0, 4.0]])

    mask = mask_from_boxes(boxes, (16, 24), dilate=2)

    assert mask.shape == (1, 16, 24)
    assert mask.dtype == torch.float32
    assert mask.sum() > 0
    assert torch.isin(mask, torch.tensor([0.0, 1.0])).all()
    # the union is dilated by 2 px on every side but never leaves the canvas
    assert mask[0, 0, 0] == 1 and mask[0, 5, 5] == 1 and mask[0, 6, 6] == 0
    assert torch.equal(mask_from_boxes(torch.zeros(0, 4), (16, 24)), torch.zeros(1, 16, 24))
    tight = mask_from_boxes(boxes, (16, 24), dilate=0)
    assert tight.shape == (1, 16, 24) and tight.sum() == 16


def test_gop_batches_edge_cases() -> None:
    assert gop_batches(1) == [[0]]
    assert gop_batches(8) == [list(range(8))]
    assert gop_batches(9) == [list(range(9))]
    assert gop_batches(17) == [list(range(8)), list(range(8, 17))]
    assert gop_batches(0) == []
    assert gop_batches(16, gop=4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    assert all(len(group) >= 2 for group in gop_batches(20, gop=6))


def test_load_frames_returns_requested_indices(tmp_path: Path) -> None:
    seq_a, _ = _build_tree(tmp_path)

    frames = load_frames(seq_a, [0, 3], IMAGE_SIZE)

    assert frames.shape == (2, 3, *IMAGE_SIZE)
    assert frames.dtype == torch.float32
    assert 0.0 <= frames.min() and frames.max() <= 1.0
    full = load_frames(seq_a, list(range(N_FRAMES)), IMAGE_SIZE)
    assert full.shape[0] == N_FRAMES
    assert torch.equal(frames[1], full[3])
    assert load_frames(seq_a, [], IMAGE_SIZE).shape == (0, 3, *IMAGE_SIZE)


def test_fit_aspect_keeps_geometry_and_pads_only_width():
    from tadvc.data_mot import fit_aspect

    # 1920x1080 into 1024x576 (both 16:9): exact, no padding
    assert fit_aspect(1920, 1080, (576, 1024)) == (1024, 576)
    # 640x480 (4:3) into 1024x576: scale by height, pad the remaining 256 columns
    w, h = fit_aspect(640, 480, (576, 1024))
    assert (w, h) == (768, 576)
    assert abs(w / h - 640 / 480) < 1e-9, "aspect must be preserved, not squeezed to 16:9"
