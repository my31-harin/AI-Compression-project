from __future__ import annotations

from pathlib import Path

import pytest

from tadvc.tracker import evaluate_mot, hota, read_mot_txt, scale_mot_txt, write_mot_txt


def _rows(n_frames: int, ids_per_frame, box_of) -> list[tuple]:
    rows = []
    for frame in range(1, n_frames + 1):
        for slot, tid in enumerate(ids_per_frame(frame)):
            x, y = box_of(slot)
            rows.append((frame, tid, x, y, 40.0, 80.0, 1.0))
    return rows


@pytest.fixture()
def perfect(tmp_path: Path) -> tuple[Path, Path]:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    boxes = [(100.0, 100.0), (400.0, 200.0)]
    write_mot_txt(gt, _rows(20, lambda f: [1, 2], lambda i: boxes[i]))
    write_mot_txt(pred, _rows(20, lambda f: [1, 2], lambda i: boxes[i]))
    return gt, pred


def test_predictions_are_read_back_without_class_filter(tmp_path: Path):
    pred = tmp_path / "pred.txt"
    write_mot_txt(pred, [(1, 7, 10.0, 20.0, 30.0, 40.0, 0.9)])
    rows = read_mot_txt(pred, class_ids=None, conf_keep=0.0)
    assert rows == {1: [(7, 10.0, 20.0, 30.0, 40.0)]}


def test_perfect_tracking_scores_max(perfect):
    gt, pred = perfect
    scores = evaluate_mot(gt, pred)
    assert scores["mota"] == pytest.approx(100.0, abs=1e-6)
    assert scores["idf1"] == pytest.approx(100.0, abs=1e-6)
    assert scores["fp"] == 0 and scores["fn"] == 0 and scores["idsw"] == 0
    assert hota(gt, pred) == pytest.approx(100.0, abs=1e-6)


def test_swapped_identities_penalise_identity_metrics_but_not_detection(tmp_path: Path):
    boxes = [(100.0, 100.0), (400.0, 200.0)]
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot_txt(gt, _rows(20, lambda f: [1, 2], lambda i: boxes[i]))
    # every frame the two detections swap their identities
    write_mot_txt(pred, _rows(20, lambda f: [2, 1] if f % 2 else [1, 2], lambda i: boxes[i]))
    scores = evaluate_mot(gt, pred)
    assert scores["idsw"] > 0
    assert scores["mota"] < 100.0
    h = hota(gt, pred)
    perfect_hota = 100.0
    assert h < perfect_hota, h


def test_single_shared_identity_collapses_identity_score(tmp_path: Path):
    boxes = [(100.0, 100.0), (400.0, 200.0)]
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot_txt(gt, _rows(20, lambda f: [1, 2], lambda i: boxes[i]))
    write_mot_txt(pred, _rows(20, lambda f: [1, 1], lambda i: boxes[i]))
    h = hota(gt, pred)
    assert h < 75.0, h


def test_missed_detections_lower_mota(perfect, tmp_path: Path):
    gt, _ = perfect
    pred = tmp_path / "half.txt"
    rows = [(f, 1, 100.0, 100.0, 40.0, 80.0, 1.0) for f in range(1, 21)]
    write_mot_txt(pred, rows)
    scores = evaluate_mot(gt, pred)
    assert scores["fn"] == 20
    assert scores["mota"] == pytest.approx(50.0, abs=1e-6)


def test_scale_mot_txt_keeps_class_columns(tmp_path: Path):
    src = tmp_path / "gt.txt"
    dst = tmp_path / "scaled.txt"
    src.write_text("1,3,100,200,40,80,1,1,0.75\n2,3,0,0,0,0,0,7,0\n")
    scale_mot_txt(src, dst, 0.5, 0.5)
    lines = dst.read_text().splitlines()
    assert lines[0] == "1,3,50.00,100.00,20.00,40.00,1,1,0.75"
    assert lines[1].endswith("0,7,0")


def test_predictions_on_ignore_regions_are_not_penalised(tmp_path: Path):
    """A detection that only answers a non-pedestrian GT row must not count as FP."""
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    # one pedestrian + one person-on-vehicle (class 7) that the tracker also fires on
    lines = []
    for frame in range(1, 11):
        lines.append(f"{frame},1,100,100,40,80,1,1,0.9")
        lines.append(f"{frame},2,400,200,80,80,1,7,0.9")
    gt.write_text("\n".join(lines) + "\n")
    rows = [(f, 1, 100.0, 100.0, 40.0, 80.0, 1.0) for f in range(1, 11)]
    rows += [(f, 99, 400.0, 200.0, 80.0, 80.0, 1.0) for f in range(1, 11)]
    write_mot_txt(pred, rows)
    with_ignore = evaluate_mot(gt, pred, drop_ignore=True)
    without = evaluate_mot(gt, pred, drop_ignore=False)
    assert with_ignore["mota"] > without["mota"]
    assert with_ignore["mota"] > 0
