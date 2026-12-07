"""Frozen tracker: feature-distillation task loss and MOT evaluation.

Two separate things live here:

* the training-time task signal - a frozen YOLOv8s whose intermediate features
  are distilled from the reconstructed frame towards the original frame. It is a
  differentiable proxy for "does the tracker still see the same thing?", and
  gradients flow into the reconstructed pixels (weights stay frozen).
* the evaluation-time tracker - ultralytics ByteTrack, plus MOT parsing and
  MOTA/IDF1/HOTA computed from the resulting MOT-format files.

Both need ultralytics, which is imported lazily so the codec can be trained and
tested without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _load_ultralytics(weights: str):
    from ultralytics import YOLO  # imported here: heavy, optional in unit tests

    return YOLO(weights)


class FrozenYOLOFeatures(nn.Module):
    """YOLOv8s backbone/neck feature extractor with frozen weights.

    Features are captured with forward hooks around a normal full forward pass:
    the neck contains ``Concat`` layers that expect a list of saved tensors, so
    walking ``model.model`` by hand breaks.
    """

    def __init__(self, weights: str = "yolov8s.pt", offsets: tuple[int, ...] = (-4, -2)):
        super().__init__()
        model = _load_ultralytics(weights).model.float().eval()
        self.model = model
        layers = model.model
        wanted = {len(layers) + off for off in offsets}
        self.feats: list[Tensor] = []
        for index, layer in enumerate(layers):
            if index in wanted:
                layer.register_forward_hook(self._capture)
        for param in model.parameters():
            param.requires_grad_(False)

    def _capture(self, _module, _inputs, output) -> None:
        self.feats.append(output if torch.is_tensor(output) else output[0])

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    def forward(self, x: Tensor) -> list[Tensor]:
        self.feats = []
        self.model(x)
        return list(self.feats)


def feature_distill_loss(
    extractor: FrozenYOLOFeatures,
    reconstructed: Tensor,
    original: Tensor,
    normalize: bool = True,
) -> Tensor:
    """MSE between frozen-tracker features of the reconstruction and the original."""
    feats_rec = extractor(reconstructed)
    with torch.no_grad():
        feats_ref = extractor(original)
    losses = []
    for rec, ref in zip(feats_rec, feats_ref):
        diff = (rec - ref.detach()) ** 2
        if normalize:
            diff = diff / ref.detach().var().clamp_min(1e-6)
        losses.append(diff.mean())
    return torch.stack(losses).mean()


def read_mot_txt(
    path: str | Path,
    class_ids: tuple[int, ...] | None = (1,),
    conf_keep: float = 1.0,
) -> dict[int, list[tuple]]:
    """Read a MOT file into ``{frame: [(id, x, y, w, h)]}``.

    ``class_ids=None`` keeps every class, which is what prediction files need:
    MOTChallenge result files carry ``-1`` in the class column.
    """
    out: dict[int, list[tuple]] = {}
    path = Path(path)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue
        frame, tid = int(float(parts[0])), int(float(parts[1]))
        box = tuple(float(v) for v in parts[2:6])
        conf = float(parts[6]) if len(parts) > 6 else 1.0
        cls = int(float(parts[7])) if len(parts) > 7 else 1
        if class_ids is not None and cls not in class_ids:
            continue
        if conf < conf_keep:
            continue
        out.setdefault(frame, []).append((tid, *box))
    return out


def write_mot_txt(path: str | Path, rows: list[tuple], class_id: int = 1) -> None:
    """Write ``(frame, id, x, y, w, h, score)`` rows in MOTChallenge format."""
    text = "\n".join(
        f"{int(f)},{int(t)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.4f},{class_id},-1,-1"
        for f, t, x, y, w, h, score in rows
    )
    Path(path).write_text(text + ("\n" if text else ""))


def scale_mot_txt(src: str | Path, dst: str | Path, sx: float, sy: float) -> Path:
    """Rescale a MOT gt file (box columns only), preserving class/visibility columns."""
    src_path = Path(src)
    lines = src_path.read_text().splitlines() if src_path.exists() else []
    out = []
    for line in lines:
        parts = line.split(",")
        if len(parts) < 6:
            continue
        parts[2] = f"{float(parts[2]) * sx:.2f}"
        parts[3] = f"{float(parts[3]) * sy:.2f}"
        parts[4] = f"{float(parts[4]) * sx:.2f}"
        parts[5] = f"{float(parts[5]) * sy:.2f}"
        out.append(",".join(parts))
    Path(dst).write_text("\n".join(out) + ("\n" if out else ""))
    return Path(dst)


def run_tracker(
    frames_dir: str | Path,
    out_txt: str | Path,
    weights: str = "yolov8s.pt",
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    tracker: str = "bytetrack.yaml",
    device: str | None = None,
) -> int:
    """Run frozen YOLOv8s + ByteTrack over a frame folder, write MOT rows, return row count."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_ultralytics(weights)
    rows: list[tuple] = []
    frame_index = 0
    results = model.track(
        source=str(frames_dir),
        stream=True,
        persist=True,
        tracker=tracker,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    for result in results:
        frame_index += 1
        boxes = result.boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            continue
        xywh = boxes.xywh.detach().cpu().numpy()
        ids = boxes.id.detach().cpu().numpy().astype(int)
        scores = boxes.conf.detach().cpu().numpy()
        for (x, y, w, h), tid, score in zip(xywh, ids, scores):
            rows.append((frame_index, tid, float(x - w / 2), float(y - h / 2), float(w), float(h), float(score)))
    write_mot_txt(out_txt, rows)
    return len(rows)


def _iou_matrix(gt: list, pred: list) -> np.ndarray:
    if not gt or not pred:
        return np.zeros((len(gt), len(pred)))
    g = np.asarray([row[1:5] for row in gt], dtype=float)
    p = np.asarray([row[1:5] for row in pred], dtype=float)
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    px1, py1, px2, py2 = p[:, 0], p[:, 1], p[:, 0] + p[:, 2], p[:, 1] + p[:, 3]
    iw = np.clip(np.minimum(gx2[:, None], px2[None]) - np.maximum(gx1[:, None], px1[None]), 0, None)
    ih = np.clip(np.minimum(gy2[:, None], py2[None]) - np.maximum(gy1[:, None], py1[None]), 0, None)
    inter = iw * ih
    area_g = (g[:, 2] * g[:, 3])[:, None]
    area_p = (p[:, 2] * p[:, 3])[None]
    return inter / np.clip(area_g + area_p - inter, 1e-9, None)


def _ignore_boxes(gt_txt: str | Path) -> dict[int, list[tuple]]:
    """GT rows that are not scored pedestrians (other classes, or ``mark == 0``).

    MOTChallenge scores a detection as a false positive unless it overlaps one of
    these regions, so they are removed from the prediction file instead of being
    counted against every method.
    """
    out: dict[int, list[tuple]] = {}
    path = Path(gt_txt)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue
        try:
            frame = int(float(parts[0]))
            box = tuple(float(v) for v in parts[2:6])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else 1
        except ValueError:
            continue
        if cls != 1 or conf == 0:
            out.setdefault(frame, []).append((0, *box))
    return out


def drop_ignore_predictions(pred: dict[int, list[tuple]], gt_txt: str | Path) -> dict[int, list[tuple]]:
    """Remove predictions that only answer a MOT ignore region."""
    ignores = _ignore_boxes(gt_txt)
    cleaned: dict[int, list[tuple]] = {}
    for frame, rows in pred.items():
        blocked = ignores.get(frame, [])
        kept = []
        for row in rows:
            if blocked and float(_iou_matrix([row], blocked).max()) >= 0.5:
                continue
            kept.append(row)
        if kept:
            cleaned[frame] = kept
    return cleaned


def evaluate_mot(
    gt_txt: str | Path,
    pred_txt: str | Path,
    iou_threshold: float = 0.5,
    drop_ignore: bool = True,
) -> dict[str, float]:
    """MOTA / IDF1 / FP / FN / IDsw via motmetrics over MOT-format files.

    ``drop_ignore`` removes predictions that only answer a MOT ignore region
    (other classes or ``mark == 0`` rows), which is what stops MOTA from going
    negative when the tracker fires on non-pedestrians.
    """
    import motmetrics as mm

    gt = read_mot_txt(gt_txt)
    pred = read_mot_txt(pred_txt, class_ids=None, conf_keep=0.0)
    if not gt:
        raise ValueError(f"no ground-truth rows for class 1 in {gt_txt}")
    if drop_ignore:
        pred = drop_ignore_predictions(pred, gt_txt)
    acc = mm.MOTAccumulator(auto_id=True)
    frames = sorted(set(gt) | set(pred))
    for frame in frames:
        g = gt.get(frame, [])
        p = pred.get(frame, [])
        dist = 1.0 - _iou_matrix(g, p)
        dist[dist > 1.0 - iou_threshold] = np.nan
        acc.update([row[0] for row in g], [row[0] for row in p], dist)
    metrics = ["mota", "idf1", "num_false_positives", "num_misses", "num_switches", "mostly_tracked"]
    summary = mm.metrics.create().compute(acc, metrics=metrics, name="acc")
    row = summary.loc["acc"]
    return {
        "mota": float(row["mota"]) * 100.0,
        "idf1": float(row["idf1"]) * 100.0,
        "fp": float(row["num_false_positives"]),
        "fn": float(row["num_misses"]),
        "idsw": float(row["num_switches"]),
        "mostly_tracked": float(row["mostly_tracked"]),
        "frames": float(len(frames)),
    }


def hota(
    gt_txt: str | Path,
    pred_txt: str | Path,
    alphas: np.ndarray | None = None,
    drop_ignore: bool = True,
) -> float:
    """HOTA (TrackEval definition, frame-local matching) in percent.

    The global-alignment step of the official implementation is replaced by an
    identity-based association score, so this can differ by a few points from
    TrackEval. The evaluation kernel reports both numbers.
    """
    from scipy.optimize import linear_sum_assignment

    alphas = np.arange(0.05, 0.96, 0.05) if alphas is None else alphas
    gt = read_mot_txt(gt_txt)
    if not gt:
        raise ValueError(f"no ground-truth rows for class 1 in {gt_txt}")
    pred = read_mot_txt(pred_txt, class_ids=None, conf_keep=0.0)
    if drop_ignore:
        # MOTA and HOTA must score the same prediction set or the two columns disagree
        pred = drop_ignore_predictions(pred, gt_txt)
    frames = sorted(set(gt) | set(pred))
    gt_total: dict[int, int] = {}
    pred_total: dict[int, int] = {}
    for frame in frames:
        for row in gt.get(frame, []):
            gt_total[row[0]] = gt_total.get(row[0], 0) + 1
        for row in pred.get(frame, []):
            pred_total[row[0]] = pred_total.get(row[0], 0) + 1

    scores = []
    for alpha in alphas:
        tp = fn = fp = 0
        pair_tp: dict[tuple[int, int], int] = {}
        for frame in frames:
            g = gt.get(frame, [])
            p = pred.get(frame, [])
            iou = _iou_matrix(g, p)
            matched_g: set[int] = set()
            matched_p: set[int] = set()
            if iou.size:
                r, c = linear_sum_assignment(-iou)
                for i, j in zip(r, c):
                    if iou[i, j] >= alpha:
                        matched_g.add(i)
                        matched_p.add(j)
                        key = (g[i][0], p[j][0])
                        pair_tp[key] = pair_tp.get(key, 0) + 1
            tp += len(matched_g)
            fn += len(g) - len(matched_g)
            fp += len(p) - len(matched_p)
        det_a = tp / max(tp + fn + fp, 1)
        if pair_tp:
            assa_terms, weights = [], []
            for (gid, pid), matched in pair_tp.items():
                union = matched + (gt_total.get(gid, 0) - matched) + (pred_total.get(pid, 0) - matched)
                assa_terms.append(matched / max(union, 1))
                weights.append(matched)
            ass_a = float(np.average(assa_terms, weights=weights))
        else:
            ass_a = 0.0
        scores.append(np.sqrt(det_a * ass_a))
    return float(np.mean(scores) * 100.0)
