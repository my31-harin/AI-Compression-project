"""Kaggle entry point for every TA-DVC stage.

Pushed by `scripts/kaggle_push.sh`, which inlines the stage config into this file
(Kaggle script kernels accept exactly one source file). The `tadvc` package
arrives as the dataset `trncaotrngqu/tadvc-code`; MOT images come from a Kaggle
MOT mirror and the official labels are fetched from motchallenge.net.

Stages: prep | smoke | rate | run | mot20
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _bootstrap_package() -> None:
    import shutil

    if (ROOT / "src" / "tadvc").is_dir():
        sys.path.insert(0, str(ROOT / "src"))
        return
    candidates = [Path("/kaggle/input/tadvc-code"), Path("/kaggle/input/datasets/trncaotrngqu/tadvc-code")]
    candidates += sorted(Path("/kaggle/input").rglob("tadvc-code"))
    dataset = next((p for p in candidates if p.is_dir() and any(p.glob("*.py"))), None)
    if dataset is None:
        raise FileNotFoundError(
            "tadvc package dataset not mounted; attach trncaotrngqu/tadvc-code to the kernel"
        )
    target = Path("/kaggle/working/_pkg/tadvc")
    if not (target / "experiment.py").exists():
        target.mkdir(parents=True, exist_ok=True)
        for path in dataset.glob("*.py"):
            shutil.copyfile(path, target / path.name)
    sys.path.insert(0, str(target.parent))


def _ensure(packages: dict[str, str], no_deps: tuple[str, ...] = ()) -> None:
    """Install what the Kaggle image lacks; ``no_deps`` protects the preinstalled torch."""
    import importlib

    missing = []
    for module, package in packages.items():
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001
            missing.append(package)
    plain = [p for p in missing if p not in no_deps]
    locked = [p for p in missing if p in no_deps]
    if plain:
        print(f"installing: {plain}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *plain], check=True)
    if locked:
        print(f"installing (no deps, keep torch): {locked}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *locked], check=True)


_bootstrap_package()
_ensure(
    {"ultralytics": "ultralytics", "motmetrics": "motmetrics", "scipy": "scipy",
     "matplotlib": "matplotlib", "compressai": "compressai==1.2.6",
     # compressai 1.2.x imports torch_geometric at module load (its point-cloud datasets);
     # --no-deps keeps the image's torch/torchvision pair untouched
     "torch_geometric": "torch_geometric", "pytorch_msssim": "pytorch_msssim"},
    no_deps=("compressai==1.2.6", "torch_geometric"),
)

import torch  # noqa: E402

CFG = json.loads(os.environ.get("TADVC_CFG", """__TADVC_CONFIG_JSON__"""))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_ID = CFG.get("run_id", CFG.get("stage", "run"))
OUT = Path("/kaggle/working") / RUN_ID
OUT.mkdir(parents=True, exist_ok=True)
LABELS = Path("/kaggle/working/labels")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- data


def dataset_root(name: str) -> Path:
    for candidate in sorted(Path("/kaggle/input").rglob(name)):
        if candidate.is_dir() and any((candidate / sub).is_dir() for sub in ("train", "test", "MOT17", "MOT20")):
            return candidate
    raise FileNotFoundError(f"{name} not mounted under /kaggle/input")


def seq_dir(root: Path, seq_id: str, name: str) -> Path:
    patterns = [f"{name}-{seq_id}-FRCNN", f"{name}-{seq_id}", f"MOT17-{seq_id}", f"MOT20-{seq_id}"]
    for pattern in patterns:
        for split in ("train", "test"):
            for base in (root, root / name):
                path = base / split / pattern
                if path.is_dir():
                    return path
    raise FileNotFoundError(f"sequence {name}-{seq_id} not found under {root}")


def ensure_labels(name: str) -> Path:
    """Fetch the official MOT labels (the Kaggle image mirrors ship without gt)."""
    target = LABELS / name
    if target.is_dir() and list(target.rglob("gt.txt")):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = LABELS / f"{name}Labels.zip"
    if not archive.exists():
        url = f"https://motchallenge.net/data/{name}Labels.zip"
        log(f"downloading {url}")
        subprocess.run(["curl", "-sSL", "-o", str(archive), url], check=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    return target


def gt_path(directory: Path, labels_root: Path | None = None) -> Path:
    """Find gt.txt: inside the sequence, or in the downloaded label tree."""
    for candidate in (directory / "gt" / "gt.txt", directory / "gt.txt", directory / "det" / "gt.txt"):
        if candidate.exists():
            return candidate
    if labels_root is not None:
        name = directory.name.split("-FRCNN")[0]
        for candidate in labels_root.rglob(f"{name}/gt/gt.txt"):
            return candidate
        for candidate in labels_root.rglob(f"{name}/gt.txt"):
            return candidate
    raise FileNotFoundError(f"no gt.txt for {directory} (labels root {labels_root})")


def prepare_frames(root: Path, name: str, seq_id: str, size: tuple[int, int]) -> tuple[Path, Path]:
    from PIL import Image

    from tadvc.tracker import scale_mot_txt

    directory = seq_dir(root, seq_id, name)
    frames_dir = OUT / "source" / f"{name}-{seq_id}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((directory / "img1").glob("*.jpg"), key=lambda p: int(p.stem))
    if not list(frames_dir.glob("*.png")):
        for index, path in enumerate(files, start=1):
            Image.open(path).convert("RGB").resize((size[1], size[0]), Image.BILINEAR).save(
                frames_dir / f"{index:06d}.png"
            )
    with Image.open(files[0]) as probe:
        orig_w, orig_h = probe.size
    dst_gt = OUT / "source" / f"{name}-{seq_id}-gt-{size[0]}p.txt"
    scale_mot_txt(gt_path(directory, ensure_labels(name)), dst_gt, size[1] / orig_w, size[0] / orig_h)
    log(f"prepared {name}-{seq_id}: {len(list(frames_dir.glob('*.png')))} frames at {size}")
    return frames_dir, dst_gt


def read_fps(directory: Path, default: float = 30.0) -> float:
    """Frame rate from the MOT ``seqinfo.ini`` when present (sequences differ: 05 is 14 fps)."""
    path = directory / "seqinfo.ini"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.lower().startswith("framerate"):
                try:
                    return float(line.split("=")[1])
                except (IndexError, ValueError):
                    break
    return default


def materialise_clip(root: Path, name: str, seq_id: str, start: int, n: int, size: tuple[int, int], label: str):
    """Decode only the clip window straight from the source JPEGs.

    MOT20-03 is 2405 frames; materialising the whole sequence at 576p as PNG costs
    gigabytes and gets the worker killed, so the clip is written directly.
    """
    from PIL import Image

    from tadvc.tracker import scale_mot_txt

    directory = seq_dir(root, seq_id, name)
    files = sorted((directory / "img1").glob("*.jpg"), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no frames in {directory / 'img1'}")
    clip_dir = OUT / "clips" / label
    clip_dir.mkdir(parents=True, exist_ok=True)
    from tadvc.data_mot import fit_aspect

    window = files[start - 1 : start - 1 + n]
    with Image.open(files[0]) as probe:
        orig_w, orig_h = probe.size
    new_w, new_h = fit_aspect(orig_w, orig_h, size)
    canvas = Image.new("RGB", (size[1], size[0]))          # padded columns stay black
    for index, path in enumerate(window, start=1):
        canvas.paste(Image.open(path).convert("RGB").resize((new_w, new_h), Image.BILINEAR), (0, 0))
        canvas.save(clip_dir / f"{index:06d}.png")
    log(f"  geometry {orig_w}x{orig_h} -> {new_w}x{new_h} padded to {size[1]}x{size[0]}")
    raw_gt = gt_path(directory, ensure_labels(name))
    scaled = OUT / "clips" / f"{label}-gt-all.txt"
    factor = new_h / orig_h                                        # same on both axes
    scale_mot_txt(raw_gt, scaled, factor, factor)
    clip_gt_path = slice_gt(scaled, OUT / "clips" / f"{label}-gt.txt", start, len(window))
    log(f"clip {label}: {len(window)} frames from {directory.name} @ {start}")
    return clip_dir, clip_gt_path


def load_clip_tensor(directory: Path, n: int, size: tuple[int, int]) -> torch.Tensor:
    """Load ``n`` PNG frames from a flat folder as ``[n,3,H,W]`` float32 in [0,1]."""
    import numpy as np
    from PIL import Image

    files = sorted(Path(directory).glob("*.png"))[:n]
    arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)) for p in files])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def copy_clip(frames_dir: Path, dst: Path, start: int, n: int) -> Path:
    import shutil

    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(frames_dir.glob("*.png"))
    chunk = files[start - 1 : start - 1 + n]
    for index, path in enumerate(chunk, start=1):
        shutil.copyfile(path, dst / f"{index:06d}.png")
    return dst


def slice_gt(gt: Path, dst: Path, start: int, n: int) -> Path:
    lines = []
    for line in Path(gt).read_text().splitlines():
        parts = line.split(",")
        if len(parts) < 6:
            continue
        frame = int(float(parts[0]))
        if start <= frame < start + n:
            parts[0] = str(frame - start + 1)
            lines.append(",".join(parts))
    Path(dst).write_text("\n".join(lines) + "\n")
    return dst


def resolve_training_sequences(root: Path, cfg: dict) -> list[str]:
    name = cfg.get("dataset", "MOT17")
    return [str(seq_dir(root, seq_id, name)) for seq_id in cfg.get("train_seqs", ["02", "04"])]


# ----------------------------------------------------------------------- tracking


def track_and_score(label: str, frames_dir: Path, gt: Path, out_dir: Path, cfg: dict) -> dict:
    from tadvc.tracker import evaluate_mot, hota, run_tracker

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_txt = out_dir / f"{label}.txt"
    rows = run_tracker(
        frames_dir,
        pred_txt,
        weights=cfg.get("weights", "yolov8s.pt"),
        conf=float(cfg.get("conf", 0.25)),
        iou=float(cfg.get("iou", 0.5)),
        imgsz=int(cfg.get("imgsz", 640)),
    )
    scores = evaluate_mot(gt, pred_txt)
    scores["hota"] = hota(gt, pred_txt)
    scores["det_rows"] = rows
    log(
        f"  {label}: MOTA={scores['mota']:.2f} IDF1={scores['idf1']:.2f} HOTA={scores['hota']:.2f} "
        f"FP={scores['fp']:.0f} FN={scores['fn']:.0f} IDSW={scores['idsw']:.0f} rows={rows}"
    )
    return scores


def quality(source_dir: Path, decoded_dir: Path) -> dict[str, float]:
    import numpy as np
    from PIL import Image

    from tadvc.metrics import msssim, psnr

    src_files = sorted(source_dir.glob("*.png"))
    dec_files = sorted(decoded_dir.glob("*.png"))
    n = min(len(src_files), len(dec_files))
    if n == 0:
        return {"psnr": float("nan"), "msssim": float("nan"), "n_frames": 0}
    src = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))) for p in src_files[:n]])
    dec = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))) for p in dec_files[:n]])
    src = src.permute(0, 3, 1, 2).float() / 255.0
    dec = dec.permute(0, 3, 1, 2).float() / 255.0
    return {"psnr": float(psnr(src, dec).mean()), "msssim": float(msssim(src, dec).mean()), "n_frames": int(n)}


# ------------------------------------------------------------------------- stages


def stage_prep() -> None:
    info = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": sys.version.split()[0],
        "runs": {},
    }
    for name in ("MOT17", "MOT20"):
        try:
            root = dataset_root(name)
            labels = ensure_labels(name)
            sequence = seq_dir(root, "02" if name == "MOT17" else "02", name)
            info["runs"][name] = {
                "root": str(root),
                "labels": str(labels),
                "seqs": sorted({p.name for p in (root).rglob(f"{name}-*-FRCNN")} | {p.name for p in (root).rglob(f"{name}-[0-9]*")}),
                "sample": str(sequence),
                "frames": len(list((sequence / "img1").glob("*.jpg"))),
                "gt": str(gt_path(sequence, labels)),
                "gt_rows": sum(1 for _ in open(gt_path(sequence, labels))),
            }
        except Exception as exc:  # noqa: BLE001
            info["runs"][name] = f"unavailable: {exc}"
    for module in ("ultralytics", "motmetrics", "scipy", "pytorch_msssim", "compressai"):
        try:
            __import__(module)
            info[module] = "ok"
        except Exception as exc:  # noqa: BLE001
            info[module] = f"missing: {exc.__class__.__name__}"
    (OUT / "prep.json").write_text(json.dumps(info, indent=2))
    log(json.dumps(info, indent=2))


def _load_codec(checkpoint: str | Path, device: torch.device):
    """Rebuild a codec from a checkpoint (frozen backbone excluded at save time)."""
    from tadvc.experiment import load_codec

    return load_codec(checkpoint, device)


def stage_smoke() -> None:
    """A1: train a little, encode, track, and score - all numbers must be sane."""
    from tadvc.experiment import build_codec, evaluate_sequence, train_codec
    from tadvc.tracker import FrozenYOLOFeatures, feature_distill_loss

    size = tuple(CFG.get("image_size", [576, 1024]))
    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    frames_dir, gt = prepare_frames(root, name, "09", size)
    clip_dir = copy_clip(frames_dir, OUT / "smoke" / "clip", 1, 24)
    clip_gt_path = slice_gt(gt, OUT / "smoke" / "clip_gt.txt", 1, 24)

    raw = track_and_score("raw", clip_dir, clip_gt_path, OUT / "smoke" / "track", CFG.get("tracker", {}))
    assert raw["mota"] > 5, f"tracker is not seeing people in raw frames: {raw}"

    cfg = {**CFG, "iters": int(CFG.get("smoke_iters", 60)), "seq_dirs": resolve_training_sequences(root, CFG)}

    untrained = build_codec(cfg, DEVICE).eval()
    before = evaluate_sequence(cfg, untrained, seq_dir(root, "09", name), OUT / "smoke" / "eval_before",
                               DEVICE, max_frames=8, save_frames=False)
    log(f"untrained: psnr={before['psnr']:.2f} bpp={before['bpp']:.4f}")
    started = time.time()
    summary = train_codec(cfg, OUT / "smoke" / "train", DEVICE, log=log)
    seconds = time.time() - started
    log(f"trained {cfg['iters']} iters in {seconds:.0f}s -> {cfg['iters']/max(seconds,1):.2f} it/s")

    codec = _load_codec(summary["checkpoint"], DEVICE)
    metrics = evaluate_sequence(cfg, codec, seq_dir(root, "09", name), OUT / "smoke" / "eval", DEVICE, max_frames=8)
    log(json.dumps(metrics))
    assert metrics["bpp"] > 0, metrics
    assert metrics["psnr"] > before["psnr"] + 0.5, (
        f"training did not improve PSNR: {before['psnr']:.2f} -> {metrics['psnr']:.2f}"
    )

    extractor = FrozenYOLOFeatures(CFG.get("tracker", {}).get("weights", "yolov8s.pt")).to(DEVICE)
    frames = torch.rand(1, 3, 320, 320, device=str(DEVICE))
    loss = feature_distill_loss(extractor, frames, frames + 0.01)
    report = {
        "raw_tracking": raw,
        "psnr_untrained": before["psnr"],
        "iters_per_s": round(cfg["iters"] / max(seconds, 1), 2),
        "codec": metrics,
        "distill_loss": float(loss),
        "train": summary["history"][-1],
    }
    (OUT / "smoke.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report, indent=2))


def stage_intra_check() -> None:
    """Verify the frozen CompressAI intra coder on real frames, without training."""
    from tadvc.intra import CompressAIIntra
    from tadvc.metrics import msssim, psnr

    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    size = tuple(CFG.get("image_size", [576, 1024]))
    directory = seq_dir(root, "09", name)
    files = sorted((directory / "img1").glob("*.jpg"), key=lambda p: int(p.stem))[:4]
    from PIL import Image

    frames = torch.stack([
        torch.from_numpy(__import__("numpy").asarray(Image.open(f).convert("RGB").resize((size[1], size[0]))))
        for f in files
    ]).permute(0, 3, 1, 2).float() / 255.0

    report = {}
    for quality in CFG.get("intra_qualities", [1, 3, 5]):
        coder = CompressAIIntra(quality=quality, model=CFG.get("intra_model", "bmshj2018-hyperprior"))
        recon, bits = coder(frames)
        bpp = float(bits) / (frames.shape[0] * frames.shape[2] * frames.shape[3])
        row = {"quality": quality, "bpp": round(bpp, 4), "psnr": round(float(psnr(frames, recon).mean()), 2),
               "msssim": round(float(msssim(frames, recon).mean()), 4)}
        log(json.dumps(row))
        assert 0.01 < bpp < 6.0, f"implausible intra bpp {bpp}"
        report[f"q{quality}"] = row
    (OUT / "intra_check.json").write_text(json.dumps(report, indent=2))


def stage_diag() -> None:
    """Inference-only diagnostics on a trained checkpoint.

    Three questions, one pass over the clips:
    1. PSNR by GOP position, and the rate split into I-frame / motion / residual —
       separates "bad I-frame" from "P-frame drift".
    2. x265 sanity: the exact ffmpeg command, the encoded geometry and the PSNR measured
       in the same RGB [0,1] domain as the codec.
    3. FP/FN/IDSW for raw, TA-DVC and x265, so a HOTA deficit can be attributed to
       detection or to association.
    """
    from tadvc.baselines import decode_frames, quality_vs_source, x265_sweep
    from tadvc.experiment import evaluate_sequence, frame_diagnostics, load_codec
    from tadvc.metrics import psnr

    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    size = tuple(CFG.get("image_size", [576, 1024]))
    codec = load_codec(CFG["checkpoint"], DEVICE)
    codec.eval()
    q = float(CFG.get("qstep_grid", [1.0])[0])

    clip_rows: list[dict] = []
    gop_rows: list[dict] = []
    x265_rows: list[dict] = []
    track_rows: list[dict] = []
    for spec in CFG["eval_clips"]:
        label = f"{name}-{spec['seq']}-{spec['start']}"
        clip_dir, gt = materialise_clip(root, name, spec["seq"], spec["start"], spec["n"], size, label)
        clip = load_clip_tensor(clip_dir, spec["n"], size)
        frames = frame_diagnostics(codec, clip, {**CFG, "qstep_res": q, "qstep_mv": q}, DEVICE)
        clip_rows.append({"clip": label, "bpp": sum(f["bpp"] for f in frames) / len(frames),
                          "psnr": sum(f["psnr"] for f in frames) / len(frames),
                          "i_bpp": sum(f["bpp"] for f in frames if f["intra"]) / max(sum(1 for f in frames if f["intra"]), 1),
                          "mv_bpp": sum(f["mv_bpp"] for f in frames) / len(frames),
                          "res_bpp": sum(f["res_bpp"] for f in frames) / len(frames)})
        for position in range(int(CFG.get("gop", 8))):
            group = [f for f in frames if f["gop_pos"] == position]
            if not group:
                continue
            gop_rows.append({
                "clip": label, "gop_pos": position,
                "psnr": sum(f["psnr"] for f in group) / len(group),
                "bpp": sum(f["bpp"] for f in group) / len(group),
                "mv_bpp": sum(f["mv_bpp"] for f in group) / len(group),
                "res_bpp": sum(f["res_bpp"] for f in group) / len(group),
                "n": len(group),
            })
        log(f"  {label}: bpp={clip_rows[-1]['bpp']:.4f} psnr={clip_rows[-1]['psnr']:.2f} "
            f"i_bpp={clip_rows[-1]['i_bpp']:.4f} mv={clip_rows[-1]['mv_bpp']:.4f} res={clip_rows[-1]['res_bpp']:.4f}")

        # --- x265 in the same geometry, same frames, same PSNR domain
        for row in x265_sweep(clip_dir, CFG.get("crf_grid", [28, 33, 38, 44]), OUT / "diag" / label / "x265",
                              fps=read_fps(seq_dir(root, spec["seq"], name)),
                              preset=CFG.get("x265_preset", "medium")):
            decoded = decode_frames(row.path, image_size=size)
            src = clip.numpy()
            dec = decoded.numpy()
            n = min(len(src), len(dec))
            same_domain_psnr = float(psnr(torch.from_numpy(src[:n]), torch.from_numpy(dec[:n])).mean())
            x265_rows.append({"clip": label, "crf": row.crf, "bpp": row.bpp, "kbps": row.kbps,
                              "bytes": row.n_bytes, "frames": row.n_frames,
                              "encoded_wh": [row.width, row.height], "psnr_same_domain": same_domain_psnr})
            log(f"  {label} x265 crf{row.crf}: bpp={row.bpp:.4f} {row.width}x{row.height} "
                f"psnr_same_domain={same_domain_psnr:.2f}")

        # --- tracking split: raw / codec / x265 at one CRF
        raw = track_and_score("raw", clip_dir, gt, OUT / "diag" / label / "raw", CFG.get("tracker", {}))
        track_rows.append({"clip": label, "method": "raw", **raw})
        (OUT / "diag.json").write_text(json.dumps(
            {"run_id": CFG.get("run_id", "diag"), "cfg": CFG, "clips": clip_rows,
             "gop": gop_rows, "x265": x265_rows, "tracking": track_rows}, indent=2))
        point = evaluate_sequence(CFG, codec, clip_dir, OUT / "diag" / label / f"codec-q{q}", DEVICE,
                                  frames=clip, label=label)
        codec_pred = Path(point["frames_dir"])
        codec_track = track_and_score("codec", codec_pred, gt, OUT / "diag" / label / "codec", CFG.get("tracker", {}))
        track_rows.append({"clip": label, "method": "tadvc", "bpp": point["bpp"], "psnr": point["psnr"], **codec_track})
        enc = x265_sweep(clip_dir, [CFG.get("track_crf", 28)], OUT / "diag" / label / "x265-track",
                         fps=read_fps(seq_dir(root, spec["seq"], name)), preset=CFG.get("x265_preset", "medium"))[0]
        frames_dec = decode_frames(enc.path, image_size=size)
        import numpy as np
        from PIL import Image
        decoded_dir = Path(OUT / "diag" / label / "x265-track" / "frames")
        decoded_dir.mkdir(parents=True, exist_ok=True)
        for index in range(frames_dec.shape[0]):
            Image.fromarray((frames_dec[index].permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")).save(
                decoded_dir / f"{index + 1:06d}.png")
        x265_track = track_and_score(f"x265-crf{enc.crf}", decoded_dir, gt, OUT / "diag" / label / "x265-track",
                                     CFG.get("tracker", {}))
        track_rows.append({"clip": label, "method": "x265", "bpp": enc.bpp, "psnr": None, **x265_track})

    payload = {"run_id": CFG.get("run_id", "diag"), "cfg": CFG, "clips": clip_rows,
               "gop": gop_rows, "x265": x265_rows, "tracking": track_rows}
    (OUT / "diag.json").write_text(json.dumps(payload, indent=2))
    log(json.dumps({"clips": len(clip_rows), "gop_rows": len(gop_rows),
                    "x265_points": len(x265_rows), "tracking_rows": len(track_rows)}))


def stage_entropy_check() -> None:
    """CompressAI GaussianConditional + EntropyBottleneck: forward, backward, aux loss."""
    from tadvc.codec import CodecConfig, TADVCCodec
    from tadvc.losses import tadvc_loss

    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    size = tuple(CFG.get("image_size", [576, 1024]))
    directory = seq_dir(root, "09", name)
    from PIL import Image
    import numpy as np

    files = sorted((directory / "img1").glob("*.jpg"), key=lambda p: int(p.stem))[:2]
    frames = torch.stack([
        torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((size[1], size[0])))) for f in files
    ]).permute(0, 3, 1, 2).float() / 255.0

    report = {}
    for kind in ("hyperprior", "compressai"):
        codec = TADVCCodec(CodecConfig(flow="learned", latent_channels=32, hidden_channels=32,
                                       mv_channels=8, entropy=kind)).train()
        out = codec(frames[:1], None, qstep_res=1.0)
        terms = tadvc_loss(out, frames[:1], None, lambda_vis=400.0, rho_task=0.0, lambda_gate=0.0)
        terms["total"].backward()
        grads = sum(1 for p in codec.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        row = {
            "entropy": kind,
            "bits": round(float(out.bits_total.detach()), 1),
            "bpp": round(float(out.bits_total.detach()) / (576 * 1024), 4),
            "aux": round(float(out.aux.detach()), 3),
            "params_with_grad": grads,
            "black_pixel_psnr": round(float(__import__("tadvc.metrics", fromlist=["psnr"]).psnr(frames[:1], out.recon).mean()), 2),
        }
        log(json.dumps(row))
        assert row["bits"] > 0, row
        assert grads > 10, row
        report[kind] = row
    assert report["compressai"]["aux"] >= 0.0, report
    (OUT / "entropy_check.json").write_text(json.dumps(report, indent=2))


def stage_rate() -> None:
    """A3: isolate why the bitrate did not follow lambda in v2."""
    from tadvc.experiment import evaluate_sequence, train_codec
    from tadvc.metrics import spearman

    device = DEVICE
    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    seq = seq_dir(root, CFG.get("rate_seq", "09"), name)
    seq_dirs = resolve_training_sequences(root, CFG)
    max_frames = int(CFG.get("max_frames", 120))
    report: dict[str, object] = {"stage": "rate", "config": CFG}

    def train_arm(tag: str, cfg: dict):
        summary = train_codec(cfg, OUT / "rate" / tag, device, log=log)
        return _load_codec(summary["checkpoint"], device), summary

    # (1) lambda_vis as the only knob, task loss off
    arms = []
    for lam in CFG.get("lambda_vis_grid", [25.0, 100.0, 400.0, 1600.0]):
        cfg = {**CFG, "lambda_vis": lam, "rho_task": 0.0, "use_gate": True, "seq_dirs": seq_dirs}
        codec, summary = train_arm(f"lam{lam:g}", cfg)
        row = evaluate_sequence(cfg, codec, seq, OUT / "rate" / f"lam{lam:g}" / "eval", device,
                                max_frames=max_frames, save_frames=False)
        row.update({"lambda_vis": lam, "train_rate": summary["history"][-1]["rate_bpp"],
                    "train_visual": summary["history"][-1]["visual"]})
        arms.append(row)
        report["experiments"] = {"lambda_vis": arms}
    report["spearman_lambda_bpp"] = spearman([a["lambda_vis"] for a in arms], [a["bpp"] for a in arms])
    log(f"spearman(lambda_vis, bpp) = {report['spearman_lambda_bpp']:.3f}")

    # (2) lambda_task swept alone at a fixed lambda_vis: does the task weight move the rate?
    task_rows = []
    for rho in CFG.get("rho_task_grid", [0.0, 0.1, 1.0]):
        cfg = {**CFG, "lambda_vis": float(CFG.get("task_probe_lambda", 100.0)),
               "rho_task": rho, "seq_dirs": seq_dirs}
        codec, summary = train_arm(f"rho{rho:g}", cfg)
        row = evaluate_sequence(cfg, codec, seq, OUT / "rate" / f"rho{rho:g}" / "eval", device,
                                max_frames=max_frames, save_frames=False)
        row["rho_task"] = rho
        task_rows.append(row)
    report["experiments"]["rho_task"] = task_rows

    # (3) gate on/off at the same budget: does gating competently change rate/quality?
    gate_rows = []
    for use_gate in (False, True):
        cfg = {**CFG, "use_gate": use_gate, "codec": {**CFG.get("codec", {}), "use_gate": use_gate},
               "seq_dirs": seq_dirs}
        codec, summary = train_arm(f"gate{int(use_gate)}", cfg)
        row = evaluate_sequence(cfg, codec, seq, OUT / "rate" / f"gate{int(use_gate)}" / "eval", device,
                                max_frames=max_frames, save_frames=False)
        row["use_gate"] = use_gate
        gate_rows.append(row)
    report["experiments"]["gate"] = gate_rows

    (OUT / "rate_report.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report, indent=2))


def _aggregate(results: list[dict]) -> dict[str, list[dict]]:
    """Group per-clip rows into one curve point per (method, parameter) with a std."""
    groups: dict[str, dict[tuple, list[dict]]] = {}
    for row in results:
        key = (row["method"], row.get("qstep"), row.get("crf"))
        groups.setdefault(row["method"], {}).setdefault(key, []).append(row)
    curves: dict[str, list[dict]] = {}
    for method, buckets in groups.items():
        points = []
        for (_, qstep, crf), rows in sorted(buckets.items(), key=lambda kv: str(kv[0])):
            def mean(key: str) -> float:
                vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r.get(key) == r.get(key)]
                return float(sum(vals) / len(vals)) if vals else float("nan")

            def std(key: str) -> float:
                vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r.get(key) == r.get(key)]
                if len(vals) < 2:
                    return float("nan")  # never print a fabricated 0.0
                m = sum(vals) / len(vals)
                return float((sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5)

            mota_std, hota_std = std("mota"), std("hota")
            n = len(rows)
            # 95% CI of the clip mean with a small-n t multiplier, so a 1-point "win"
            # cannot be read as an effect when the CI is +-10
            t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n, 1.96)
            points.append({
                "method": method, "qstep": qstep, "crf": crf, "clips": n,
                **{key: mean(key) for key in ("bpp", "psnr", "msssim", "mota", "idf1", "hota", "fp", "fn", "idsw")},
                **{f"{key}_std": std(key) for key in ("mota", "hota", "psnr")},
                "mota_ci95": t * mota_std / (n ** 0.5) if n > 1 else float("nan"),
                "hota_ci95": t * hota_std / (n ** 0.5) if n > 1 else float("nan"),
                "per_seq": {
                    seq: {
                        key: float(sum(r[key] for r in rows if r["seq"] == seq) / max(sum(1 for r in rows if r["seq"] == seq), 1))
                        for key in ("bpp", "psnr", "mota", "hota")
                    }
                    for seq in sorted({r["seq"] for r in rows})
                },
            })
        curves[method] = points
    return curves


def stage_run() -> None:
    from tadvc.baselines import decode_frames, x265_sweep
    from tadvc.metrics import bd_psnr, bd_rate
    from tadvc.experiment import evaluate_sequence, train_codec

    device = DEVICE
    size = tuple(CFG.get("image_size", [576, 1024]))
    name = CFG.get("dataset", "MOT17")
    root = dataset_root(name)
    cfg = {**CFG, "seq_dirs": resolve_training_sequences(root, CFG)}
    lambdas = [float(v) for v in (CFG.get("lambda_grid") or [cfg.get("lambda_vis", 1.0)])]
    models: list[tuple[float, object]] = []
    summaries = []
    for lam in lambdas:
        run_cfg = {**cfg, "lambda_vis": lam}
        tag = OUT / "train" if len(lambdas) == 1 else OUT / "train" / f"lam{lam:g}"
        log(f"training lambda_vis={lam} -> {tag}")
        run_summary = train_codec(run_cfg, tag, device, log=log)
        summaries.append(run_summary)
        models.append((lam, _load_codec(run_summary["checkpoint"], device)))
    summary = summaries[0] if len(summaries) == 1 else {"runs": summaries}
    codec = models[0][1]

    eval_seqs = {spec["seq"] for spec in CFG["eval_clips"]}
    overlap = eval_seqs & set(CFG.get("train_seqs", []))
    assert not overlap, f"train/eval sequence overlap: {sorted(overlap)}"

    results: list[dict] = []
    for spec in CFG["eval_clips"]:
        seq_label = f"{name}-{spec['seq']}"
        available = len(list((seq_dir(root, spec["seq"], name) / "img1").glob("*.jpg")))
        n = int(spec["n"])
        if spec["start"] + n - 1 > available:
            n = max(available - int(spec["start"]) + 1, 0)
            log(f"clip {seq_label}@{spec['start']} clamped to {n} frames ({available} available)")
        if n < 10:
            log(f"skipping clip {seq_label}@{spec['start']}: only {n} frames")
            continue
        spec = {**spec, "n": n}
        clip_dir, clip_gt_path = materialise_clip(
            root, name, spec["seq"], spec["start"], spec["n"], size,
            f"{seq_label}-{spec['start']}",
        )
        base = OUT / "eval" / f"{seq_label}-{spec['start']}"
        log(f"clip {seq_label} @ {spec['start']} ({spec['n']} frames)")

        fps = read_fps(seq_dir(root, spec["seq"], name))
        raw = track_and_score("raw", clip_dir, clip_gt_path, base / "raw", CFG.get("tracker", {}))
        results.append({"method": "raw", "seq": seq_label, "start": spec["start"], "bpp": float("nan"),
                        "psnr": float("inf"), "msssim": 1.0, **raw})

        clip_tensor = load_clip_tensor(clip_dir, spec["n"], size)
        for lam, model in models:
            codec = model
            q = float(CFG.get("qstep_grid", [1.0])[0])
            point = evaluate_sequence({**cfg, "qstep_res": q, "qstep_mv": q}, codec, clip_dir,
                                      base / f"codec-lam{lam:g}", DEVICE, frames=clip_tensor,
                                      label=f"{seq_label}-lam{lam:g}")
            clip_bpp = point["bpp"]
            log(f"  codec lam={lam:g}: bpp={clip_bpp:.4f} psnr={point['psnr']:.2f} msssim={point['msssim']:.4f}")
            assert 1e-5 < clip_bpp < 12.0, f"implausible bpp {clip_bpp}"
            clip_pred = Path(point["frames_dir"])
            track = track_and_score(f"codec-lam{lam:g}", clip_pred, clip_gt_path,
                                    base / f"codec-lam{lam:g}" / "track", CFG.get("tracker", {}))
            results.append({"method": "tadvc", "qstep": q, "lambda_vis": lam, "seq": seq_label,
                            "start": spec["start"], "bpp": clip_bpp, "psnr": point["psnr"],
                            "msssim": point["msssim"], **track})
            import shutil
            shutil.rmtree(clip_pred, ignore_errors=True)

        for q in ([] if CFG.get("lambda_grid") else CFG.get("qstep_grid", [0.5, 1.0, 2.0, 4.0])):
            # encode exactly the clip that is tracked, at the clip's own resolution, so rate,
            # PSNR and MOTA describe the same frames and nothing outside the window hits disk
            point = evaluate_sequence({**cfg, "qstep_res": q, "qstep_mv": q}, codec, clip_dir,
                                      base / f"codec-q{q}", DEVICE, frames=clip_tensor,
                                      label=f"{seq_label}-q{q}")
            clip_bpp = point["bpp"]
            log(f"  codec q={q}: bpp={clip_bpp:.4f} psnr={point['psnr']:.2f} msssim={point['msssim']:.4f}")
            if clip_bpp > 4.0:
                log(f"  WARNING high rate at q={q}: {clip_bpp:.2f} bpp (weak entropy model at this budget)")
            assert 1e-5 < clip_bpp < 12.0, f"implausible bpp {clip_bpp}: check the entropy model"
            clip_pred = Path(point["frames_dir"])
            track = track_and_score(f"codec-q{q}", clip_pred, clip_gt_path, base / f"codec-q{q}" / "track",
                                    CFG.get("tracker", {}))
            results.append({"method": "tadvc", "qstep": q, "seq": seq_label, "start": spec["start"],
                            "bpp": clip_bpp, "psnr": point["psnr"], "msssim": point["msssim"], **track})
            import shutil
            shutil.rmtree(clip_pred, ignore_errors=True)

        for row in x265_sweep(
            clip_dir,
            CFG.get("crf_grid", [28, 32, 36, 40, 44]),
            base / "x265",
            fps=fps,
            preset=CFG.get("x265_preset", "medium"),
        ):
            decoded = base / "x265" / f"crf{row.crf}-frames"
            decoded.mkdir(parents=True, exist_ok=True)
            frames = decode_frames(row.path, image_size=size)
            import numpy as np
            from PIL import Image
            for index in range(frames.shape[0]):
                Image.fromarray((frames[index].permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")).save(
                    decoded / f"{index + 1:06d}.png"
                )
            q = quality(clip_dir, decoded)
            log(f"  x265 crf{row.crf}: bpp={row.bpp:.4f} kbps={row.kbps:.1f} psnr={q['psnr']:.2f} "
                f"msssim={q['msssim']:.4f} bytes={row.n_bytes}")
            track = track_and_score(f"x265-crf{row.crf}", decoded, clip_gt_path, base / "x265" / f"crf{row.crf}",
                                    CFG.get("tracker", {}))
            results.append({"method": "x265", "crf": row.crf, "seq": seq_label, "start": spec["start"],
                            "bpp": row.bpp, "kbps": row.kbps, "n_bytes": row.n_bytes, **q, **track})
            import shutil
            shutil.rmtree(decoded, ignore_errors=True)

    curves = _aggregate(results)
    bd: dict[str, float] = {}
    try:
        x265_curve = sorted(curves.get("x265", []), key=lambda p: p["bpp"])
        for method, points in curves.items():
            if method == "x265" or len(points) < 4:
                continue
            pts = sorted(points, key=lambda p: p["bpp"])
            bd[f"{method}_vs_x265_rate"] = bd_rate(
                [p["bpp"] for p in pts], [p["psnr"] for p in pts],
                [p["bpp"] for p in x265_curve], [p["psnr"] for p in x265_curve],
            )
            bd[f"{method}_vs_x265_psnr"] = bd_psnr(
                [p["bpp"] for p in pts], [p["psnr"] for p in pts],
                [p["bpp"] for p in x265_curve], [p["psnr"] for p in x265_curve],
            )
    except Exception as exc:  # noqa: BLE001
        bd["error"] = str(exc)
        log(f"BD-rate failed: {exc}")

    payload = {"run_id": RUN_ID, "cfg": CFG, "train": summary, "results": results, "curves": curves, "bd": bd}
    (OUT / "results.json").write_text(json.dumps(payload, indent=2))
    header = ["method", "seq", "start", "qstep", "crf", "bpp", "psnr", "msssim", "mota", "idf1", "hota", "fp", "fn", "idsw"]
    lines = [",".join(header)] + [",".join(str(r.get(k, "")) for k in header) for r in results]
    (OUT / "summary.csv").write_text("\n".join(lines) + "\n")
    plot_curves(curves, OUT / "rd_curves.png")
    log(json.dumps({"bd": bd, "curves": {k: len(v) for k, v in curves.items()}}, indent=2))


def plot_curves(curves: dict[str, list[dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method, points in curves.items():
        pts = sorted([p for p in points if p["bpp"] == p["bpp"]], key=lambda p: p["bpp"])
        if not pts:
            continue
        bpp = [p["bpp"] for p in pts]
        axes[0].plot(bpp, [p["psnr"] for p in pts], marker="o", label=method)
        axes[1].plot(bpp, [p["mota"] for p in pts], marker="o", label=method)
    axes[0].set(xlabel="bpp", ylabel="PSNR (dB)", title="Rate-PSNR")
    axes[1].set(xlabel="bpp", ylabel="MOTA", title="Rate-Task")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main() -> None:
    stage = CFG["stage"]
    log(f"stage={stage} run_id={RUN_ID} device={DEVICE}")
    try:
        {"prep": stage_prep, "smoke": stage_smoke, "rate": stage_rate,
         "intra_check": stage_intra_check, "entropy_check": stage_entropy_check, "diag": stage_diag,
         "run": stage_run, "mot20": stage_run}[stage]()
    except Exception as exc:  # noqa: BLE001
        import traceback

        (OUT / "error.txt").write_text(traceback.format_exc())
        log(f"FAILED: {exc.__class__.__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
