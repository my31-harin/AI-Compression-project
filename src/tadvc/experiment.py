"""Training and evaluation loops for the v2 codec.

Everything is driven by a plain dict loaded from YAML so a Kaggle kernel can
override a handful of keys without new code paths.

ponytail: the rate knob is the quantization step (qstep), not a bisection on
lambda. Matching bitrates across configurations is done by evaluating the same
qstep grid and interpolating, which is what BD-rate already assumes. Add a
lambda bisection only if a *single* operating point must be hit exactly.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

from .codec import CodecConfig, TADVCCodec
from .data_mot import load_clip, mask_from_boxes
from .losses import tadvc_loss
from .metrics import msssim, psnr


FROZEN_PREFIXES = ("flow_net._raft.",)


def codec_state(codec: TADVCCodec) -> dict:
    """State dict without the lazily-created frozen backbone (rebuilt, never trained)."""
    return {k: v for k, v in codec.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}


def load_codec(checkpoint: str | Path, device: torch.device) -> TADVCCodec:
    """Rebuild the codec from a checkpoint, ignoring only the frozen backbone."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    codec = TADVCCodec(CodecConfig(**state["cfg"]["codec"])).to(device)
    own = codec.state_dict()
    filtered = {k: v for k, v in state["state"].items() if k in own}
    missing = sorted(set(own) - set(filtered))
    if missing:
        raise RuntimeError(f"checkpoint is missing {len(missing)} tensors, first: {missing[:3]}")
    codec.load_state_dict(filtered)
    return codec.eval()


def build_codec(cfg: dict, device: torch.device) -> TADVCCodec:
    codec_cfg = dict(cfg.get("codec", {}))
    codec_cfg.setdefault("gop", cfg.get("gop", 8))
    codec_cfg["use_gate"] = bool(codec_cfg.get("use_gate", True) and cfg.get("use_gate", True))
    return TADVCCodec(CodecConfig(**codec_cfg)).to(device)


def _crop(frames: Tensor, masks: Tensor, crop: tuple[int, int]) -> tuple[Tensor, Tensor]:
    h, w = frames.shape[-2:]
    ch, cw = min(crop[0], h), min(crop[1], w)
    if (ch, cw) == (h, w):
        return frames, masks
    top = torch.randint(0, h - ch + 1, (1,)).item()
    left = torch.randint(0, w - cw + 1, (1,)).item()
    return frames[..., top : top + ch, left : left + cw], masks[..., top : top + ch, left : left + cw]


def sample_batch(clips: list, batch_size: int, n_frames: int, crop: tuple[int, int], gop: int):
    """Sample ``batch_size`` short clips of ``n_frames`` consecutive frames."""
    frames, masks = [], []
    for _ in range(batch_size):
        clip = clips[torch.randint(len(clips), (1,)).item()]
        total = clip.frames.shape[0]
        n = min(n_frames, total)
        start = torch.randint(0, max(total - n, 1), (1,)).item()
        start = (start // gop) * gop
        idx = list(range(start, min(start + n, total)))
        seq = clip.frames[idx]
        m = torch.stack([mask_from_boxes(clip.boxes[i], (seq.shape[-2], seq.shape[-1]), dilate=2) for i in idx])
        seq, m = _crop(seq, m, crop)
        frames.append(seq)
        masks.append(m)
    return torch.stack(frames), torch.stack(masks)


def train_codec(cfg: dict, out_dir: str | Path, device: torch.device, log=print) -> dict:
    from .tracker import FrozenYOLOFeatures, feature_distill_loss

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    torch.backends.cudnn.benchmark = True

    codec = build_codec(cfg, device)
    cfg["codec"] = asdict(codec.cfg)   # the checkpoint must rebuild the exact module tree
    codec.train()
    use_task = bool(cfg.get("use_task", True))
    extractor = None
    if use_task:
        extractor = FrozenYOLOFeatures(cfg.get("tracker_weights", "yolov8s.pt")).to(device)
        log(f"task loss: frozen YOLOv8s feature distillation ({sum(p.numel() for p in extractor.parameters())/1e6:.1f}M frozen params)")
    else:
        log("task loss: off")

    params = [p for p in codec.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(cfg.get("lr", 1e-4)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(cfg.get("iters", 2000)), 1))

    seq_dirs = [Path(p) for p in cfg.get("seq_dirs") or []]
    if not seq_dirs:
        raise ValueError("cfg['seq_dirs'] is empty: resolve the MOT sequences before training")
    # training resolution is separate from evaluation resolution: five MOT17 sequences
    # at 576p float32 are ~12 GB of RAM, which thrashes the Kaggle machine before the
    # first iteration. Crops come from the training resolution; evaluation is full-res.
    train_size = tuple(cfg.get("train_image_size", cfg.get("image_size", (576, 1024))))
    clips = [
        load_clip(d, image_size=train_size, max_frames=cfg.get("max_frames"))
        for d in seq_dirs
    ]
    footprint = sum(c.frames.numel() * 4 for c in clips) / 1e9
    log(f"train clips: {[(c.seq, int(c.frames.shape[0])) for c in clips]} at {train_size} "
        f"({footprint:.2f} GB in RAM)")

    gop = int(cfg.get("gop", 8))
    n_frames = int(cfg.get("train_frames", 4))
    crop = tuple(cfg.get("crop", (256, 448)))
    iters = int(cfg.get("iters", 2000))
    history = []
    log_path = out_dir / "train_log.csv"
    log_path.write_text("step,qstep,loss,rate_bpp,visual,task,gate,elapsed_s\n")
    ckpt_every = int(cfg.get("ckpt_every", 0))
    started = time.time()
    for step in range(iters):
        qstep_grid = cfg.get("qstep_train") or [float(cfg.get("qstep_res", 1.0))]
        qstep = float(qstep_grid[torch.randint(len(qstep_grid), (1,)).item()])
        frames, masks = sample_batch(clips, int(cfg.get("batch_size", 2)), n_frames, crop, gop)
        frames = frames.to(device)
        masks = masks.to(device)
        reference = None
        totals = []
        for t in range(frames.shape[1]):
            out = codec(
                frames[:, t],
                reference,
                qstep_res=qstep,
                qstep_mv=min(qstep, float(cfg.get("qstep_mv", 0.5))),
            )
            reference = out.recon.detach()
            terms = tadvc_loss(
                out,
                frames[:, t],
                masks[:, t],
                lambda_vis=float(cfg.get("lambda_vis", 1.0)),
                rho_task=float(cfg.get("rho_task", 0.1)),
                lambda_task=cfg.get("lambda_task"),
                lambda_gate=float(cfg.get("lambda_gate", 0.05)),
                task_fn=(lambda rec, orig: feature_distill_loss(extractor, rec, orig)) if use_task else None,
                gate_loss_fn=(codec.gate.gate_loss if codec.gate is not None else None),
            )
            totals.append(terms)
        loss = torch.stack([t["total"] for t in totals]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % int(cfg.get("log_every", 25)) == 0 or step == iters - 1:
            row = {
                "step": step,
                "qstep": qstep,
                "loss": float(loss.detach()),
                "rate_bpp": float(torch.stack([t["rate"] for t in totals]).mean().detach()),
                "visual": float(torch.stack([t["visual"] for t in totals]).mean().detach()),
                "task": float(torch.stack([t["task"] for t in totals]).mean().detach()),
                "gate": float(torch.stack([t["gate"] for t in totals]).mean().detach()),
                "elapsed_s": round(time.time() - started, 1),
            }
            history.append(row)
            with log_path.open("a") as handle:
                handle.write(",".join(str(row[k]) for k in
                                      ("step", "qstep", "loss", "rate_bpp", "visual", "task", "gate", "elapsed_s")) + "\n")
            log(json.dumps(row))
        if ckpt_every and step and step % ckpt_every == 0:
            torch.save({"cfg": cfg, "state": codec_state(codec), "step": step}, out_dir / "checkpoint_latest.pt")

    ckpt = out_dir / "checkpoint.pt"
    torch.save({"cfg": cfg, "state": codec_state(codec)}, ckpt)
    summary = {"checkpoint": str(ckpt), "history": history, "iters": iters, "seconds": round(time.time() - started, 1)}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


@torch.no_grad()
def evaluate_sequence(
    cfg: dict,
    codec: TADVCCodec,
    seq_dir: str | Path,
    out_dir: str | Path,
    device: torch.device,
    max_frames: int | None = None,
    use_gate: bool | None = None,
    save_frames: bool = True,
    frames: Tensor | None = None,
    label: str | None = None,
) -> dict:
    """Encode one sequence frame by frame, reporting proxy bpp / PSNR / MS-SSIM.

    Streaming on purpose: a 525-frame 576p clip plus float64 MS-SSIM maps is >10 GB,
    which gets the Kaggle worker killed. Frames are written as they are produced and
    the metrics are accumulated per frame.
    """
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = tuple(cfg.get("image_size", (576, 1024)))
    if frames is not None:
        seq_label = label or "clip"
        total = frames.shape[0]
        clip_frames = frames
    else:
        clip = load_clip(seq_dir, image_size=size, max_frames=max_frames)
        seq_label = label or clip.seq
        total = clip.frames.shape[0]
        clip_frames = clip.frames
    gop = int(cfg.get("gop", 8))
    qstep_res = float(cfg.get("qstep_res", 1.0))
    qstep_mv = float(cfg.get("qstep_mv", 0.5))
    codec.eval()
    frame_dir = out_dir / "frames"
    if save_frames:
        frame_dir.mkdir(exist_ok=True)

    per_frame_bpp: list[float] = []
    psnr_values: list[float] = []
    msssim_values: list[float] = []
    intra = inter = 0
    mv_bits_total = res_bits_total = i_bits_total = 0.0
    reference = None
    for t in range(total):
        source = clip_frames[t].unsqueeze(0).to(device)
        if t % gop == 0:
            reference = None
        out = codec(source, reference, qstep_res=qstep_res, qstep_mv=qstep_mv, use_gate=use_gate)
        reference = out.recon
        pixels = source.shape[0] * source.shape[2] * source.shape[3]
        per_frame_bpp.append(float(out.bits_total) / pixels)
        if out.is_intra:
            i_bits_total += float(out.bits_total) / pixels
            intra += 1
        else:
            mv_bits_total += float(out.bits_mv) / pixels
            res_bits_total += float(out.bits_res) / pixels
            inter += 1
        psnr_values.append(float(psnr(source, out.recon).mean()))
        msssim_values.append(float(msssim(source, out.recon).mean()))
        if save_frames:
            arr = (out.recon[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
            Image.fromarray(arr).save(frame_dir / f"{t + 1:06d}.png")

    total_bpp = sum(per_frame_bpp) / max(len(per_frame_bpp), 1)
    result = {
        "seq": seq_label,
        "frames": int(total),
        "bpp": total_bpp,
        "mv_bpp": mv_bits_total / max(inter, 1),
        "res_bpp": res_bits_total / max(inter, 1),
        "i_bpp": i_bits_total / max(intra, 1),
        "psnr": sum(psnr_values) / max(len(psnr_values), 1),
        "msssim": sum(msssim_values) / max(len(msssim_values), 1),
        "frames_dir": str(frame_dir),
        "bpp_per_frame": per_frame_bpp,
    }
    (out_dir / "codec_metrics.json").write_text(json.dumps(result, indent=2))
    return result


def rate_points(cfg: dict, codec: TADVCCodec, seq_dir: str | Path, qsteps: list[float], device: torch.device) -> list[dict]:
    """Evaluate one checkpoint across a quantization-step grid."""
    points = []
    for q in qsteps:
        run_cfg = dict(cfg)
        run_cfg["qstep_res"] = q
        run_cfg["qstep_mv"] = q
        row = evaluate_sequence(run_cfg, codec, seq_dir, Path(cfg.get("out_dir", "runs/point")) / f"q{q}", device, save_frames=False)
        row["qstep"] = q
        points.append(row)
    return points


@torch.no_grad()
def frame_diagnostics(
    codec: TADVCCodec,
    frames: Tensor,
    cfg: dict,
    device: torch.device,
) -> list[dict]:
    """Per-frame rate/quality with the GOP position, for I/P drift analysis.

    Returns one dict per frame: ``gop_pos``, ``intra``, ``bpp``, ``mv_bpp``, ``res_bpp``,
    ``psnr``. The codec walks the clip exactly as in :func:`evaluate_sequence`, so the
    numbers line up with the reported sequence rate.
    """
    gop = int(cfg.get("gop", 8))
    qstep_res = float(cfg.get("qstep_res", 1.0))
    qstep_mv = float(cfg.get("qstep_mv", 0.5))
    codec.eval()
    rows: list[dict] = []
    reference = None
    for index in range(frames.shape[0]):
        source = frames[index].unsqueeze(0).to(device)
        if index % gop == 0:
            reference = None
        out = codec(source, reference, qstep_res=qstep_res, qstep_mv=qstep_mv)
        reference = out.recon
        pixels = source.shape[0] * source.shape[2] * source.shape[3]
        rows.append({
            "frame": index + 1,
            "gop_pos": index % gop,
            "intra": bool(out.is_intra),
            "bpp": float(out.bits_total) / pixels,
            "mv_bpp": float(out.bits_mv) / pixels,
            "res_bpp": float(out.bits_res) / pixels,
            "psnr": float(psnr(source, out.recon).mean()),
        })
    return rows
