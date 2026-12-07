from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data import VideoFolderDataset
from .metrics import psnr_float
from .model import TADVC
from .trainer import seed_everything, train


def _read_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _make_model(config: dict) -> TADVC:
    model = config["model"]
    return TADVC(
        latent_channels=int(model["latent_channels"]),
        hidden_channels=int(model["hidden_channels"]),
        flow_scale=float(model["flow_scale"]),
    )


def _dataset(data: str, config: dict, clip_length: int) -> VideoFolderDataset:
    settings = config["data"]
    return VideoFolderDataset(
        data,
        image_size=tuple(settings["image_size"]),
        clip_length=clip_length,
        extensions=tuple(settings["extensions"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="tadvc", description="Task-aware video compression prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train the rate-distortion prototype")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--config", default="configs/default.yaml")
    train_parser.add_argument("--output", default="runs/experiment")
    train_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    eval_parser = commands.add_parser("evaluate", help="evaluate reconstruction and proxy rate")
    eval_parser.add_argument("--data", required=True)
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--config", default="configs/default.yaml")
    eval_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = _read_config(args.config)
    seed_everything(int(config["seed"]))
    device = torch.device(args.device)
    model = _make_model(config)
    dataset = _dataset(args.data, config, clip_length=4)
    if args.command == "train":
        settings = config["training"]
        loader = DataLoader(
            dataset,
            batch_size=int(settings["batch_size"]),
            shuffle=True,
            num_workers=int(settings["workers"]),
            pin_memory=device.type == "cuda",
        )
        loss = config["loss"]
        if float(loss["lambda_task"]) > 0:
            raise SystemExit(
                "this CLI trains the v1 prototype and has no task-loss callback; use "
                "`from tadvc.experiment import train_codec` (v2) for lambda_task > 0"
            )
        train(
            model,
            loader,
            epochs=int(settings["epochs"]),
            learning_rate=float(settings["learning_rate"]),
            device=device,
            output_dir=Path(args.output),
            lambda_rate=float(loss["lambda_rate"]),
            lambda_visual=float(loss["lambda_visual"]),
            lambda_task=float(loss["lambda_task"]),
        )
        return

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    total_rate, total_psnr, count = 0.0, 0.0, 0
    with torch.no_grad():
        for clips in DataLoader(dataset, batch_size=1, shuffle=False):
            clips = clips.to(device)
            reconstructed, rate = model.encode_sequence(clips)
            total_rate += float(rate)
            total_psnr += psnr_float(clips, reconstructed)
            count += 1
    print({"estimated_bpp_proxy": total_rate / count, "psnr_db": total_psnr / count, "clips": count})


if __name__ == "__main__":
    main()
