from __future__ import annotations

from pathlib import Path

from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class VideoFolderDataset(Dataset[Tensor]):
    """Read fixed-length clips from sequence directories of RGB image files."""

    def __init__(
        self,
        root: str | Path,
        image_size: tuple[int, int] = (256, 448),
        clip_length: int = 4,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
    ):
        self.root = Path(root)
        self.image_size = image_size
        self.clip_length = clip_length
        allowed = {extension.lower() for extension in extensions}
        self.clips: list[list[Path]] = []
        if not self.root.exists():
            raise FileNotFoundError(f"dataset directory does not exist: {self.root}")
        for sequence in sorted(path for path in self.root.iterdir() if path.is_dir()):
            frames = sorted(path for path in sequence.iterdir() if path.suffix.lower() in allowed)
            for start in range(0, len(frames) - clip_length + 1, clip_length):
                self.clips.append(frames[start : start + clip_length])
        if not self.clips:
            raise ValueError(f"no complete {clip_length}-frame clips found under {self.root}")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> Tensor:
        frames = []
        for path in self.clips[index]:
            with Image.open(path) as image:
                image = image.convert("RGB").resize(
                    (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
                )
                frames.append(TF.to_tensor(image))
        return torch.stack(frames)
