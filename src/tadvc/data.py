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

    def _letterbox(self, image: Image.Image) -> Image.Image:
        """Resize preserving aspect ratio, then center-crop to ``image_size``.

        A plain ``resize`` squeezes 1920x1080 (1.78) into 256x448 (1.75) — a ~1.5%
        geometric distortion. Small, but any baseline compared against this dataset has
        to go through exactly the same transform, so it should not be there at all.
        """
        target_h, target_w = self.image_size
        width, height = image.size
        scale = max(target_w / width, target_h / height)
        resized = image.resize((max(int(round(width * scale)), target_w),
                                max(int(round(height * scale)), target_h)), Image.Resampling.BILINEAR)
        left = (resized.width - target_w) // 2
        top = (resized.height - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))

    def __getitem__(self, index: int) -> Tensor:
        frames = []
        for path in self.clips[index]:
            with Image.open(path) as image:
                frames.append(TF.to_tensor(self._letterbox(image.convert("RGB"))))
        return torch.stack(frames)
