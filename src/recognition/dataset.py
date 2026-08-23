from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A


class LabelConverterCTC:
    """
    Converts between text strings and label indices for CTC training.

    The charset file should contain one token per line. The first token is
    treated as the CTC blank symbol (commonly '-').
    """

    def __init__(self, charset_path: str | Path) -> None:
        charset_path = Path(charset_path)
        tokens = [
            line.strip("\n")
            for line in charset_path.read_text(encoding="utf-8").splitlines()
        ]
        if not tokens:
            raise ValueError(f"Empty charset at: {charset_path}")

        self.tokens: List[str] = tokens
        self.blank_token: str = tokens[0]
        self.blank_index: int = 0
        # Map characters to indices; blank occupies index 0
        self.char_to_index = {ch: idx for idx, ch in enumerate(tokens)}

    @property
    def num_classes(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> torch.Tensor:
        """Encode a string into indices (without inserting blanks)."""
        indices: List[int] = []
        for ch in text:
            if ch in self.char_to_index:
                indices.append(self.char_to_index[ch])
            # Unknown characters are skipped silently
        if not indices:
            # Ensure non-empty target for CTC (fallback to blank index)
            indices = [self.blank_index]
        return torch.tensor(indices, dtype=torch.long)

    def greedy_decode(self, logits: torch.Tensor) -> str:
        """
        Greedy decode from network output logits.

        Args:
            logits: Tensor [T, N, C] for a single item (N==1) or batched.
        Returns:
            Decoded string for the first item.
        """
        if logits.dim() == 3:  # [T, N, C]
            probs = logits.softmax(dim=-1)
            seq = probs.argmax(dim=-1)[:, 0].tolist()  # first item
        else:  # [T, C]
            probs = logits.softmax(dim=-1)
            seq = probs.argmax(dim=-1).tolist()

        # CTC collapse: remove repeats and blanks
        prev = None
        out_chars: List[str] = []
        for idx in seq:
            if idx != self.blank_index and idx != prev:
                out_chars.append(self.tokens[idx])
            prev = idx
        return "".join(out_chars)


class LPRDataset(Dataset):
    """
    License Plate Recognition dataset.

    The list file contains lines of the form: "relative/path\tlabel" and is
    expected to be located under the dataset root (e.g., CarDatabase/).
    """

    def __init__(
        self,
        list_file: str | Path,
        charset_path: str | Path,
        image_height: int = 48,
        image_width: int = 160,
        augment: bool = False,
    ) -> None:
        self.list_file = Path(list_file)
        self.base_dir = self.list_file.parent
        self.converter = LabelConverterCTC(charset_path)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.augment = augment

        # Stronger augmentation pipeline (applied after resize & pad)
        self.aug_transform: A.Compose | None = None
        if self.augment:
            self.aug_transform = A.Compose(
                [
                    A.OneOf(
                        [
                            A.GaussianBlur(blur_limit=(3, 7), p=0.5),
                            A.MotionBlur(blur_limit=(3, 7), p=0.5),
                        ],
                        p=0.35,
                    ),
                    A.ImageCompression(quality_lower=60, quality_upper=95, p=0.3),
                    A.GaussNoise(var_limit=(5.0, 20.0), p=0.3),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2, contrast_limit=0.2, p=0.3
                    ),
                    A.ShiftScaleRotate(
                        shift_limit=0.02,
                        scale_limit=0.02,
                        rotate_limit=3,
                        border_mode=cv2.BORDER_CONSTANT,
                        value=0,
                        p=0.3,
                    ),
                ]
            )

        self.samples: List[Tuple[Path, str]] = []
        with self.list_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rel_path, label = line.split("\t", 1)
                except ValueError:
                    # Skip malformed lines
                    continue
                img_path = (self.base_dir / rel_path).resolve()
                self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def _resize_and_pad(self, img: np.ndarray) -> np.ndarray:
        """
        Resize keeping aspect ratio to target height, then pad to target width.
        The image is expected to be a single-channel uint8 array.
        """
        h, w = img.shape[:2]
        scale = self.image_height / float(h)
        new_w = int(round(w * scale))
        new_w = max(1, new_w)

        img_resized = cv2.resize(
            img,
            (new_w, self.image_height),
            interpolation=cv2.INTER_LINEAR,
        )

        if new_w == self.image_width:
            return img_resized

        if new_w < self.image_width:
            pad_right = self.image_width - new_w
            padded = cv2.copyMakeBorder(
                img_resized, 0, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=0
            )
            return padded

        # If wider than target, center-crop to target width
        start = (new_w - self.image_width) // 2
        cropped = img_resized[:, start: start + self.image_width]
        return cropped

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            # In case of read failure, create a dummy image
            img = np.zeros((self.image_height, self.image_width), dtype=np.uint8)

        img = self._resize_and_pad(img)

        # Stronger augmentations (operate in BGR then back to GRAY)
        if self.augment and self.aug_transform is not None:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            auged = self.aug_transform(image=img_bgr)["image"]
            img = cv2.cvtColor(auged, cv2.COLOR_BGR2GRAY)

        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)  # [1, H, W]

        target_indices = self.converter.encode(label)

        return {
            "image": torch.from_numpy(img),  # [1, H, W]
            "label": label,
            "target": target_indices,  # [L]
            "image_path": str(img_path),
        }


def default_collate_fn(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    labels = [item["label"] for item in batch]
    targets = [item["target"] for item in batch]
    image_paths = [item["image_path"] for item in batch]

    # Pack targets for CTC: concatenate and keep lengths
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    targets_concat = (
        torch.cat(targets, dim=0)
        if len(targets) > 0
        else torch.empty(0, dtype=torch.long)
    )

    return {
        "images": images,  # [B, 1, H, W]
        "labels": labels,
        "targets": targets_concat,  # [sum(L_i)]
        "target_lengths": target_lengths,  # [B]
        "image_paths": image_paths,
    }
