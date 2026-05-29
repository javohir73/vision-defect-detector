from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.generate_images import CLASSES, DATA_DIR, generate_dataset


class DefectDataset(Dataset):
    def __init__(self, root: Path = DATA_DIR) -> None:
        if not root.exists():
            generate_dataset(samples_per_class=40)
        self.samples: list[tuple[Path, int]] = []
        for label_index, label in enumerate(CLASSES):
            self.samples.extend((path, label_index) for path in sorted((root / label).glob("*.png")))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB").resize((64, 64))
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return tensor, torch.tensor(label, dtype=torch.long)
