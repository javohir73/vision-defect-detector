from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATA_DIR = Path("data/synthetic")
CLASSES = ["clean", "defect"]


def make_image(defect: bool, seed: int, size: int = 64) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.normal(205, 12, size=(size, size)).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(base, mode="L").convert("RGB")
    if defect:
        draw = ImageDraw.Draw(image)
        x = int(rng.integers(12, 42))
        y = int(rng.integers(12, 42))
        draw.rectangle([x, y, x + 12, y + 6], fill=(35, 35, 35))
    return image


def generate_dataset(samples_per_class: int = 120) -> None:
    for label in CLASSES:
        folder = DATA_DIR / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(samples_per_class):
            image = make_image(defect=label == "defect", seed=index + (1000 if label == "defect" else 0))
            image.save(folder / f"{label}_{index:04d}.png")


if __name__ == "__main__":
    generate_dataset()
    print(f"Wrote synthetic images to {DATA_DIR}")
