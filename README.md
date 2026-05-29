# Vision Defect Detector

Computer vision portfolio project that trains a small image classifier to detect simple synthetic manufacturing defects.

The project uses generated image data so anyone can run it without downloading a private dataset.

## What It Shows

- Synthetic image dataset creation
- PyTorch dataset and dataloader code
- CNN classifier
- Training loop with validation accuracy
- Unit tests for data generation and model output shape

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/generate_images.py
python src/train.py
pytest
```

## Why This Project Matters

Computer vision internships often require comfort with image tensors, datasets, labels, training loops, and evaluation. This repo keeps the idea simple but makes the ML workflow real.
