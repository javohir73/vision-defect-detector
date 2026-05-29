import torch

from src.generate_images import make_image
from src.model import DefectCNN


def test_generated_image_size():
    image = make_image(defect=True, seed=1)
    assert image.size == (64, 64)


def test_model_output_shape():
    model = DefectCNN()
    batch = torch.zeros((4, 3, 64, 64))
    output = model(batch)
    assert output.shape == (4, 2)
