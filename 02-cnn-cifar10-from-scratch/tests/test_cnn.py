"""Fast checks on the CPU, without downloading CIFAR-10."""

import torch
from PIL import Image

from src.data import make_transform, to_picture
from src.gradcam import gradcam
from src.model import SmallCNN, count_parameters


def test_model_gives_10_scores_per_photo():
    model = SmallCNN()
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_model_is_small():
    # a "small" CNN: about 1.2 million numbers to learn
    assert 1_000_000 < count_parameters(SmallCNN()) < 1_500_000


def test_augmentation_changes_the_photo_and_plain_does_not():
    picture = Image.fromarray(torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8).numpy())
    plain = make_transform(False)
    augmented = make_transform(True)
    torch.manual_seed(0)
    # the plain transform always gives the same tensor
    assert torch.equal(plain(picture), plain(picture))
    # the augmented one gives different tensors (of the same shape) most of the time
    outputs = [augmented(picture) for _ in range(5)]
    assert all(out.shape == (3, 32, 32) for out in outputs)
    assert any(not torch.equal(outputs[0], out) for out in outputs[1:])


def test_to_picture_undoes_the_normalisation():
    pixels = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8).numpy()
    back = to_picture(make_transform(False)(Image.fromarray(pixels)))
    assert back.shape == (32, 32, 3)
    # back to 0-255, the same pixels within rounding
    assert abs(back * 255 - pixels).max() < 1


def test_model_can_learn_a_tiny_batch():
    # a model that works must be able to memorise 16 photos; if not, something is broken
    torch.manual_seed(0)
    model = SmallCNN(dropout=0.0)
    images, labels = torch.randn(16, 3, 32, 32), torch.arange(16) % 10
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    assert (model(images).argmax(1) == labels).float().mean() == 1.0


def test_gradcam_gives_one_heatmap_per_photo_between_0_and_1():
    model = SmallCNN()
    heatmaps, classes = gradcam(model, model.last_conv_block(), torch.randn(3, 3, 32, 32))
    assert heatmaps.shape == (3, 32, 32)
    assert classes.shape == (3,)
    assert heatmaps.min() >= 0 and heatmaps.max() <= 1
