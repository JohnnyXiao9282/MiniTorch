import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.data.dataloader import DataLoader


def make_loader(count=10, batch_size=4):
    images = np.arange(count * 3, dtype=float).reshape(count, 3)
    labels = np.arange(count, dtype=float)
    return DataLoader(images, labels, batch_size)


def test_batches_are_tensors():
    images, labels = next(iter(make_loader()))
    assert isinstance(images, Tensor)
    assert isinstance(labels, Tensor)


def test_batch_shapes():
    images, labels = next(iter(make_loader()))
    assert images.data.shape == (4, 3)
    assert labels.data.shape == (4,)


def test_number_of_batches():
    assert len(list(make_loader(10, 4))) == 3


def test_last_batch_is_smaller():
    sizes = [images.data.shape[0] for images, labels in make_loader(10, 4)]
    assert sizes == [4, 4, 2]


def test_every_example_appears_once():
    seen = []
    for images, labels in make_loader(10, 4):
        seen += list(labels.data)
    assert sorted(seen) == list(range(10))


def test_images_and_labels_stay_matched():
    for images, labels in make_loader(10, 4):
        assert np.allclose(images.data[:, 0], labels.data * 3)
