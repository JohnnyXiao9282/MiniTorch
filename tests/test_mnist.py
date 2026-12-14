import gzip
import os

import numpy as np
import pytest

from minitorch.data.mnist import load_images, load_labels


def write_gzip(path, header_size, payload):
    with gzip.open(path, "wb") as file:
        file.write(bytes(header_size) + payload)


def test_load_images_shape_and_scale(tmp_path):
    path = str(tmp_path / "images.gz")
    pixels = np.array([0] * 784 + [255] * 784, dtype=np.uint8)
    write_gzip(path, 16, pixels.tobytes())
    images = load_images(path)
    assert images.shape == (2, 784)
    assert images.min() == 0.0
    assert images.max() == 1.0


def test_load_labels_values(tmp_path):
    path = str(tmp_path / "labels.gz")
    write_gzip(path, 8, bytes([5, 0, 4]))
    assert list(load_labels(path)) == [5, 0, 4]


REAL_IMAGES = "data/train-images-idx3-ubyte.gz"
REAL_LABELS = "data/train-labels-idx1-ubyte.gz"


@pytest.mark.skipif(not os.path.exists(REAL_IMAGES), reason="MNIST not downloaded")
def test_real_mnist_shapes():
    assert load_images(REAL_IMAGES).shape == (60000, 784)
    assert load_labels(REAL_LABELS).shape == (60000,)


@pytest.mark.skipif(not os.path.exists(REAL_LABELS), reason="MNIST not downloaded")
def test_real_mnist_first_labels():
    assert list(load_labels(REAL_LABELS)[:5]) == [5, 0, 4, 1, 9]
