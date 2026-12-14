import gzip

import numpy as np


def load_images(path):
    with gzip.open(path, "rb") as file:
        raw = file.read()
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(-1, 784) / 255.0


def load_labels(path):
    with gzip.open(path, "rb") as file:
        raw = file.read()
    return np.frombuffer(raw, dtype=np.uint8, offset=8)
