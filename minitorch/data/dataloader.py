import numpy as np

from minitorch.core.tensor import Tensor


class DataLoader:
    def __init__(self, images, labels, batch_size):
        self.images = images
        self.labels = labels
        self.batch_size = batch_size

    def __iter__(self):
        count = len(self.images)
        order = np.random.permutation(count)
        
        for start in range(0, count, self.batch_size):
            chosen = order[start:start + self.batch_size]
            yield Tensor(self.images[chosen]), Tensor(self.labels[chosen])
