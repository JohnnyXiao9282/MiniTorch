import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.core.value import Value
from minitorch.nn.functional import softmax


def mse_loss(predictions, targets):
    total = Value(0)
    
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / len(predictions)


def tensor_mse_loss(predictions, targets):
    difference = predictions - targets
    return (difference * difference).sum() * Tensor(1.0 / difference.data.size)


def cross_entropy_loss(scores, labels):
    probabilities = softmax(scores)
    one_hot = Tensor(np.eye(10)[np.array(labels.data, dtype=int)])
    actual = (probabilities * one_hot).sum_rows()
    losses = -actual.log()
    return losses.sum() * Tensor(1.0 / losses.data.size)
