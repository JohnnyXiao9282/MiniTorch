from minitorch.core.tensor import Tensor
from minitorch.core.value import Value


def mse_loss(predictions, targets):
    total = Value(0)
    
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / len(predictions)


def tensor_mse_loss(predictions, targets):
    difference = predictions - targets
    return (difference * difference).sum() * Tensor(1.0 / difference.data.size)
