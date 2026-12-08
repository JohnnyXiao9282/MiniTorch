import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.nn.module import Module


class Linear(Module):
    def __init__(self, num_inputs, num_outputs):
        self.weights = Tensor(np.random.randn(num_inputs, num_outputs) * 0.1)
        self.bias = Tensor(np.zeros(num_outputs))

    def __call__(self, inputs):
        return inputs.matmul(self.weights) + self.bias