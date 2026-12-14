import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.nn.linear import Linear
from minitorch.nn.loss import tensor_mse_loss
from minitorch.optim.sgd import SGD


def main():
    inputs = Tensor([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5], [1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    targets = Tensor([[1.0], [-1.0], [0.5], [-0.5]])
    layer = Linear(3, 1)
    optimizer = SGD(layer.parameters(), 0.1)

    for epoch in range(100):
        predictions = layer(inputs).tanh()
        loss = tensor_mse_loss(predictions, targets)
        optimizer.reset()
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(epoch, loss.data)


if __name__ == "__main__":
    main()
