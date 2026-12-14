import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.data.dataloader import DataLoader
from minitorch.data.mnist import load_images, load_labels
from minitorch.nn.linear import Linear
from minitorch.nn.loss import cross_entropy_loss
from minitorch.optim.sgd import SGD


def accuracy(first, second, images, labels):
    scores = second(first(Tensor(images)).relu())
    guesses = scores.data.argmax(axis=1)
    return (guesses == labels).mean()


def main():
    train_images = load_images("data/train-images-idx3-ubyte.gz")
    train_labels = load_labels("data/train-labels-idx1-ubyte.gz")
    test_images = load_images("data/t10k-images-idx3-ubyte.gz")
    test_labels = load_labels("data/t10k-labels-idx1-ubyte.gz")

    first = Linear(784, 128)
    second = Linear(128, 10)
    optimizer = SGD(first.parameters() + second.parameters(), 0.1)
    loader = DataLoader(train_images, train_labels, 64)

    for epoch in range(3):
        total = 0.0
        batches = 0
        for images, labels in loader:
            scores = second(first(images).relu())
            loss = cross_entropy_loss(scores, labels)
            optimizer.reset()
            loss.backward()
            optimizer.step()
            total += loss.data
            batches += 1
        test_accuracy = accuracy(first, second, test_images, test_labels)
        print(epoch, total / batches, test_accuracy)


if __name__ == "__main__":
    main()
