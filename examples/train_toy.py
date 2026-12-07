from minitorch.nn.mlp import MLP
from minitorch.nn.loss import mse_loss
from minitorch.optim.sgd import SGD


def main():
    xs = [
        [2.0, 3.0, -1.0],   # large positive sum of first two features
        [3.0, -1.0, 0.5],   # mixed signs with a large first feature
        [0.5, 1.0, 1.0],    # small positive values everywhere
        [1.0, 1.0, -1.0],   # equal first two features and a negative third
    ]
    
    ys = [1.0, -1.0, -1.0, 1.0]
    
    model = MLP(3, [4, 4, 1])
    optimizer = SGD(model.parameters(), 0.05)
    
    for epoch in range(100):
        predictions = [model(x)[0] for x in xs]
        loss = mse_loss(predictions, ys)
        optimizer.reset()
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(epoch, loss.data)


if __name__ == "__main__":
    main()
