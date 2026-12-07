from minitorch.core.value import Value


def mse_loss(predictions, targets):
    total = Value(0)
    
    for p, t in zip(predictions, targets):
        total += (p - t) ** 2
    return total / len(predictions)
