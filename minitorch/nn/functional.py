from minitorch.core.tensor import Tensor


def softmax(scores):
    shifted = scores - Tensor(scores.data.max(axis = 1, keepdims = True))
    exponentials = shifted.exp()
    totals = exponentials.sum_rows()
    return exponentials * totals.reciprocal()
