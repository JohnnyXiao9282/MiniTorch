import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.nn.functional import softmax


def test_softmax_rows_sum_to_one():
    result = softmax(Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(result.data.sum(axis=1), [1.0, 1.0])


def test_softmax_known_values():
    result = softmax(Tensor([[0.0, 0.0]]))
    assert np.allclose(result.data, [[0.5, 0.5]])


def test_softmax_largest_score_gets_largest_probability():
    result = softmax(Tensor([[1.0, 5.0, 2.0]]))
    assert result.data.argmax() == 1


def test_softmax_handles_big_scores():
    result = softmax(Tensor([[1000.0, 1000.0]]))
    assert np.allclose(result.data, [[0.5, 0.5]])


def test_softmax_backward_shape():
    scores = Tensor([[1.0, 2.0, 3.0], [0.5, 0.1, 0.2]])
    softmax(scores).sum().backward()
    assert scores.grad.shape == (2, 3)
