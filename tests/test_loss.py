import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.nn.loss import cross_entropy_loss


def make_scores(first_two):
    row = [first_two[0], first_two[1]] + [-50.0] * 8
    return Tensor([row])


def test_cross_entropy_equal_scores():
    loss = cross_entropy_loss(make_scores([0.0, 0.0]), Tensor([0.0]))
    assert abs(loss.data - np.log(2)) < 1e-6


def test_cross_entropy_confident_and_correct_is_small():
    loss = cross_entropy_loss(make_scores([10.0, 0.0]), Tensor([0.0]))
    assert loss.data < 0.001


def test_cross_entropy_confident_and_wrong_is_large():
    loss = cross_entropy_loss(make_scores([0.0, 10.0]), Tensor([0.0]))
    assert loss.data > 9.0


def test_cross_entropy_averages_over_batch():
    scores = Tensor([[0.0, 0.0] + [-50.0] * 8, [0.0, 0.0] + [-50.0] * 8])
    loss = cross_entropy_loss(scores, Tensor([0.0, 1.0]))
    assert abs(loss.data - np.log(2)) < 1e-6


def test_cross_entropy_gradient():
    scores = make_scores([0.0, 0.0])
    cross_entropy_loss(scores, Tensor([0.0])).backward()
    assert np.allclose(scores.grad[0, :2], [-0.5, 0.5], atol=1e-6)
    assert scores.grad.shape == (1, 10)
