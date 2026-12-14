import numpy as np

from minitorch.core.tensor import Tensor


def test_data_is_float_array():
    tensor = Tensor([1, 2, 3])
    assert isinstance(tensor.data, np.ndarray)
    assert tensor.data.dtype == float


def test_grad_starts_at_zero():
    tensor = Tensor([1.0, 2.0])
    assert np.all(tensor.grad == 0.0)


def test_add_forward():
    result = Tensor([1.0, 2.0]) + Tensor([3.0, 4.0])
    assert np.allclose(result.data, [4.0, 6.0])


def test_mul_forward():
    result = Tensor([1.0, 2.0]) * Tensor([3.0, 4.0])
    assert np.allclose(result.data, [3.0, 8.0])


def test_sum_forward():
    assert Tensor([1.0, 2.0, 3.0]).sum().data == 6.0


def test_add_backward():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    (a + b).sum().backward()
    assert np.allclose(a.grad, [1.0, 1.0])
    assert np.allclose(b.grad, [1.0, 1.0])


def test_mul_backward():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    (a * b).sum().backward()
    assert np.allclose(a.grad, [3.0, 4.0])
    assert np.allclose(b.grad, [1.0, 2.0])


def test_reused_tensor_accumulates_gradient():
    a = Tensor([1.0, 2.0, 3.0])
    b = Tensor([4.0, 5.0, 6.0])
    (a * b + a).sum().backward()
    assert np.allclose(a.grad, [5.0, 6.0, 7.0])
    assert np.allclose(b.grad, [1.0, 2.0, 3.0])


def test_matmul_forward():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    assert np.allclose(a.matmul(b).data, [[19.0, 22.0], [43.0, 50.0]])


def test_matmul_output_shape():
    a = Tensor(np.ones((4, 3)))
    b = Tensor(np.ones((3, 5)))
    assert a.matmul(b).data.shape == (4, 5)


def test_matmul_backward_shapes():
    a = Tensor(np.ones((4, 3)))
    b = Tensor(np.ones((3, 5)))
    a.matmul(b).sum().backward()
    assert a.grad.shape == (4, 3)
    assert b.grad.shape == (3, 5)


def test_matmul_backward_values():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    a.matmul(b).sum().backward()
    assert np.allclose(a.grad, [[11.0, 15.0], [11.0, 15.0]])
    assert np.allclose(b.grad, [[4.0, 4.0], [6.0, 6.0]])


def test_relu_forward():
    result = Tensor([-1.0, 0.0, 2.0]).relu()
    assert np.allclose(result.data, [0.0, 0.0, 2.0])


def test_relu_backward():
    a = Tensor([-1.0, 0.0, 2.0])
    a.relu().sum().backward()
    assert np.allclose(a.grad, [0.0, 0.0, 1.0])


def test_tanh_forward():
    result = Tensor([0.0, 1.0]).tanh()
    assert np.allclose(result.data, [0.0, np.tanh(1.0)])


def test_tanh_backward():
    a = Tensor([0.0, 1.0])
    a.tanh().sum().backward()
    assert np.allclose(a.grad, [1.0, 1 - np.tanh(1.0) ** 2])


def test_add_broadcast_bias_backward():
    a = Tensor(np.ones((4, 3)))
    bias = Tensor(np.zeros(3))
    (a + bias).sum().backward()
    assert a.grad.shape == (4, 3)
    assert bias.grad.shape == (3,)
    assert np.allclose(bias.grad, [4.0, 4.0, 4.0])


def test_mul_broadcast_backward():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    scale = Tensor([2.0, 3.0])
    (a * scale).sum().backward()
    assert np.allclose(a.grad, [[2.0, 3.0], [2.0, 3.0]])
    assert np.allclose(scale.grad, [4.0, 6.0])


def test_neg_forward():
    assert np.allclose((-Tensor([1.0, -2.0])).data, [-1.0, 2.0])


def test_neg_backward():
    a = Tensor([1.0, -2.0])
    (-a).sum().backward()
    assert np.allclose(a.grad, [-1.0, -1.0])


def test_sub_forward():
    result = Tensor([5.0, 7.0]) - Tensor([1.0, 2.0])
    assert np.allclose(result.data, [4.0, 5.0])


def test_sub_backward():
    a = Tensor([5.0, 7.0])
    b = Tensor([1.0, 2.0])
    (a - b).sum().backward()
    assert np.allclose(a.grad, [1.0, 1.0])
    assert np.allclose(b.grad, [-1.0, -1.0])


def test_exp_forward():
    assert np.allclose(Tensor([0.0, 1.0]).exp().data, [1.0, np.e])


def test_exp_backward():
    a = Tensor([0.0, 1.0])
    a.exp().sum().backward()
    assert np.allclose(a.grad, [1.0, np.e])


def test_log_forward():
    assert np.allclose(Tensor([1.0, np.e]).log().data, [0.0, 1.0])


def test_log_backward():
    a = Tensor([1.0, 2.0])
    a.log().sum().backward()
    assert np.allclose(a.grad, [1.0, 0.5])


def test_sum_rows_forward():
    result = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum_rows()
    assert np.allclose(result.data, [[3.0], [7.0]])


def test_sum_rows_backward():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    a.sum_rows().sum().backward()
    assert np.allclose(a.grad, [[1.0, 1.0], [1.0, 1.0]])


def test_reciprocal_forward():
    assert np.allclose(Tensor([2.0, 4.0]).reciprocal().data, [0.5, 0.25])


def test_reciprocal_backward():
    a = Tensor([2.0, 4.0])
    a.reciprocal().sum().backward()
    assert np.allclose(a.grad, [-0.25, -0.0625])
