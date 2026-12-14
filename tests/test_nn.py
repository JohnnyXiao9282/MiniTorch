from minitorch.core.value import Value
from minitorch.nn.neuron import Neuron
from minitorch.nn.layer import Layer
from minitorch.nn.mlp import MLP
from minitorch.nn.loss import mse_loss
from minitorch.optim.sgd import SGD


def test_neuron_parameter_count():
    neuron = Neuron(3)
    assert len(neuron.parameters()) == 4


def test_neuron_output_in_tanh_range():
    neuron = Neuron(3)
    output = neuron([1.0, -2.0, 3.0])
    assert isinstance(output, Value)
    assert -1.0 <= output.data <= 1.0


def test_neuron_gradients_reach_parameters():
    neuron = Neuron(2)
    neuron([1.0, 2.0]).backward()
    assert any(p.grad != 0.0 for p in neuron.parameters())


def test_layer_output_size():
    layer = Layer(3, 5)
    assert len(layer([1.0, 2.0, 3.0])) == 5


def test_layer_parameter_count():
    layer = Layer(3, 5)
    assert len(layer.parameters()) == 5 * 4


def test_mlp_parameter_count():
    model = MLP(3, [4, 4, 1])
    assert len(model.parameters()) == 41


def test_mlp_output_size():
    model = MLP(3, [4, 4, 1])
    assert len(model([1.0, 2.0, 3.0])) == 1


def test_mse_loss_zero_when_equal():
    predictions = [Value(1.0), Value(-1.0)]
    assert mse_loss(predictions, [1.0, -1.0]).data == 0.0


def test_mse_loss_value():
    predictions = [Value(2.0), Value(0.0)]
    assert mse_loss(predictions, [0.0, 0.0]).data == 2.0


def test_mse_loss_gradient():
    prediction = Value(3.0)
    mse_loss([prediction], [1.0]).backward()
    assert prediction.grad == 4.0


def test_sgd_step():
    parameter = Value(1.0)
    parameter.grad = 2.0
    SGD([parameter], 0.1).step()
    assert abs(parameter.data - 0.8) < 1e-9


def test_sgd_reset():
    parameter = Value(1.0)
    parameter.grad = 2.0
    SGD([parameter], 0.1).reset()
    assert parameter.grad == 0.0


def test_training_reduces_loss():
    model = MLP(2, [3, 1])
    optimizer = SGD(model.parameters(), 0.05)
    xs = [[1.0, 0.0], [0.0, 1.0]]
    ys = [1.0, -1.0]
    first = None
    last = None
    for epoch in range(50):
        predictions = [model(x)[0] for x in xs]
        loss = mse_loss(predictions, ys)
        optimizer.reset()
        loss.backward()
        optimizer.step()
        if first is None:
            first = loss.data
        last = loss.data
    assert last < first


def test_linear_parameters_include_tensors():
    from minitorch.nn.linear import Linear
    layer = Linear(3, 2)
    assert len(layer.parameters()) == 2


def test_linear_forward_and_backward_shapes():
    import numpy as np
    from minitorch.core.tensor import Tensor
    from minitorch.nn.linear import Linear
    layer = Linear(3, 2)
    out = layer(Tensor(np.ones((4, 3))))
    assert out.data.shape == (4, 2)
    out.sum().backward()
    assert layer.weights.grad.shape == (3, 2)
    assert layer.bias.grad.shape == (2,)


def test_module_reset_zeroes_tensor_grads():
    import numpy as np
    from minitorch.core.tensor import Tensor
    from minitorch.nn.linear import Linear
    layer = Linear(3, 2)
    layer(Tensor(np.ones((4, 3)))).sum().backward()
    layer.reset()
    assert np.all(layer.weights.grad == 0.0)
    assert np.all(layer.bias.grad == 0.0)


def test_tensor_mse_loss_value():
    from minitorch.core.tensor import Tensor
    from minitorch.nn.loss import tensor_mse_loss
    predictions = Tensor([0.9, -0.2])
    targets = Tensor([1.0, 0.0])
    assert abs(tensor_mse_loss(predictions, targets).data - 0.025) < 1e-9


def test_tensor_mse_loss_gradient():
    import numpy as np
    from minitorch.core.tensor import Tensor
    from minitorch.nn.loss import tensor_mse_loss
    predictions = Tensor([3.0, 1.0])
    targets = Tensor([1.0, 1.0])
    tensor_mse_loss(predictions, targets).backward()
    assert np.allclose(predictions.grad, [2.0, 0.0])


def test_sgd_reset_tensor_grad():
    import numpy as np
    from minitorch.core.tensor import Tensor
    parameter = Tensor([1.0, 2.0])
    parameter.grad = np.array([3.0, 4.0])
    SGD([parameter], 0.1).reset()
    assert parameter.grad.shape == (2,)
    assert np.all(parameter.grad == 0.0)


def test_sgd_step_tensor():
    import numpy as np
    from minitorch.core.tensor import Tensor
    parameter = Tensor([1.0, 2.0])
    parameter.grad = np.array([2.0, 4.0])
    SGD([parameter], 0.1).step()
    assert np.allclose(parameter.data, [0.8, 1.6])
