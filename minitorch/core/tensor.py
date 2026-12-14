import numpy as np

class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.inputs = _children
        self._op = _op

    def __add__(self, other):
        return Tensor(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        return Tensor(self.data * other.data, (self, other), "*")

    def sum(self):
        return Tensor(self.data.sum(), (self,), "sum")

    def matmul(self, other):
        return Tensor(self.data @ other.data, (self, other), "matmul")

    def relu(self):
        return Tensor(np.maximum(0.0, self.data), (self,), "relu")

    def tanh(self):
        return Tensor(np.tanh(self.data), (self,), "tanh")

    def __neg__(self):
        return Tensor(-self.data, (self,), "neg")

    def __sub__(self, other):
        return self + (-other)

    def exp(self):
        return Tensor(np.exp(self.data), (self,), "exp")

    def log(self):
        return Tensor(np.log(self.data), (self,), "log")

    def sum_rows(self):
        return Tensor(self.data.sum(axis=1, keepdims=True), (self,), "sum_rows")

    def reciprocal(self):
        return Tensor(1.0 / self.data, (self,), "reciprocal")

    def reduce_grad(self, grad):
        while grad.ndim > self.data.ndim:
            grad = grad.sum(axis=0)
        for axis, size in enumerate(self.data.shape):
            if size == 1:
                grad = grad.sum(axis=axis, keepdims=True)
        return grad

    def _backward(self):
        if self._op == "+":
            self.inputs[0].grad += self.inputs[0].reduce_grad(self.grad)
            self.inputs[1].grad += self.inputs[1].reduce_grad(self.grad)
        elif self._op == "*":
            self.inputs[0].grad += self.inputs[0].reduce_grad(self.inputs[1].data * self.grad)
            self.inputs[1].grad += self.inputs[1].reduce_grad(self.inputs[0].data * self.grad)
        elif self._op == "sum":
            self.inputs[0].grad += self.grad
        elif self._op == "matmul":
            self.inputs[0].grad += self.grad @ self.inputs[1].data.T
            self.inputs[1].grad += self.inputs[0].data.T @ self.grad
        elif self._op == "relu":
            self.inputs[0].grad += (self.data > 0) * self.grad
        elif self._op == "tanh":
            self.inputs[0].grad += (1 - self.data ** 2) * self.grad
        elif self._op == "neg":
            self.inputs[0].grad += -self.grad
        elif self._op == "exp":
            self.inputs[0].grad += self.data * self.grad
        elif self._op == "log":
            self.inputs[0].grad += self.grad / self.inputs[0].data
        elif self._op == "sum_rows":
            self.inputs[0].grad += self.grad
        elif self._op == "reciprocal":
            self.inputs[0].grad += -(self.data ** 2) * self.grad

    def collect_nodes(self, visited, nodes):
        if self not in visited:
            visited.add(self)
            for child in self.inputs:
                child.collect_nodes(visited, nodes)
            nodes.append(self)

    def backward(self):
        nodes = []
        visited = set()
        
        self.collect_nodes(visited, nodes)
        self.grad = np.ones_like(self.data)
        
        for node in reversed(nodes):
            node._backward()
