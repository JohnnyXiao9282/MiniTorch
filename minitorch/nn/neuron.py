import random
from minitorch.core.value import Value
from minitorch.nn.module import Module

class Neuron(Module):
    def __init__(self, num_inputs):
        self.bias = Value(0)
        self.weights = [Value(random.uniform(-1, 1)) for i in range(num_inputs)]
        
    def __call__(self, data):
        output = Value(0)
        for w, x in zip(self.weights, data):
            output += w * x
        output += self.bias
        return output.tanh()

