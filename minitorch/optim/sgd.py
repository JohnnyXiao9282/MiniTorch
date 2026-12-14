import numpy as np

class SGD:
    def __init__(self, parameters, learning_rate):
        self.parameters = parameters
        self.learning_rate = learning_rate
    
    def reset(self):
        for p in self.parameters:
            if isinstance(p.grad, float):
                p.grad = 0.0
            else:
                p.grad = np.zeros_like(p.data)

    def step(self):
        for p in self.parameters:
            p.data -= self.learning_rate * p.grad
