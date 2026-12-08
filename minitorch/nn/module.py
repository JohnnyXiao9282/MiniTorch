import numpy as np

from minitorch.core.tensor import Tensor
from minitorch.core.value import Value


class Module:
    def parameters(self):
        params = []
        for item in vars(self).values():
            if isinstance(item, (Value, Tensor)):
                params.append(item)
            elif isinstance(item, Module):
                params += item.parameters()
            elif isinstance(item, list):
                for element in item:
                    if isinstance(element, (Value, Tensor)):
                        params.append(element)
                    elif isinstance(element, Module):
                        params += element.parameters()
        return params

    def reset(self):
        for p in self.parameters():
            if isinstance(p, Tensor):
                p.grad = np.zeros_like(p.data)
            else:
                p.grad = 0.0
