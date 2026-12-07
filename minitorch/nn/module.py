from minitorch.core.value import Value


class Module:
    def parameters(self):
        params = []
        for item in vars(self).values():
            if isinstance(item, Value):
                params.append(item)
            elif isinstance(item, Module):
                params += item.parameters()
            elif isinstance(item, list):
                for element in item:
                    if isinstance(element, Value):
                        params.append(element)
                    elif isinstance(element, Module):
                        params += element.parameters()
        return params

    def reset(self):
        for p in self.parameters():
            p.grad = 0.0
