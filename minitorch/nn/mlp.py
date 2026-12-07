from minitorch.nn.layer import Layer


class MLP:
    def __init__(self, num_inputs, layer_sizes):
        sizes = [num_inputs] + layer_sizes
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(layer_sizes))]

    def __call__(self, data):
        for layer in self.layers:
            data = layer(data)
        return data

    def parameters(self):
        params = []
        for layer in self.layers:
            params += layer.parameters()
        return params
