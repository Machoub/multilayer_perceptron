import numpy as np
from mlp.activations import relu, relu_deriv, sigmoid, sigmoid_deriv, softmax

class MLP:
    def __init__(self, learning_rate, batch, layers, loss, activations):
        self.learning_rate = learning_rate
        self.batch = batch
        self.h_layers = layers
        self.loss = loss
        self.activation = {
            'hidden': relu if activations == "relu" else sigmoid,
            'output': softmax
        }
        self.deriv = {
            'd_hidden': relu_deriv if activations == "relu" else sigmoid_deriv
        }

    def init_params(self, network):
        params = {}
        lenNetwork = len(network) - 1
        for i, layer in enumerate(network):  
            if lenNetwork > i:
                params[f'W{i+1}'] = np.random.randn(network[i+1],layer) * np.sqrt(2.0/layer)
                params[f'b{i+1}'] = np.zeros((network[i+1], 1))
        return params
                
    def createNetwork(self, X, y):
        input = X.shape[1]
        output = y.shape[0]
        hiden_layers = self.h_layers
        network = []
        network.append(input)
        network.extend(hiden_layers)
        network.append(output)
        return network
        
    def forward_propagation(self, X, params, network):
        cache = {}
        cache['A0'] = X.T
        output = len(network) - 1
        for idx in range(1, len(network)):
            cache[f'Z{idx}'] = np.dot(params[f'W{idx}'], cache[f'A{idx-1}']) + params[f'b{idx}']
            if output == idx:
                cache[f'A{idx}'] = self.activation['output'](cache[f'Z{idx}'])
            else:
                cache[f'A{idx}'] = self.activation['hidden'](cache[f'Z{idx}'])
        return cache
            
    def backward_propagation(self, X, y, cache, network):
        m = X.shape[0]
        dA = cache['A4'] - y
        grads = {}
        for idx in reversed(range(len(network))):
            print(idx)
        
        print(m)
        print(y.shape)
        print(cache['A3'].shape)

    # def fit():