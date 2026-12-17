import numpy as np

class MLP:
    def __init__(self, learning_rate, batch, layers, loss, activations):
        self.learning_rate = learning_rate
        self.batch = batch
        self.h_layers = layers
        self.loss = loss
        self.activation = activations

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
        output = np.unique(y).shape[0]
        hiden_layers = self.h_layers
        network = []
        network.append(input)
        network.extend(hiden_layers)
        network.append(output)
        return network
        
    def forward_propagation(self, X, params, network):
        cache = {}
        X= X.T
        for i, (W, b) in enumerate(params):
            cache[f'Z{i+1}'] = np.dot(params[f'W{1}'], X) + params[f'b{1}']

        print(cache)



    # def backward_propagation():

    # def fit():