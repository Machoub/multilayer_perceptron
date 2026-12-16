import numpy as np

class MLP:
    def __init__(self, learning_rate, batch, layers, loss, activations):
        self.learning_rate = learning_rate
        self.batch = batch
        self.h_layers = layers
        self.loss = loss
        self.activation = activations

    def init_params(self, X, y, network):
        params = {}
        lenNetwork = len(network) - 1
        for i, network in enumerate(network):
            if lenNetwork < len(network):
                params{
                    f'W{i}': np.random.randn(network,1 if i == 0 else network[i - 1]) * np.sqrt(2.0/network), f'b{i}': np.zeros(1)
                }


        

    def createNetwork(self, X, y):
        input = X.shape[1]
        output = np.unique(y).shape[0]
        hiden_layers = self.h_layers
        network = []
        network.append(input)
        network.extend(hiden_layers)
        network.append(output)
        return network
        
    # def forward_propagation():

    # def backward_propagation():

    # def fit():