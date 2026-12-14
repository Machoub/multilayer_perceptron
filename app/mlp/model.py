import numpy as np

class MLP:
    def __init__(self, learning_rate, batch, layers, loss, activations):
        self.learning_rate = learning_rate
        self.batch = batch
        self.h_layers = layers
        self.loss = loss
        self.activation = activations

    def init_params(X):
        w = np.random.rand(X.shape[1], 1)
        b = np.random.rand(1)
        return w,b

    # def createNetwork(X,):
        

    # def forward_propagation():

    # def backward_propagation():

    # def fit():