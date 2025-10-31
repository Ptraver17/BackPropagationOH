# src/nn/network.py
import numpy as np
from src.nn.layers import DenseLayer

class NeuralNetwork:
    def __init__(self, layers_config, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.layers = []
        for i in range(len(layers_config) - 1):
            in_dim = layers_config[i]
            out_dim = layers_config[i + 1]
            self.layers.append(DenseLayer(in_dim, out_dim))

    def forward(self, X):
        activ = X
        for layer in self.layers:
            activ = layer.forward(activ)
        return activ

    def backward(self, loss_grad):
        raise NotImplementedError

    def params(self):
        return [layer.params() for layer in self.layers]
