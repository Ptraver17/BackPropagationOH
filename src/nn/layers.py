import numpy as np
from src.nn.activations import sigmoid

class DenseLayer:
    def __init__(self, in_dim, out_dim, activation='sigmoid'):
        self.W = np.random.randn(in_dim, out_dim) * 0.01
        self.b = np.zeros((1, out_dim))
        self.activation = activation

    def forward(self, X):
        self.X = X
        z = X.dot(self.W) + self.b
        if self.activation == 'sigmoid':
            self.a = sigmoid(z)
        else:
            self.a = z
        return self.a
    def params(self):
        return {'W': self.W, 'b': self.b}