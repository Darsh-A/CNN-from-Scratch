from .layer import Layer
import numpy as np

class Activation(Layer):
    def __init__(self, activation, activation_derivative):
        self.activation = activation
        self.activation_derivative = activation_derivative

    def forward(self, input):
        self.input = input
        return self.activation(self.input)
    
    def backward(self, output_gradient, learning_rate):
        return np.multiply(output_gradient, self.activation_derivative(self.input))

# --------------------------------------------------------------

class Tanh(Activation):
    def __init__(self):
        tanh = lambda x: np.tanh(x)
        tanh_derivative = lambda x: 1 - np.tanh(x) ** 2
        super().__init__(tanh, tanh_derivative)


"""
The Binary Cross Entropy Loss uses the logarithmic function, 
which cannot take negative values. Hence, we use the Sigmoid 
activation function to ensure that the output of the last 
layer is between 0 and 1.
"""

class Sigmoid(Activation):
    def __init__(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
        
        def sigmoid_derivative(x):
            return sigmoid(x) * (1 - sigmoid(x))
        
        super().__init__(sigmoid, sigmoid_derivative)



class ReLU(Activation):
    def __init__(self):
        relu = lambda x: np.maximum(0, x)
        relu_derivative = lambda x: np.where(x > 0, 1, 0)
        super().__init__(relu, relu_derivative)



class Softmax(Activation):
    def __init__(self):
        def softmax(x):
            e_x = np.exp(x - np.max(x, axis=0, keepdims=True))
            return e_x / e_x.sum(axis=0, keepdims=True)
        
        def softmax_derivative(x):
            s = softmax(x)
            return s * (1 - s)
        
        super().__init__(softmax, softmax_derivative)

