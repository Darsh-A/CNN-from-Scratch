from .layer import Layer
import numpy as np

"""
A reshape layer is needed because the output of the convolutional layer is a 3d Block, 
But we use dense layers which take in the column vector as an input. 
"""

class Reshape(Layer):
    def __init__(self, input_shape, output_shape):
        self.input_shape = input_shape
        self.output_shape = output_shape

    # Using NumPy's reshape function to change the shape of the input

    def forward(self, input):
        return np.reshape(input, self.output_shape)
    
    def backward(self, output_gradient, learning_rate):
        return np.reshape(output_gradient, self.input_shape)