import numpy as np
from scipy import signal
from .layer import Layer

class Convolutional(Layer):
    # Input Shape: Height, Width, Depth of the input matrix
    # Kernel Size (Number) : Size of the convolutional kernel
    # KO Depth: Number of kernels to apply
    def __init__(self, input_shape, kernel_size, ko_depth):
        input_depth, input_height, input_width = input_shape
        self.ko_depth = ko_depth
        self.input_shape = input_shape
        self.input_depth = input_depth
        self.output_shape =  (ko_depth, input_height - kernel_size + 1, input_width - kernel_size + 1)
        self.kernels_shape = (ko_depth, input_depth, kernel_size, kernel_size) # 4-dimensional because multiple kernels
        self.kernels = np.random.randn(*self.kernels_shape)
        self.biases = np.random.randn(*self.output_shape)
    
    def forward(self, input):
        self.input = input
        # Start Computing the convolution (Formula Above)
        self.output = np.copy(self.biases) # Compute the Biases
        for i in range(self.ko_depth):
            for j in range(self.input_depth):

                # Using Scipy Cross-Correlation for Convolution
                self.output[i]  += signal.correlate2d(self.input[j], self.kernels[i,j], "valid")
        return self.output
    
    def backward(self, output_gradient, learning_rate):
        kernel_gradient = np.zeros(self.kernels_shape)
        input_gradient = np.zeros(self.input_shape)

        for i in range(self.ko_depth):
            for j in range(self.input_depth):
                # First Term : Kernel term
                kernel_gradient[i, j] = signal.correlate2d(self.input[j], output_gradient[i], "valid")

                # Second Term : input
                # Full Convolv
                input_gradient[j] += signal.convolve2d(output_gradient[i], self.kernels[i, j], "full")

                # Bias doesnt need to be calculated as its equal to the output_gradient

        self.kernels -= learning_rate * kernel_gradient
        self.biases -= learning_rate * output_gradient
        return input_gradient