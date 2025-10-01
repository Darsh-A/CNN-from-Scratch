class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        pass

    # Incase of the learning rate we can also pass an "Optimizer"
    # This is the backward pass
    def backward(self, output_gradient, learning_rate):
        pass
    
