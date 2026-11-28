from math_functions import MathFunctions

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights and biases for the hidden layer
        self.weights_input_hidden = [[0.0 for _ in range(hidden_size)] for _ in range(input_size)]
        self.biases_hidden = [0.0 for _ in range(hidden_size)]
        
        # Initialize weights and biases for the output layer
        self.weights_hidden_output = [[0.0 for _ in range(output_size)] for _ in range(hidden_size)]
        self.biases_output = [0.0 for _ in range(output_size)]