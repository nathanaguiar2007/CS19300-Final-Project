from math_functions import MathFunctions
import random

class NeuralNetwork:
    def __init__(self, inputSize, hiddenSize, outputSize):
        self.input_size = inputSize
        self.hiddenSize = hiddenSize
        self.outputSize = outputSize

        # Initialize weights and biases for the hidden layer
        self.weightsInputHidden = self.make_weights(self.hiddenSize, self.input_size)
        self.weightsHiddenHidden = self.make_weights(self.hiddenSize, self.hiddenSize)
        self.biasesHidden = [0.0] * self.hiddenSize
        
        # Initialize weights and biases for the output layer
        self.weightsHiddenOutput = self.make_weights(self.outputSize, self.hiddenSize)
        self.biasesOutput = [0.0] * self.outputSize

    #Starting each weight with something random
    def make_weights(self, rows, cols):
        return [[random.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]

    #Mixing the current input with that of the previous hidden state
    def forward_step(self, inputs, previousHidden):
        inputValues = MathFunctions.matrix_vector_product(self.weightsInputHidden, inputs)
        previousValues = MathFunctions.matrix_vector_product(self.weightsHiddenHidden, previousHidden)

        combined = MathFunctions.vector_add(inputValues, previousValues)
        combined = MathFunctions.vector_add(combined, self.biasesHidden)
        hidden = []
        for value in combined:
            hidden.append(MathFunctions.tanh(value))
        return hidden

    #Reading the hidden state and using the final one to make an output
    def forward(self, inputs):
        hidden = self.forward_step(inputs, [0.0] * self.hiddenSize)
        outputValues = MathFunctions.matrix_vector_product(self.weightsHiddenOutput, hidden)
        outputValues = MathFunctions.vector_add(outputValues, self.biasesOutput)
        output = []
        for value in outputValues:
            output.append(MathFunctions.tanh(value))
        return output

        