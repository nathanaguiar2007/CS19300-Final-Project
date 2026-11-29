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
    def forwardStep(self, inputs, previousHidden):
        inputValues = MathFunctions.matrix_vector_multiply(self.weightsInputHidden, inputs)
        previousValues = MathFunctions.matrix_vector_multiply(self.weightsHiddenHidden, previousHidden)
        hidden = []
        for i in range(self.hiddenSize):
            total = inputValues[i] + previousValues[i] + self.biasesHidden[i]
            temp = MathFunctions.tanh(total)
            hidden.append(temp)
        return hidden

    #Reading the hidden state and using the final one to make an output
    def forward(self, sequence):
        hidden = [0.0] * self.hiddenSize
        for inputs in sequence:
            hidden = self.forwardStep(inputs, hidden)
        outputValues = MathFunctions.matrix_vector_multiply(self.weightsHiddenOutput, hidden)
        prediction = MathFunctions.vector_add(outputValues, self.biasesOutput)
        return prediction

    #Training Functions
    #Training forward pass; saving each state for back propagation
    def forwardForTraining(self, sequence):
        hidden = [0.0] * self.hiddenSize
        hiddenStates = [hidden]
        for inputs in sequence:
            hidden = self.forwardStep(inputs, hidden)
            hiddenStates.append(hidden)
        outputValues = MathFunctions.matrix_vector_product(self.weightsHiddenOutput, hidden)
        prediction = MathFunctions.vector_add(outputValues, self.biasesOutput)
        result = prediction, hiddenStates
        return result

    #Training on one Example; Updating the weights and biases based on the error
    def trainingOutputStep(self, sequence, target, learningRate):
        result = self.forwardForTraining(sequence)
        predictions = result[0]
        hiddenStates = result[1]
        prediction = predictions[0]
        finalHidden = hiddenStates[-1]
        error = prediction - target
        OutputGradient = 2 * error
        outputWeights = self.weightsHiddenOutput[0]
        for i in range(self.outputSize):
            weightGradient = outputGradient * finalHidden[i]
            weightChange = learningRate * weightGradient
            outputWeights[i] -= weightChange
        self.biasesOutput[0] -= learningRate * outputGradient
        loss = error ** 2
        return loss

        