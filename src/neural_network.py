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
    def forward(self, sequence):
        hidden = [0.0] * self.hiddenSize
        for dailyInputs in sequence:
            hidden = self.forward_step(dailyInputs, hidden)
        OutputValues = MathFunctions.matrix_vector_product(self.weightsHiddenOutput, hidden)
        output = MathFunctions.vector_add(OutputValues, self.biasesOutput)
        return output

    #Training Functions
    #Training forward pass; Saving the hidden state after each day
    def ForwardForTraining(self, sequence):
        hidden = [0.0] * self.hiddenSize
        hidden_states = [hidden]
        for daily_inputs in sequence:
            hidden = self.forward_step(daily_inputs, hidden)
            hidden_states.append(hidden)
        output = MathFunctions.matrix_vector_product(self.weightsHiddenOutput, hidden)
        prediction = MathFunctions.vector_add(output, self.biasesOutput)
        result = (prediction, hidden_states)
        return result

    #Training on one Example; Updating the weights and biases based on the error
    def tradingOutputStep(self, sequence, target, learning_rate):
        result = self.ForwardForTraining(sequence)
        prediction = result[0][0]
        hidden_states = result[1]
        final_hidden = hidden_states[-1]
        error = prediction - target
        output_gradient = 2 * error
        output_weights = self.weightsHiddenOutput[0]

        for i in range(self.hiddenSize):
            weight_gradient = output_gradient * final_hidden[i]
            output_weights[i] -= learning_rate * weight_gradient
        self.biasesOutput[0] -= learning_rate * output_gradient
        result = error ** 2
        return result
    

        