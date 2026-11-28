from neural_network import NeuralNetwork

network = NeuralNetwork(inputSize=5, hiddenSize=10, outputSize=1)

network.weightsInputHidden = [[1.0]]
network.weightsHiddenHidden = [[0.5]]
network.weightsHiddenOutput = [[1.0]]

print("zero input:", network.forward([[0.0]]))
print("one input", network.forward([[1.0], [0.0]]))
