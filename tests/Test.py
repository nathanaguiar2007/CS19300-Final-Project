from neural_network import NeuralNetwork
from main import create_training_examples

#Test 1
network = NeuralNetwork(inputSize=5, hiddenSize=10, outputSize=1)
network.weightsInputHidden = [[1.0]]
network.weightsHiddenHidden = [[0.5]]
network.weightsHiddenOutput = [[1.0]]
print("zero input:", network.forward([[0.0]]))
print("one input", network.forward([[1.0], [0.0]]))

#Test 2
features = [[0.01, 0.10], [-0.02, 0.05], [0.03, -0.10]]
examples = create_training_examples(features, 2)
print(examples)