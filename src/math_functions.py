import math
#Writing Out math functions
class MathFunctions:
    #The dot product summation function; Combining inputs
    @staticmethod
    def dot_product(input, weights):
        total = 0
        if(len(weights) != len(input)):
            print("The length of weights and input don't match")
        for i in range(min(len(weights),len(input))):
            total += input[i] * weights[i]
        return total
    
    #Weighted Sum function; Giving the neurons a starting point
    @staticmethod
    def weighted_sum(biases, weights, inputs):
        return MathFunctions.dot_product(inputs, weights) + biases

    #Hyperbolic activation function; making the function non-linear
    @staticmethod
    def tanh(x):
        return (math.exp(x) - math.exp(-x)) / (math.exp(x) + math.exp(-x))

    #Derivative of tanh function; seeing how much the activation changes the output
    @staticmethod
    def tanh_derivative(activation):
        return 1 - activation ** 2

    #Writing out a mean squared error function; Checking out how much error
    @staticmethod
    def MSE(predictions, targets):
        total = 0
        for i in range(len(predictions)):
            total += ((predictions[i] - targets[i]) **2)
        total /= len(predictions)
        return total

    #Writing out a derivate MSE Function; How losses change with each prediction
    @staticmethod
    def mse_derivative(predictions, targets):
        mse_list = []
        for i in range(len(predictions)):
            mse_list.append(2 * (predictions[i] - targets[i]) / len(predictions))
        return mse_list

    #Writing out a matrix vector dot product function; Allows for inputs to be combined based on weights
    @staticmethod
    def matrix_vector_product(matrix, vector):
        result = []
        for row in matrix:
            result.append(MathFunctions.dot_product(row, vector))
        return result

    #Vector addition function; Combining the values for each hidden neuron
    @staticmethod
    def vector_add(vector_a, vector_b):
        result = []
        for i in range(len(vector_a)):
            result.append(vector_a[i] + vector_b[i])
        return result

    #Element wise multiplication function; Scaling each gradient by its activation derivative
    @staticmethod
    def elementwise_multiply(vector_a, vector_b):
        result = []
        for i in range(len(vector_a)):
            result.append(vector_a[i] * vector_b[i])
        return result

    #Matrix transpose function; Turning each column into a row
    @staticmethod
    def transpose(matrix):
        result = []
        if len(matrix) == 0:
            return result
        rows = len(matrix)
        cols = len(matrix[0])
        for col in range(cols):
            row = []
            for i in range(rows):
                row.append(0)
            result.append(row)
        for i in range(rows):
            for j in range(cols):
                result[j][i] = matrix[i][j]
        return result

    #Outer product function; Finding the gradient for each weight
    @staticmethod
    def outer_product(vector_a, vector_b):
        result = []
        for i in range(len(vector_a)):
            row = []
            for j in range(len(vector_b)):
                value = vector_a[i] * vector_b[j]
                row.append(value)
            result.append(row)
        return result

    #Matrix addition function; Adding gradients together for each weight
    @staticmethod
    def matrix_add(matrix_a, matrix_b):
        result = []
        for i in range(len(matrix_a)):
            row = []
            for j in range(len(matrix_a[i])):
                total = matrix_a[i][j] + matrix_b[i][j]
                row.append(total)
            result.append(row)
        return result

    #Gradient descent function; Updating a weight or bias using its gradient
    @staticmethod
    def gradient_descent_step(value, gradient, learning_rate):
        change = learning_rate * gradient
        new_value = value - change
        return new_value
    
