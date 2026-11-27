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
        return MathFunctions.dot_product(inputs, weights) + bias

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



