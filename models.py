import numpy as np

class Layer:
    def __init__(self):
        self.input, self.output = None, None
    def forward(self, input_data): raise NotImplementedError
    def backward(self, output_gradient, learning_rate): raise NotImplementedError

class Linear(Layer):
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.bias = np.zeros((1, output_size))

    def forward(self, input_data):
        self.input = input_data 
        return np.dot(self.input, self.weights) + self.bias

    # 补丁：加入了 l2_lambda 参数
    def backward(self, output_gradient, learning_rate, l2_lambda=0.0):
        input_gradient = np.dot(output_gradient, self.weights.T)
        weights_gradient = np.dot(self.input.T, output_gradient)
        bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        # 权重更新，包含 L2 正则化
        self.weights = self.weights - learning_rate * (weights_gradient + l2_lambda * self.weights)
        self.bias = self.bias - learning_rate * bias_gradient
        return input_gradient

class ReLU(Layer):
    def __init__(self): super().__init__()
    def forward(self, input_data):
        self.input = input_data
        return np.maximum(0, input_data)
    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.input > 0)

class Sigmoid(Layer):
    def __init__(self): super().__init__()
    def forward(self, input_data):
        self.input = input_data
        input_data = np.clip(input_data, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-input_data))
        return self.output
    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.output * (1.0 - self.output))

class SoftmaxWithCrossEntropy(Layer):
    def __init__(self):
        super().__init__()
        self.prob, self.true_label = None, None

    def forward(self, input_data, true_label):
        self.true_label = true_label
        max_val = np.max(input_data, axis=1, keepdims=True)
        exp_x = np.exp(input_data - max_val)
        self.prob = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        batch_size = input_data.shape[0]
        return -np.sum(self.true_label * np.log(self.prob + 1e-7)) / batch_size

    def backward(self):
        batch_size = self.true_label.shape[0]
        return (self.prob - self.true_label) / batch_size