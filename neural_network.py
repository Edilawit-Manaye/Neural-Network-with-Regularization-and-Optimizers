import numpy as np


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(np.float64)


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=1, keepdims=True) + 1e-15)


class NeuralNetwork:

    def __init__(self, layer_sizes, activation='relu', seed=42):
        np.random.seed(seed)
        self.layer_sizes = layer_sizes
        self.activation_name = activation
        self.act = relu if activation == 'relu' else sigmoid
        self.act_deriv = relu_derivative if activation == 'relu' else sigmoid_derivative

        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
            scale = np.sqrt(2.0 / n_in) if activation == 'relu' else np.sqrt(1.0 / n_in)
            self.weights.append(np.random.randn(n_in, n_out) * scale)
            self.biases.append(np.zeros((1, n_out)))

        self.cache = {}
        self.dropout_masks = {}

    def forward(self, X, dropout_rate=0.0, training=True):
        self.cache = {}
        self.cache['A0'] = X
        A = X

        for i in range(len(self.weights)):
            W, b = self.weights[i], self.biases[i]
            Z = A @ W + b
            self.cache[f'Z{i+1}'] = Z
            self.cache[f'A{i}'] = A

            if i < len(self.weights) - 1:
                A = self.act(Z)
                if training and dropout_rate > 0:
                    mask = (np.random.rand(*A.shape) > dropout_rate).astype(np.float64) / (1 - dropout_rate)
                    self.dropout_masks[i] = mask
                    A = A * mask
                self.cache[f'A{i+1}'] = A
            else:
                A = softmax(Z)
                self.cache[f'A{i+1}'] = A

        return A

    def backward(self, y_true, l2_lambda=0.0):
        m = y_true.shape[0]
        if y_true.ndim == 1:
            n_classes = self.layer_sizes[-1]
            y_onehot = np.zeros((m, n_classes))
            y_onehot[np.arange(m), y_true.astype(int)] = 1
            y_true = y_onehot

        grads_W = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        A_last = self.cache[f'A{len(self.weights)}']
        dZ = A_last - y_true

        for i in range(len(self.weights) - 1, -1, -1):
            A_prev = self.cache[f'A{i}']
            grads_W[i] = (A_prev.T @ dZ) / m
            grads_b[i] = np.sum(dZ, axis=0, keepdims=True) / m

            if l2_lambda > 0:
                grads_W[i] = grads_W[i] + l2_lambda * self.weights[i]

            if i > 0:
                dA = dZ @ self.weights[i].T
                Z_prev = self.cache[f'Z{i}']
                dZ = dA * self.act_deriv(Z_prev)
                if i - 1 in self.dropout_masks:
                    dZ = dZ * self.dropout_masks[i - 1]

        return grads_W, grads_b

    def compute_loss(self, X, y_true, l2_lambda=0.0):
        pred = self.forward(X, dropout_rate=0.0, training=False)
        m = y_true.shape[0]
        if y_true.ndim == 1:
            n_classes = self.layer_sizes[-1]
            y_onehot = np.zeros((m, n_classes))
            y_onehot[np.arange(m), y_true.astype(int)] = 1
            y_true = y_onehot
        ce = -np.sum(y_true * np.log(pred + 1e-15)) / m
        l2_term = 0.0
        if l2_lambda > 0:
            for W in self.weights:
                l2_term += np.sum(W ** 2)
            l2_term = (l2_lambda / 2) * l2_term
        return ce + l2_term

    def accuracy(self, X, y_true):
        pred = self.forward(X, dropout_rate=0.0, training=False)
        pred_labels = np.argmax(pred, axis=1)
        if y_true.ndim > 1:
            y_true = np.argmax(y_true, axis=1)
        return np.mean(pred_labels == y_true)

    def get_params_flat(self):
        return np.concatenate([w.flatten() for w in self.weights] + [b.flatten() for b in self.biases])

    def set_params_flat(self, theta):
        idx = 0
        for i in range(len(self.weights)):
            n = self.weights[i].size
            self.weights[i] = theta[idx:idx + n].reshape(self.weights[i].shape).copy()
            idx += n
        for i in range(len(self.biases)):
            n = self.biases[i].size
            self.biases[i] = theta[idx:idx + n].reshape(self.biases[i].shape).copy()
            idx += n
