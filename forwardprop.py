import numpy as np


def relu(x):
    return np.maximum(0, x) 


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=1, keepdims=True) + 1e-15)


def initialize_parameters(input_size, hidden1_size, hidden2_size, hidden3_size, output_size, seed=42):
    np.random.seed(seed)
    W1 = np.random.randn(input_size, hidden1_size) * np.sqrt(2.0 / input_size)
    b1 = np.zeros((1, hidden1_size))
    W2 = np.random.randn(hidden1_size, hidden2_size) * np.sqrt(2.0 / hidden1_size)
    b2 = np.zeros((1, hidden2_size))
    W3 = np.random.randn(hidden2_size, hidden3_size) * np.sqrt(2.0 / hidden2_size)
    b3 = np.zeros((1, hidden3_size))
    W4 = np.random.randn(hidden3_size, output_size) * np.sqrt(2.0 / hidden3_size)
    b4 = np.zeros((1, output_size))
    return W1, b1, W2, b2, W3, b3, W4, b4


def forward_propagation(X, W1, b1, W2, b2, W3, b3, W4, b4, dropout_rate=0.0, training=True):
    dropout_masks = {}

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)
    if training and dropout_rate > 0:
        mask1 = (np.random.rand(*A1.shape) > dropout_rate).astype(np.float64) / (1 - dropout_rate)
        dropout_masks[1] = mask1
        A1 = A1 * mask1

    Z2 = np.dot(A1, W2) + b2
    A2 = relu(Z2)
    if training and dropout_rate > 0:
        mask2 = (np.random.rand(*A2.shape) > dropout_rate).astype(np.float64) / (1 - dropout_rate)
        dropout_masks[2] = mask2
        A2 = A2 * mask2

    Z3 = np.dot(A2, W3) + b3
    A3 = relu(Z3)
    if training and dropout_rate > 0:
        mask3 = (np.random.rand(*A3.shape) > dropout_rate).astype(np.float64) / (1 - dropout_rate)
        dropout_masks[3] = mask3
        A3 = A3 * mask3

    Z4 = np.dot(A3, W4) + b4
    A4 = softmax(Z4)

    return Z1, A1, Z2, A2, Z3, A3, Z4, A4, dropout_masks


def compute_loss(X, y, W1, b1, W2, b2, W3, b3, W4, b4, lambda_reg=0.0):
    _, _, _, _, _, _, _, A4, _ = forward_propagation(X, W1, b1, W2, b2, W3, b3, W4, b4, dropout_rate=0.0, training=False)
    m = X.shape[0]

    if y.ndim == 1:
        y_onehot = np.zeros((m, A4.shape[1]))
        y_onehot[np.arange(m), y.astype(int)] = 1
        y = y_onehot

    cross_entropy_loss = -np.sum(y * np.log(A4 + 1e-15)) / m

    reg_term = 0.0
    if lambda_reg > 0:
        reg_term = (lambda_reg / (2 * m)) * (
            np.sum(W1**2) + np.sum(W2**2) + np.sum(W3**2) + np.sum(W4**2)
        )

    return cross_entropy_loss + reg_term


def predict(X, W1, b1, W2, b2, W3, b3, W4, b4):
    _, _, _, _, _, _, _, A4, _ = forward_propagation(X, W1, b1, W2, b2, W3, b3, W4, b4, dropout_rate=0.0, training=False)
    return np.argmax(A4, axis=1)


def accuracy(X, y, W1, b1, W2, b2, W3, b3, W4, b4):
    y_pred = predict(X, W1, b1, W2, b2, W3, b3, W4, b4)
    if y.ndim > 1:
        y = np.argmax(y, axis=1)
    return np.mean(y_pred == y)
