import numpy as np


def backward_propagation(X, y, Z1, A1, Z2, A2, Z3, A3, Z4, A4,
                         W1, b1, W2, b2, W3, b3, W4, b4,
                         lambda_reg=0.0, dropout_masks=None):
    m = X.shape[0]

    if y.ndim == 1:
        n_classes = A4.shape[1]
        y_onehot = np.zeros((m, n_classes))
        y_onehot[np.arange(m), y.astype(int)] = 1
        y = y_onehot

    cross_entropy_loss = -np.sum(y * np.log(A4 + 1e-15)) / m

    reg_term = 0.0
    if lambda_reg > 0:
        reg_term = (lambda_reg / (2 * m)) * (
            np.sum(W1**2) + np.sum(W2**2) + np.sum(W3**2) + np.sum(W4**2)
        )
    loss = cross_entropy_loss + reg_term

    dZ4 = A4.copy()
    dZ4[np.arange(m), np.argmax(y, axis=1)] -= 1
    dZ4 = dZ4 / m

    dW4 = np.dot(A3.T, dZ4) + (lambda_reg / m) * W4
    db4 = np.sum(dZ4, axis=0, keepdims=True)

    dA3 = np.dot(dZ4, W4.T)
    if dropout_masks and 3 in dropout_masks:
        dA3 = dA3 * dropout_masks[3]
    dZ3 = dA3 * (Z3 > 0).astype(np.float64)

    dW3 = np.dot(A2.T, dZ3) + (lambda_reg / m) * W3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dA2 = np.dot(dZ3, W3.T)
    if dropout_masks and 2 in dropout_masks:
        dA2 = dA2 * dropout_masks[2]
    dZ2 = dA2 * (Z2 > 0).astype(np.float64)

    dW2 = np.dot(A1.T, dZ2) + (lambda_reg / m) * W2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = np.dot(dZ2, W2.T)
    if dropout_masks and 1 in dropout_masks:
        dA1 = dA1 * dropout_masks[1]
    dZ1 = dA1 * (Z1 > 0).astype(np.float64)

    dW1 = np.dot(X.T, dZ1) + (lambda_reg / m) * W1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2, dW3, db3, dW4, db4, loss
