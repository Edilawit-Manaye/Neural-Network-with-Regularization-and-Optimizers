import numpy as np


class GradientDescent:

    def __init__(self, lr=0.01):
        self.lr = lr
        self.velocity_W = None
        self.velocity_b = None

    def init_state(self, weights, biases):
        self.velocity_W = [np.zeros_like(w) for w in weights]
        self.velocity_b = [np.zeros_like(b) for b in biases]

    def step(self, weights, biases, grads_W, grads_b):
        if self.velocity_W is None:
            self.init_state(weights, biases)
        for i in range(len(weights)):
            weights[i] -= self.lr * grads_W[i]
            biases[i] -= self.lr * grads_b[i]


class GradientDescentMomentum:

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity_W = None
        self.velocity_b = None

    def init_state(self, weights, biases):
        self.velocity_W = [np.zeros_like(w) for w in weights]
        self.velocity_b = [np.zeros_like(b) for b in biases]

    def step(self, weights, biases, grads_W, grads_b):
        if self.velocity_W is None:
            self.init_state(weights, biases)
        for i in range(len(weights)):
            self.velocity_W[i] = self.momentum * self.velocity_W[i] + grads_W[i]
            self.velocity_b[i] = self.momentum * self.velocity_b[i] + grads_b[i]
            weights[i] -= self.lr * self.velocity_W[i]
            biases[i] -= self.lr * self.velocity_b[i]


class RMSProp:

    def __init__(self, lr=0.001, decay=0.9, eps=1e-8):
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self.sq_W = None
        self.sq_b = None

    def init_state(self, weights, biases):
        self.sq_W = [np.zeros_like(w) for w in weights]
        self.sq_b = [np.zeros_like(b) for b in biases]

    def step(self, weights, biases, grads_W, grads_b):
        if self.sq_W is None:
            self.init_state(weights, biases)
        for i in range(len(weights)):
            self.sq_W[i] = self.decay * self.sq_W[i] + (1 - self.decay) * (grads_W[i] ** 2)
            self.sq_b[i] = self.decay * self.sq_b[i] + (1 - self.decay) * (grads_b[i] ** 2)
            weights[i] -= self.lr * grads_W[i] / (np.sqrt(self.sq_W[i]) + self.eps)
            biases[i] -= self.lr * grads_b[i] / (np.sqrt(self.sq_b[i]) + self.eps)


class Adam:

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m_W = None
        self.m_b = None
        self.v_W = None
        self.v_b = None

    def init_state(self, weights, biases):
        self.m_W = [np.zeros_like(w) for w in weights]
        self.m_b = [np.zeros_like(b) for b in biases]
        self.v_W = [np.zeros_like(w) for w in weights]
        self.v_b = [np.zeros_like(b) for b in biases]
        self.t = 0

    def step(self, weights, biases, grads_W, grads_b):
        if self.m_W is None:
            self.init_state(weights, biases)
        self.t += 1
        for i in range(len(weights)):
            self.m_W[i] = self.beta1 * self.m_W[i] + (1 - self.beta1) * grads_W[i]
            self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * grads_b[i]
            self.v_W[i] = self.beta2 * self.v_W[i] + (1 - self.beta2) * (grads_W[i] ** 2)
            self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * (grads_b[i] ** 2)
            m_hat_W = self.m_W[i] / (1 - self.beta1 ** self.t)
            m_hat_b = self.m_b[i] / (1 - self.beta1 ** self.t)
            v_hat_W = self.v_W[i] / (1 - self.beta2 ** self.t)
            v_hat_b = self.v_b[i] / (1 - self.beta2 ** self.t)
            weights[i] -= self.lr * m_hat_W / (np.sqrt(v_hat_W) + self.eps)
            biases[i] -= self.lr * m_hat_b / (np.sqrt(v_hat_b) + self.eps)


class NewtonMethod:

    def __init__(self, lr=0.1, damping=0.1):
        self.lr = lr
        self.damping = damping
        self.acc_diag_H_W = None
        self.acc_diag_H_b = None

    def init_state(self, weights, biases):
        self.acc_diag_H_W = [np.zeros_like(w) + self.damping for w in weights]
        self.acc_diag_H_b = [np.zeros_like(b) + self.damping for b in biases]

    def step(self, weights, biases, grads_W, grads_b, model=None, X_batch=None, y_batch=None, l2_lambda=0.0):
        if self.acc_diag_H_W is None:
            self.init_state(weights, biases)
        for i in range(len(weights)):
            gW, gb = grads_W[i], grads_b[i]
            self.acc_diag_H_W[i] += gW ** 2
            self.acc_diag_H_b[i] += gb ** 2
            weights[i] -= self.lr * gW / (np.sqrt(self.acc_diag_H_W[i]) + 1e-8)
            biases[i] -= self.lr * gb / (np.sqrt(self.acc_diag_H_b[i]) + 1e-8)


def newton_schulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float64)
    fnorm = np.linalg.norm(X) + eps
    X = X / fnorm
    transpose_at_end = False
    if G.shape[0] > G.shape[1]:
        X = X.T
        transpose_at_end = True
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose_at_end:
        X = X.T
    n, m = X.shape
    scale = max(1.0, n / m) ** 0.5
    return X * scale


class Muon:

    def __init__(self, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5,
                 adam_lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.adam_lr = adam_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.velocity_W = None
        self.velocity_b = None
        self.m_b = None
        self.v_b = None
        self.m_W_out = None
        self.v_W_out = None
        self.t = 0

    def init_state(self, weights, biases):
        self.velocity_W = [np.zeros_like(w) for w in weights]
        self.velocity_b = [np.zeros_like(b) for b in biases]
        self.m_b = [np.zeros_like(b) for b in biases]
        self.v_b = [np.zeros_like(b) for b in biases]
        self.m_W_out = None
        self.v_W_out = None
        self.t = 0

    def step(self, weights, biases, grads_W, grads_b):
        if self.velocity_W is None:
            self.init_state(weights, biases)
        self.t += 1
        n_layers = len(weights)
        for i in range(n_layers):
            is_hidden_2d = (i < n_layers - 1) and (weights[i].ndim == 2 and weights[i].shape[0] > 1 and weights[i].shape[1] > 1)
            if is_hidden_2d:
                self.velocity_W[i] = self.momentum * self.velocity_W[i] + (1 - self.momentum) * grads_W[i]
                if self.nesterov:
                    update = (1 - self.momentum) * grads_W[i] + self.momentum * self.velocity_W[i]
                else:
                    update = self.velocity_W[i].copy()
                update = newton_schulz5(update, steps=self.ns_steps)
                weights[i] -= self.lr * update
                self.velocity_b[i] = self.momentum * self.velocity_b[i] + (1 - self.momentum) * grads_b[i]
                bias_update = (1 - self.momentum) * grads_b[i] + self.momentum * self.velocity_b[i] if self.nesterov else self.velocity_b[i]
                biases[i] -= self.lr * bias_update
            else:
                self.m_W_out = self.m_W_out if self.m_W_out is not None else [None] * n_layers
                self.v_W_out = self.v_W_out if self.v_W_out is not None else [None] * n_layers
                if self.m_W_out[i] is None:
                    self.m_W_out[i] = np.zeros_like(weights[i])
                    self.v_W_out[i] = np.zeros_like(weights[i])
                self.m_W_out[i] = self.beta1 * self.m_W_out[i] + (1 - self.beta1) * grads_W[i]
                self.v_W_out[i] = self.beta2 * self.v_W_out[i] + (1 - self.beta2) * (grads_W[i] ** 2)
                m_hat = self.m_W_out[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v_W_out[i] / (1 - self.beta2 ** self.t)
                weights[i] -= self.adam_lr * m_hat / (np.sqrt(v_hat) + self.eps)
                self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * grads_b[i]
                self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * (grads_b[i] ** 2)
                m_hat_b = self.m_b[i] / (1 - self.beta1 ** self.t)
                v_hat_b = self.v_b[i] / (1 - self.beta2 ** self.t)
                biases[i] -= self.adam_lr * m_hat_b / (np.sqrt(v_hat_b) + self.eps)
