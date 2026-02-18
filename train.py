import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from forwardprop import initialize_parameters, forward_propagation, compute_loss, accuracy
from backprop import backward_propagation
from optimizers import GradientDescent, GradientDescentMomentum, RMSProp, Adam, NewtonMethod, Muon


def load_data():
    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target

    print(f"Feature shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, y_train, X_test, y_test


def train_with_optimizer(optimizer_name, optimizer, X_train, y_train, X_test, y_test,
                        W1, b1, W2, b2, W3, b3, W4, b4,
                        epochs, batch_size, learning_rate, lambda_reg, dropout_rate, seed=42):
    np.random.seed(seed)
    W1, b1, W2, b2, W3, b3, W4, b4 = (
        W1.copy(), b1.copy(), W2.copy(), b2.copy(),
        W3.copy(), b3.copy(), W4.copy(), b4.copy()
    )

    weights = [W1, W2, W3, W4]
    biases = [b1, b2, b3, b4]
    if hasattr(optimizer, 'init_state'):
        optimizer.init_state(weights, biases)

    loss_history = []
    accuracy_history = []
    n_samples = X_train.shape[0]
    indices = np.arange(n_samples)

    for epoch in range(epochs):
        np.random.shuffle(indices)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_idx = indices[start:end]
            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]

            Z1, A1, Z2, A2, Z3, A3, Z4, A4, dropout_masks = forward_propagation(
                X_batch, W1, b1, W2, b2, W3, b3, W4, b4,
                dropout_rate=dropout_rate, training=True
            )

            dW1, db1, dW2, db2, dW3, db3, dW4, db4, batch_loss = backward_propagation(
                X_batch, y_batch, Z1, A1, Z2, A2, Z3, A3, Z4, A4,
                W1, b1, W2, b2, W3, b3, W4, b4,
                lambda_reg=lambda_reg, dropout_masks=dropout_masks
            )

            grads_W = [dW1, dW2, dW3, dW4]
            grads_b = [db1, db2, db3, db4]

            if "Newton" in optimizer_name:
                optimizer.step(weights, biases, grads_W, grads_b,
                              model=None, X_batch=X_batch, y_batch=y_batch, l2_lambda=lambda_reg)
            else:
                optimizer.step(weights, biases, grads_W, grads_b)

            W1, W2, W3, W4 = weights
            b1, b2, b3, b4 = biases

            epoch_loss += batch_loss
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        val_acc = accuracy(X_test, y_test, W1, b1, W2, b2, W3, b3, W4, b4)
        loss_history.append(avg_loss)
        accuracy_history.append(val_acc)

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  {optimizer_name} Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Test Acc: {val_acc:.4f}")

    return loss_history, accuracy_history


def main():
    print("="*70)
    print("Neural Network from Scratch - Optimizer Comparison")
    print("Task: Classification (Digits). L2 + Dropout enabled.")
    print("="*70)

    print("\nLoading data...")
    X_train, y_train, X_test, y_test = load_data()

    input_size = X_train.shape[1]
    hidden1_size = 128
    hidden2_size = 64
    hidden3_size = 32
    output_size = 10

    print(f"\nNetwork architecture:")
    print(f"  Input: {input_size}")
    print(f"  Hidden1: {hidden1_size}")
    print(f"  Hidden2: {hidden2_size}")
    print(f"  Hidden3: {hidden3_size}")
    print(f"  Output: {output_size}")

    epochs = 150
    batch_size = 64
    learning_rate = 0.1
    lambda_reg = 0.01
    dropout_rate = 0.2

    W1_init, b1_init, W2_init, b2_init, W3_init, b3_init, W4_init, b4_init = initialize_parameters(
        input_size, hidden1_size, hidden2_size, hidden3_size, output_size, seed=42
    )

    optimizers = {
        'Gradient Descent': GradientDescent(lr=learning_rate),
        'GD with Momentum': GradientDescentMomentum(lr=learning_rate, momentum=0.9),
        'RMSProp': RMSProp(lr=0.001, decay=0.9),
        'Adam': Adam(lr=0.001, beta1=0.9, beta2=0.999),
        "Newton's method": NewtonMethod(lr=0.1, damping=0.1),
    }

    results = {}
    for name, opt in optimizers.items():
        print(f"\n{'='*70}")
        print(f"Training with {name}...")
        print('='*70)
        loss_hist, acc_hist = train_with_optimizer(
            name, opt, X_train, y_train, X_test, y_test,
            W1_init, b1_init, W2_init, b2_init, W3_init, b3_init, W4_init, b4_init,
            epochs, batch_size, learning_rate, lambda_reg, dropout_rate, seed=42
        )
        results[name] = {'loss': loss_hist, 'accuracy': acc_hist}

    plt.figure(figsize=(12, 6))
    for name, data in results.items():
        plt.plot(data['loss'], label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Learning Curves: Training Loss vs Epoch (All Optimizers)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("\nDisplaying: Learning Curves - Training Loss")
    plt.show()
    plt.close()

    plt.figure(figsize=(12, 6))
    for name, data in results.items():
        plt.plot(np.array(data['accuracy']) * 100, label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Learning Curves: Test Accuracy vs Epoch (All Optimizers)', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("Displaying: Learning Curves - Test Accuracy")
    plt.show()
    plt.close()

    print("\n" + "="*70)
    print("BONUS: Muon vs Adam comparison")
    print("="*70)

    optimizers_bonus = {
        'Adam': Adam(lr=0.001, beta1=0.9, beta2=0.999),
        'Muon': Muon(lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, adam_lr=1e-3),
    }

    results_bonus = {}
    for name, opt in optimizers_bonus.items():
        print(f"\nTraining with {name}...")
        loss_hist, acc_hist = train_with_optimizer(
            name, opt, X_train, y_train, X_test, y_test,
            W1_init, b1_init, W2_init, b2_init, W3_init, b3_init, W4_init, b4_init,
            epochs, batch_size, learning_rate, lambda_reg, dropout_rate, seed=43
        )
        results_bonus[name] = {'loss': loss_hist, 'accuracy': acc_hist}

    plt.figure(figsize=(12, 6))
    plt.plot(results_bonus['Adam']['loss'], label='Adam', linewidth=2, color='C0')
    plt.plot(results_bonus['Muon']['loss'], label='Muon', linewidth=2, color='C1')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Bonus: Muon vs Adam - Convergence (Training Loss)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("\nDisplaying: Muon vs Adam - Training Loss")
    plt.show()
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(np.array(results_bonus['Adam']['accuracy']) * 100, label='Adam', linewidth=2, color='C0')
    plt.plot(np.array(results_bonus['Muon']['accuracy']) * 100, label='Muon', linewidth=2, color='C1')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Bonus: Muon vs Adam - Convergence (Test Accuracy)', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("Displaying: Muon vs Adam - Test Accuracy")
    plt.show()
    plt.close()

    print("\n" + "="*70)
    print("All training completed!")
    print("="*70)


if __name__ == '__main__':
    main()
