import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from neural_network import NeuralNetwork
from optimizers import GradientDescent, GradientDescentMomentum, RMSProp, Adam, NewtonMethod, Muon


def load_data():
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    return X_train, y_train, X_val, y_val


def train_one_optimizer(optimizer_name, optimizer, X_train, y_train, X_val, y_val,
                        layer_sizes, l2_lambda, dropout_rate, epochs, batch_size, seed=42):
    model = NeuralNetwork(layer_sizes, activation='relu', seed=seed)
    if hasattr(optimizer, 'init_state'):
        optimizer.init_state(model.weights, model.biases)

    history_loss = []
    history_acc = []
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

            model.forward(X_batch, dropout_rate=dropout_rate, training=True)
            grads_W, grads_b = model.backward(y_batch, l2_lambda=l2_lambda)

            if "Newton" in optimizer_name:
                optimizer.step(model.weights, model.biases, grads_W, grads_b,
                              model, X_batch, y_batch, l2_lambda)
            else:
                optimizer.step(model.weights, model.biases, grads_W, grads_b)

            batch_loss = model.compute_loss(X_batch, y_batch, l2_lambda=0)
            epoch_loss += batch_loss
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        acc = model.accuracy(X_val, y_val)
        history_loss.append(avg_loss)
        history_acc.append(acc)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  {optimizer_name} Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {acc:.4f}")

    return history_loss, history_acc


def run_main_comparison():
    print("Loading data...")
    X_train, y_train, X_val, y_val = load_data()
    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    layer_sizes = [n_features, 64, 32, 16, n_classes]
    l2_lambda = 0.01
    dropout_rate = 0.2
    epochs = 150
    batch_size = 64

    optimizers = {
        'Gradient Descent': GradientDescent(lr=0.1),
        'GD with Momentum': GradientDescentMomentum(lr=0.02, momentum=0.9),
        'RMSProp': RMSProp(lr=0.001, decay=0.9),
        'Adam': Adam(lr=0.001, beta1=0.9, beta2=0.999),
        "Newton's method": NewtonMethod(lr=0.3, damping=1e-2),
    }

    results = {}
    for name, opt in optimizers.items():
        print(f"\nTraining with {name}...")
        loss_hist, acc_hist = train_one_optimizer(
            name, opt, X_train, y_train, X_val, y_val,
            layer_sizes, l2_lambda, dropout_rate, epochs, batch_size
        )
        results[name] = {'loss': loss_hist, 'accuracy': acc_hist}

    plt.figure(figsize=(10, 6))
    for name, data in results.items():
        plt.plot(data['loss'], label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Learning Curves: Training Loss vs Epoch (All Optimizers)', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("\nDisplaying: Learning Curves - Training Loss")
    plt.show()
    plt.close()

    plt.figure(figsize=(10, 6))
    for name, data in results.items():
        plt.plot(np.array(data['accuracy']) * 100, label=name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Validation Accuracy (%)', fontsize=12)
    plt.title('Learning Curves: Validation Accuracy vs Epoch (All Optimizers)', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("Displaying: Learning Curves - Test Accuracy")
    plt.show()
    plt.close()

    return results


def run_bonus_muon_vs_adam():
    print("\n" + "="*60)
    print("BONUS: Muon vs Adam comparison")
    print("="*60)
    X_train, y_train, X_val, y_val = load_data()
    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    layer_sizes = [n_features, 64, 32, 16, n_classes]
    l2_lambda = 0.01
    dropout_rate = 0.2
    epochs = 150
    batch_size = 64

    optimizers_bonus = {
        'Adam': Adam(lr=0.001, beta1=0.9, beta2=0.999),
        'Muon': Muon(lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, adam_lr=1e-3),
    }
    results_bonus = {}
    for name, opt in optimizers_bonus.items():
        print(f"\nTraining with {name}...")
        loss_hist, acc_hist = train_one_optimizer(
            name, opt, X_train, y_train, X_val, y_val,
            layer_sizes, l2_lambda, dropout_rate, epochs, batch_size, seed=43
        )
        results_bonus[name] = {'loss': loss_hist, 'accuracy': acc_hist}

    plt.figure(figsize=(10, 6))
    plt.plot(results_bonus['Adam']['loss'], label='Adam', linewidth=2, color='C0')
    plt.plot(results_bonus['Muon']['loss'], label='Muon', linewidth=2, color='C1')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Bonus: Muon vs Adam - Convergence (Training Loss)', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("\nDisplaying: Muon vs Adam - Training Loss")
    plt.show()
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(np.array(results_bonus['Adam']['accuracy']) * 100, label='Adam', linewidth=2, color='C0')
    plt.plot(np.array(results_bonus['Muon']['accuracy']) * 100, label='Muon', linewidth=2, color='C1')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Validation Accuracy (%)', fontsize=12)
    plt.title('Bonus: Muon vs Adam - Convergence (Validation Accuracy)', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print("Displaying: Muon vs Adam - Test Accuracy")
    plt.show()
    plt.close()


if __name__ == '__main__':
    print("Neural Network from Scratch - Optimizer Comparison")
    print("Task: Classification (Digits). L2 + Dropout enabled.")
    results = run_main_comparison()
    run_bonus_muon_vs_adam()
    print("\nAll training completed.")
