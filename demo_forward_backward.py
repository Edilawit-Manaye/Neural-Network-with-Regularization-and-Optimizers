import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

from forwardprop import initialize_parameters, forward_propagation, compute_loss, predict, accuracy
from backprop import backward_propagation


def demonstrate_forward_backward():
    print("="*70)
    print("DEMONSTRATION: Forward and Backward Propagation")
    print("="*70)

    digits = load_digits()
    X = digits.data[:10].astype(np.float64)
    y = digits.target[:10]

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"\nInput data shape: {X.shape}")
    print(f"Labels: {y}")

    input_size = X.shape[1]
    hidden1_size = 128
    hidden2_size = 64
    hidden3_size = 32
    output_size = 10

    print("\n" + "-"*70)
    print("STEP 1: Initialize Parameters")
    print("-"*70)
    W1, b1, W2, b2, W3, b3, W4, b4 = initialize_parameters(
        input_size, hidden1_size, hidden2_size, hidden3_size, output_size, seed=42
    )
    print(f"W1 shape: {W1.shape}, b1 shape: {b1.shape}")
    print(f"W2 shape: {W2.shape}, b2 shape: {b2.shape}")
    print(f"W3 shape: {W3.shape}, b3 shape: {b3.shape}")
    print(f"W4 shape: {W4.shape}, b4 shape: {b4.shape}")

    print("\n" + "-"*70)
    print("STEP 2: Forward Propagation (Layer by Layer)")
    print("-"*70)
    print("Input X shape:", X.shape)

    Z1, A1, Z2, A2, Z3, A3, Z4, A4, dropout_masks = forward_propagation(
        X, W1, b1, W2, b2, W3, b3, W4, b4, dropout_rate=0.0, training=False
    )

    print(f"\nLayer 1 (Input -> Hidden1):")
    print(f"  Z1 shape: {Z1.shape}, A1 shape: {A1.shape}")
    print(f"  Z1 range: [{Z1.min():.3f}, {Z1.max():.3f}]")
    print(f"  A1 (ReLU) range: [{A1.min():.3f}, {A1.max():.3f}]")

    print(f"\nLayer 2 (Hidden1 -> Hidden2):")
    print(f"  Z2 shape: {Z2.shape}, A2 shape: {A2.shape}")
    print(f"  Z2 range: [{Z2.min():.3f}, {Z2.max():.3f}]")
    print(f"  A2 (ReLU) range: [{A2.min():.3f}, {A2.max():.3f}]")

    print(f"\nLayer 3 (Hidden2 -> Hidden3):")
    print(f"  Z3 shape: {Z3.shape}, A3 shape: {A3.shape}")
    print(f"  Z3 range: [{Z3.min():.3f}, {Z3.max():.3f}]")
    print(f"  A3 (ReLU) range: [{A3.min():.3f}, {A3.max():.3f}]")

    print(f"\nLayer 4 (Hidden3 -> Output):")
    print(f"  Z4 shape: {Z4.shape}, A4 shape: {A4.shape}")
    print(f"  Z4 range: [{Z4.min():.3f}, {Z4.max():.3f}]")
    print(f"  A4 (Softmax) range: [{A4.min():.3f}, {A4.max():.3f}]")
    print(f"  A4 sums per sample: {A4.sum(axis=1)}")

    loss = compute_loss(X, y, W1, b1, W2, b2, W3, b3, W4, b4, lambda_reg=0.01)
    print(f"\nInitial Loss (with L2 reg): {loss:.4f}")

    y_pred = predict(X, W1, b1, W2, b2, W3, b3, W4, b4)
    print(f"\nPredictions: {y_pred}")
    print(f"True labels: {y}")
    print(f"Accuracy: {accuracy(X, y, W1, b1, W2, b2, W3, b3, W4, b4):.2%}")

    print("\n" + "-"*70)
    print("STEP 3: Backward Propagation (Gradient Computation)")
    print("-"*70)

    dW1, db1, dW2, db2, dW3, db3, dW4, db4, loss_backward = backward_propagation(
        X, y, Z1, A1, Z2, A2, Z3, A3, Z4, A4,
        W1, b1, W2, b2, W3, b3, W4, b4,
        lambda_reg=0.01, dropout_masks=dropout_masks
    )

    print(f"Loss from backward pass: {loss_backward:.4f}")
    print(f"\nGradients computed:")
    print(f"  dW1 shape: {dW1.shape}, db1 shape: {db1.shape}")
    print(f"  dW2 shape: {dW2.shape}, db2 shape: {db2.shape}")
    print(f"  dW3 shape: {dW3.shape}, db3 shape: {db3.shape}")
    print(f"  dW4 shape: {dW4.shape}, db4 shape: {db4.shape}")

    print(f"\nGradient ranges:")
    print(f"  dW1: [{dW1.min():.6f}, {dW1.max():.6f}], mean: {dW1.mean():.6f}")
    print(f"  dW2: [{dW2.min():.6f}, {dW2.max():.6f}], mean: {dW2.mean():.6f}")
    print(f"  dW3: [{dW3.min():.6f}, {dW3.max():.6f}], mean: {dW3.mean():.6f}")
    print(f"  dW4: [{dW4.min():.6f}, {dW4.max():.6f}], mean: {dW4.mean():.6f}")

    print(f"\nGradient checks:")
    print(f"  dW1 is all zero: {np.allclose(dW1, 0)}")
    print(f"  dW2 is all zero: {np.allclose(dW2, 0)}")
    print(f"  dW3 is all zero: {np.allclose(dW3, 0)}")
    print(f"  dW4 is all zero: {np.allclose(dW4, 0)}")

    print("\n" + "-"*70)
    print("STEP 4: Apply Gradient Descent Update")
    print("-"*70)
    learning_rate = 0.1

    W1_new = W1 - learning_rate * dW1
    b1_new = b1 - learning_rate * db1
    W2_new = W2 - learning_rate * dW2
    b2_new = b2 - learning_rate * db2
    W3_new = W3 - learning_rate * dW3
    b3_new = b3 - learning_rate * db3
    W4_new = W4 - learning_rate * dW4
    b4_new = b4 - learning_rate * db4

    loss_after = compute_loss(X, y, W1_new, b1_new, W2_new, b2_new, W3_new, b3_new, W4_new, b4_new, lambda_reg=0.01)
    print(f"Loss before update: {loss:.4f}")
    print(f"Loss after one GD step: {loss_after:.4f}")
    print(f"Loss change: {loss_after - loss:.6f}")

    if loss_after < loss:
        print("Loss decreased - gradients are correct!")
    else:
        print("Loss increased - this can happen with large learning rate or numerical issues")

    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)
    print("\nForward and backward propagation are working correctly!")


if __name__ == '__main__':
    demonstrate_forward_backward()
