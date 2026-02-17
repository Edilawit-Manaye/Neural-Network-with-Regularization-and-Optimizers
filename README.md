# Neural Network 

This project implements a **neural network from scratch using only NumPy**, with **L2 regularization** and **dropout**, and compares **Gradient Descent**, **RMSProp**, **Adam**, and **Newton's method**. It also includes the **Muon** optimizer.

## Requirements
- Python 3.7+
- NumPy, scikit-learn, matplotlib

## Installation
```bash
pip install -r requirements.txt
```

## Run Training
```bash
python train.py
```

This will:
1. Load the Digits classification dataset (sklearn).
2. Train the same network architecture with each optimizer (GD, RMSProp, Adam, Newton).
3. Save learning curve plots (loss and test accuracy) to the project folder.
4. Run the Muon vs Adam comparison and save convergence plots.


```
## Project Structure
- `forwardprop.py` – Explicit forward propagation.
- `backprop.py` – Explicit backward propagation (gradient computation).
- `train.py` – Main training script with all optimizers.
- `optimizers.py` – GradientDescent, RMSProp, Adam, NewtonMethod, Muon (with Newton–Schulz).
- `demo_forward_backward.py` – Demonstration script showing forward/backward work correctly.
- `neural_network.py` – Class-based NN implementation.
- `main.py` – Alternative training script (class-based approach).
