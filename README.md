# Neural Network

This project implements a **neural network from scratch using only NumPy**, with **L2 regularization** and **dropout**, and compares **Gradient Descent**, **GD with Momentum**, **RMSProp**, **Adam**, and **Newton's method**. It also includes the **Muon** optimizer.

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
2. Train the same network architecture with each optimizer (GD, GD with Momentum, RMSProp, Adam, Newton).
3. Display learning curve plots (loss and test accuracy) interactively.
4. Run the Muon vs Adam comparison and display convergence plots interactively.

## Demonstrate Forward/Backward Propagation
```bash
python demo_forward_backward.py
```

This shows forward and backward propagation working layer by layer.

## Project Structure
- `forwardprop.py` - Forward propagation
- `backprop.py` - Backward propagation (gradient computation)
- `train.py` - Main training script with all optimizers
- `optimizers.py` - GradientDescent, GradientDescentMomentum, RMSProp, Adam, NewtonMethod, Muon (Newton-Schulz)
- `demo_forward_backward.py` - Demo: forward/backward propagation
- `neural_network.py` - Class-based neural network implementation
- `main.py` - Alternative training script (class-based)
