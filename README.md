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
4. Run the bonus Muon vs Adam comparison and save convergence plots.

## Demonstrate Forward/Backward Propagation
```bash
python demo_forward_backward.py
```

This explicitly shows forward and backward propagation working layer by layer, demonstrating that the implementation is correct.

## Output Files
- `learning_curves_loss.png` – Training loss vs epoch for all four main optimizers.
- `learning_curves_accuracy.png` – Test accuracy vs epoch for all four.
- `muon_vs_adam_loss.png` – Bonus: Muon vs Adam (loss).
- `muon_vs_adam_accuracy.png` – Bonus: Muon vs Adam (accuracy).


## Project Structure
- `forwardprop.py` – Explicit forward propagation.
- `backprop.py` – Explicit backward propagation (gradient computation).
- `train.py` – Main training script with all optimizers.
- `optimizers.py` – GradientDescent, RMSProp, Adam, NewtonMethod, Muon (with Newton–Schulz).
- `demo_forward_backward.py` – Demonstration script showing forward/backward work correctly.
- `neural_network.py` – Class-based NN implementation.
- `main.py` – Alternative training script (class-based approach).
