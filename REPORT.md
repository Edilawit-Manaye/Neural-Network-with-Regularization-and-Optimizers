# Neural Network: Optimizer Comparison


---

# 1. Project Overview

## 1.1 Purpose
- Build a **neural network from scratch using only NumPy**.
- Train it on a **classification task** (Digits dataset: 10 classes).
- Use **L2 regularization** and **dropout** to reduce overfitting.
- **Compare multiple optimizers**: Gradient Descent, GD with Momentum, RMSProp, Adam, Newton's method, and Muon.

## 1.2 Task Chosen
- **Classification**.
- **Dataset**: Digits (8×8 images of handwritten digits 0–9). 64 features, 10 classes. From sklearn.
- **Goal**: Predict the correct digit with high accuracy.

## 1.3 Why This Matters
- Understanding how optimizers work helps us train better models.
- Different optimizers can give different speed and final accuracy.

---

# 2. Model and Training Setup

## 2.1 Network Architecture
- **Input layer**: 64 (one value per pixel).
- **Hidden layer 1**: 128 neurons, ReLU.
- **Hidden layer 2**: 64 neurons, ReLU.
- **Hidden layer 3**: 32 neurons, ReLU.
- **Output layer**: 10 neurons, softmax (probabilities for each digit).
- So: **3 hidden layers** as required; total 5 layers (input → 3 hidden → output).

## 2.2 Regularization
- **L2 regularization**: We add a penalty (λ/2m)×(sum of all weights²) to the loss, with **λ = 0.01**. This pulls weights toward zero and reduces overfitting.
- **Dropout**: During training we randomly set 20% of hidden-neuron outputs to zero (**dropout rate = 0.2**). At test time we use all neurons. This also reduces overfitting.

## 2.3 Training Setup (Same for All Optimizers)
- **Epochs**: 150 (one epoch = one full pass over the training data).
- **Batch size**: 64 (mini-batch gradient descent).
- **Data split**: 80% train, 20% test. Features are scaled (zero mean, unit variance) for stability.
- **Initialization**: He initialization for weights (good for ReLU). Same random seed (42) for fair comparison.

---

# 3. Optimizers: Ideas and Parameters

## 3.1 Gradient Descent (GD)
- **Idea**: Update each parameter by subtracting **learning rate × gradient**. The gradient points toward higher loss (uphill), so we move **opposite** to it to decrease loss (downhill).
- **Parameters**: **Learning rate = 0.1** (common default for plain GD on this scale).
- **Characteristics**: Same step size for every parameter; simple and stable; can be slow or get stuck in plateaus.

## 3.2 GD with Momentum
- **Idea**: Keep a **velocity** (running average of gradients). Update: velocity = momentum×velocity + gradient, then param -= lr×velocity. So the optimizer “remembers” past gradients and tends to keep moving in the same direction (e.g. if it was going north, it continues north until gradients change). This smooths updates and can speed up convergence.
- **Parameters**: **Learning rate = 0.1** (same as GD for fair comparison), **momentum = 0.9** (standard value; strong memory of past direction).
- **Characteristics**: Same single learning rate for all parameters (like GD). Often converges faster and more smoothly than plain GD.

## 3.3 RMSProp (Root Mean Square Propagation)
- **Idea**: Keep a **long-term running average of squared gradients** per parameter. Then divide the gradient by the square root of this average before updating. So parameters that usually have large gradients get smaller effective steps; parameters with small gradients get larger steps. This **adapts the step size per parameter**.
- **Parameters**: **Learning rate = 0.001** (smaller than GD because the denominator already scales the step), **decay = 0.9** (how much past squared gradients are kept).
- **Characteristics**: Adaptive per parameter; often more stable than plain GD on problems with different scales.

## 3.4 Adam (Adaptive Moment Estimation)
- **Idea**: Combines **momentum** (first moment: average of gradients) and **RMSProp-style** scaling (second moment: average of squared gradients). Uses **bias correction** so early steps are not too small. Update: param -= lr × (corrected first moment) / (sqrt(corrected second moment) + ε).
- **Parameters**: **Learning rate = 0.001**, **β1 = 0.9**, **β2 = 0.999** (standard values from the Adam paper and most libraries). β1 controls the memory for the gradient; β2 controls the memory for squared gradients (long-term scale). We use these defaults because they are well-tested and rarely need tuning.
- **Characteristics**: Very popular default; good balance of speed and stability; per-parameter adaptive step.

## 3.5 Newton's Method (Our Version)
- **Idea**: Classic Newton uses the Hessian (second derivatives); that is expensive. We use a **diagonal approximation**: for each parameter we accumulate squared gradients (like AdaGrad) and divide the gradient by the square root of this. So each parameter gets its own step size based on how large its gradients have been.
- **Parameters**: **Learning rate = 0.1**, **damping = 0.1** (added to the denominator for numerical stability).
- **Characteristics**: Second-order style; per-parameter scaling; can converge well when the diagonal approximation is reasonable.

## 3.6 Muon
- **Idea**: Optimizer for **2D weight matrices** (hidden layers). Uses **momentum** (with Nesterov), then **orthogonalizes** the update matrix using a Newton–Schulz iteration (so the update is spread more evenly across directions). The **output layer and biases** use **Adam**. So Muon is a hybrid: Muon for hidden weights, Adam for the rest.
- **Parameters**: **lr = 0.02**, **momentum = 0.95**, **Nesterov = True**, **ns_steps = 5**, **adam_lr = 1e-3** for the output layer, **β1 = 0.9**, **β2 = 0.999**. We follow the reference (Keller Jordan) for these choices.
- **Characteristics**: Designed for large models; in our small project it trains well and is comparable to Adam.

---

# 4. How We Chose Hyperparameters

- **Standard defaults**: For Adam and RMSProp we used the usual values from the literature and from libraries (e.g. β1=0.9, β2=0.999 for Adam; decay=0.9 for RMSProp). These are known to work well across many tasks.
- **Fair comparison**: We kept the same data, architecture, epochs, batch size, L2, and dropout for every optimizer. For GD and GD with Momentum we used the same learning rate (0.1) so the only difference is momentum.
- **Stability**: For Newton we added damping (0.1) so the denominator never gets too small. For adaptive methods we used smaller learning rates (0.001) because they already scale the step per parameter.
- **Reference**: For Muon we followed the recommended settings from the Muon reference rather than tuning from scratch.
- **If we had to tune**: We could do a grid search (e.g. try lr in [0.01, 0.1, 0.001]) and pick the value that gives the best validation loss or accuracy. In this project we relied on standard choices and the reference to keep the comparison clear and reproducible.

---

# 5. Results and Comparison

## 5.1 What We Measure
- **Training loss**: Cross-entropy + L2 term, averaged over batches per epoch. Lower is better.
- **Test accuracy**: Percentage of correct predictions on the held-out test set. Higher is better (we aim for >95%).

## 5.2 What the Plots Show
- **Learning curves (loss)**: Loss vs epoch for each optimizer. We see which optimizer decreases loss faster and to a lower value.
- **Learning curves (accuracy)**: Test accuracy vs epoch. We see which optimizer reaches high accuracy faster and what the final accuracy is.
- **Muon vs Adam**: Same type of curves for the bonus comparison; we can see if Muon converges similarly or differently from Adam.

## 5.3 Typical Findings
- **All optimizers** reach **high test accuracy** (around **97–98%**) and **low loss** by the end of training. So the task is solved well with any of them.
- **GD**: Converges reliably; can be a bit slower than adaptive methods.
- **GD with Momentum**: Usually converges **faster and smoother** than plain GD; similar or slightly better final accuracy and loss.
- **RMSProp and Adam**: Often converge **quickly** and **smoothly**; Adam is typically very stable. Both use adaptive step sizes per parameter.
- **Newton (our version)**: Can match or slightly exceed others in final accuracy; the diagonal approximation gives per-parameter scaling.
- **Muon**: Trains successfully; results are **comparable to Adam** on this small network. Muon is designed to shine more on larger models.

## 5.4 Takeaway Message
- **Optimizers matter** for speed and stability, but on this task **all of them work** and reach high accuracy.
- **Momentum** (GD with Momentum) and **adaptive methods** (RMSProp, Adam) generally help compared to plain GD.
- **Choosing hyperparameters**: We used standard defaults and the Muon reference; 

---

# 6. Key Concepts (For Q&A)

## 6.1 Gradient and Direction
- **Gradient** = direction of steepest **increase** of the loss (uphill).
- We **minimize** loss, so we move in the **opposite** direction: **param -= lr × gradient**. So we always step “downhill.”

## 6.2 GD vs GD with Momentum
- **GD**: Uses only the **current** gradient. Each step can change direction a lot.
- **GD with Momentum**: Uses a **velocity** (average of past gradients). So it tends to **keep moving in the same direction** (e.g. north) until gradients change. Same single learning rate for all parameters; the only extra is the momentum term.

## 6.3 L2 Regularization
- We add **(λ/2m)×(sum of all W²)** to the loss. In the gradient we add **(λ/m)×W** to the weight gradient. So weights are pulled toward zero; this reduces overfitting.

## 6.4 Dropout
- During **training**: Randomly set some hidden outputs to zero (e.g. 20%) and scale the rest. During **test**: Use all neurons. The same dropout mask is used in the backward pass so gradients flow only through the same neurons that were active in the forward pass.

## 6.5 Why Multiple Optimizers?
- To **compare** how different update rules (plain step, momentum, adaptive, second-order style, Muon) affect **convergence speed** and **final accuracy/loss**. Same model, same data, same regularization — only the optimizer changes.

---

