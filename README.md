# Binary Classification with MLP (NumPy & PyTorch)

> CSEN 342 · Deep Learning

Binary classification on a tabular dataset using a multi-layer perceptron, implemented **twice** — once from scratch in NumPy and once in PyTorch — so the two implementations can be directly compared.

---

## Task

Predict a binary label from 8 numerical input features. The dataset is class-imbalanced, so weighted loss and Matthews Correlation Coefficient (MCC) are used instead of raw accuracy.

---

## Repository Structure

```
├── PR1-1_1.ipynb      # Part 1 — NumPy MLP (manual forward/backward pass)
├── PR1-2_1.ipynb      # Part 2 — PyTorch MLP
├── train.dat          # Training data (CSV, first column = label)
├── test.dat           # Test data (unlabeled)
└── test.txt           # Predicted labels for the test set
```

> **Note:** `train.dat` and `test.dat` are not tracked in this repo due to file size. Place them in the project root before running.

---

## Model Architecture

Both notebooks share the same architecture:

| Layer | Details |
|---|---|
| Input | 8 features (z-score normalized) |
| Hidden | 32 neurons, tanh activation |
| Output | 1 neuron, sigmoid activation |

---

## Key Design Choices

**Class imbalance** — The training set is skewed toward the negative class. A positive-class weight (`pos_weight = count_negative / count_positive`) is computed and applied to a weighted Binary Cross-Entropy loss.

**Early stopping** — Training runs for up to 2,000 epochs. A cosine similarity check on the recent validation MCC trend detects plateaus; training halts when patience (30 epochs) is exhausted.

**Evaluation metric** — MCC is used over accuracy or F1 because it produces a reliable score even when classes are heavily imbalanced.

---

## Part 1 — NumPy (PR1-1_1.ipynb)

The network is built entirely from scratch:
- `forward()` — matrix multiplications + activations by hand
- `backward()` — manual chain rule, gradients computed explicitly
- SGD-style weight updates with a fixed learning rate of `1e-3`

This part is purely educational — no autograd, no optimizers.

---

## Part 2 — PyTorch (PR1-2_1.ipynb)

The same architecture re-implemented using `torch.nn`:

- `nn.Sequential` with `nn.Linear` + `nn.Tanh` + `nn.Linear`
- `BCEWithLogitsLoss` with `pos_weight` tensor
- `Adam` optimizer (`lr=1e-3`)
- GPU support via `.to(device)` (falls back to CPU automatically)

---

## Setup

```bash
pip install numpy torch matplotlib
```

Then open either notebook and run all cells top to bottom. Both notebooks expect `train.dat` and `test.dat` in the working directory.

---

## Results

Both implementations are evaluated on a held-out 20% validation split. The best model checkpoint (by validation MCC) is restored before generating test predictions, which are written to `test.txt`.

Training curves (loss and validation MCC vs. epoch) are plotted at the end of each notebook.
