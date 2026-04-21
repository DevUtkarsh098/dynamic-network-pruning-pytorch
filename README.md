# Self-Pruning Neural Network
**Tredence AI Engineer Case Study — Optimised Implementation**

A neural network that **learns to prune itself during training** using learnable
sigmoid gates on every weight, regularised by an L1 sparsity penalty.

---

## Project Structure

```
self_pruning_nn/
├── config.py          # All hyperparameters in one place
├── layers.py          # PrunableLinear + PrunableLinearStructured
├── model.py           # SelfPruningNet (CNN backbone + prunable FC head)
├── utils.py           # Loss, metrics, all plots
├── train.py           # Full training + evaluation pipeline
├── report.md          # Written analysis and results table
├── requirements.txt
└── outputs/           # Auto-created: plots, CSVs, model checkpoint
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run training (downloads CIFAR-10 automatically)
python train.py
```

Outputs are written to `./outputs/`:
- `results.csv` — accuracy and sparsity for every λ
- `gate_distribution_best.png` — gate histogram for the best run
- `confusion_matrix_best.png` — per-class confusion matrix
- `sparsity_vs_accuracy.png` — λ trade-off plot
- `curves_lam*.png` — train/val loss & accuracy per λ
- `best_model.pth` — saved weights

---

## Key Improvements Over Baseline

| Feature | Baseline | This Implementation |
|---------|----------|---------------------|
| Architecture | 2-layer FC (no conv pruning) | 3-block CNN + 3-layer prunable FC |
| Gate init | Random (near 0.5) | Positive bias → starts near 0.88 |
| Training | Fixed LR, no warmup | AdamW + cosine LR + 5-epoch CE warmup |
| Data aug | None | Crop, flip, colour jitter |
| Validation | None | 10 % split tracked every epoch |
| λ values tested | 3 | 5 |
| Plots | 1 histogram | Gate dist + confusion matrix + curves + trade-off |
| Structured pruning | No | Optional (`structured=True` in config) |
| Label smoothing | No | Yes (0.1) |
| Gradient clipping | No | Yes (max norm 5.0) |

---

## How It Works

Each `PrunableLinear` layer holds two parameter tensors of the same shape:

```
weight       — the actual learned weights (as in nn.Linear)
gate_scores  — one learnable scalar per weight
```

**Forward pass:**
```
gates         = sigmoid(gate_scores)       # ∈ (0, 1)
pruned_weight = weight × gates             # element-wise
output        = pruned_weight @ x.T + bias
```

**Loss:**
```
L_total = CrossEntropy(output, label) + λ × Σ gates
```

The L1 penalty on gates creates a constant gradient pushing every gate score
downward.  Gates for unimportant weights collapse to 0; gates for critical
weights are kept open by the CE loss gradient.  After training, any gate below
0.01 is considered pruned.

---

## Configuring a Run

Edit `config.py` to change any hyperparameter:

```python
cfg = TrainConfig(
    epochs       = 30,
    lambdas      = [1e-5, 1e-4, 1e-3],
    hidden_dim   = 512,
    structured   = False,   # True → neuron-level pruning
)
```

---

## Structured Pruning (Bonus)

Set `structured = True` in `config.py` to use `PrunableLinearStructured`,
which puts **one gate per output neuron** instead of one per weight.  This
gives coarser sparsity but produces real FLOP savings — neurons whose gate
collapses to 0 can be physically removed at inference time.
