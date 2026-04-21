"""
utils.py — Loss functions, metrics, visualisation, and evaluation helpers.
"""

import os
import math
import logging
from typing import List, Tuple

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sparsity loss
# ---------------------------------------------------------------------------

def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    L1 penalty on all gate values across every PrunableLinear layer.

    L1 norm is sum of |g_i|.  Since sigmoid outputs are always ≥ 0,
    |g_i| == g_i, so the sum of gate values equals the L1 norm.
    The gradient of sum(g_i) w.r.t. gate_scores_i is sigmoid'(s_i) > 0,
    which constantly pushes each score downward — driving gates to 0.
    """
    total = torch.tensor(0.0, requires_grad=True)
    for module in model.modules():
        if hasattr(module, "get_gates"):
            total = total + module.get_gates().sum()
    return total


# ---------------------------------------------------------------------------
# Sparsity evaluation (no grad)
# ---------------------------------------------------------------------------

def calculate_sparsity(model: nn.Module, threshold: float = 1e-2) -> float:
    """Global percentage of pruned weights (gate < threshold)."""
    total = pruned = 0
    for module in model.modules():
        if hasattr(module, "get_gates"):
            g = module.get_gates().detach()
            total  += g.numel()
            pruned += (g < threshold).sum().item()
    return 100.0 * pruned / total if total else 0.0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    return_preds: bool = False,
) -> Tuple:
    """Return (accuracy_pct, [all_preds, all_labels] if return_preds)."""
    model.eval()
    correct = total = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
            if return_preds:
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(y.cpu().tolist())

    acc = 100.0 * correct / total
    if return_preds:
        return acc, all_preds, all_labels
    return acc, None, None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def plot_gate_distribution(model: nn.Module, path: str, title: str = "") -> None:
    """
    Histogram of all gate values + per-layer means.

    A successful result shows a strong spike near 0 (pruned weights)
    and a secondary cluster near 1 (retained weights).
    """
    gates_all = model.all_gates().numpy()

    # per-layer means
    layers = model.prunable_layers()
    layer_means = [m.get_gates().detach().cpu().mean().item() for m in layers]
    layer_names = [f"FC{i+1}" for i in range(len(layers))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title or "Gate Value Analysis", fontsize=13, fontweight="bold")

    # ── Left: global histogram ────────────────────────────────────────────
    ax = axes[0]
    ax.hist(gates_all, bins=80, color="steelblue", edgecolor="white", linewidth=0.3)
    ax.axvline(x=0.01, color="crimson", linestyle="--", linewidth=1.2,
               label="Prune threshold (0.01)")
    pct_pruned = (gates_all < 0.01).mean() * 100
    ax.set_title(f"Gate Distribution  ({pct_pruned:.1f}% pruned)")
    ax.set_xlabel("Gate Value")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    # ── Right: per-layer mean gate ────────────────────────────────────────
    ax = axes[1]
    bars = ax.bar(layer_names, layer_means, color="coral", edgecolor="white")
    ax.set_ylim(0, 1.05)
    ax.set_title("Mean Gate per Layer")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Gate Value")
    for bar, val in zip(bars, layer_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    logger.info("Gate distribution saved → %s", path)


def plot_training_curves(
    history: dict,
    lam: float,
    path: str,
) -> None:
    """
    Plot train/val loss and accuracy across epochs for a single lambda run.
    history keys: train_loss, val_loss, train_acc, val_acc (lists of floats)
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Curves  (λ = {lam})", fontsize=13, fontweight="bold")

    for ax, (y1_key, y2_key, ylabel) in zip(
        axes,
        [("train_loss", "val_loss", "Loss"),
         ("train_acc",  "val_acc",  "Accuracy (%)")],
    ):
        ax.plot(epochs, history[y1_key], label="Train", color="steelblue")
        ax.plot(epochs, history[y2_key], label="Val",   color="coral", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()


def plot_sparsity_vs_accuracy(results: List[dict], path: str) -> None:
    """
    Scatter/line plot of accuracy vs sparsity for different lambda values.
    results: list of dicts with keys lambda, accuracy, sparsity
    """
    lams       = [r["lambda"]   for r in results]
    accs       = [r["accuracy"] for r in results]
    sparsities = [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    color1 = "steelblue"
    color2 = "coral"

    ax1.set_xlabel("Lambda (log scale)")
    ax1.set_ylabel("Test Accuracy (%)", color=color1)
    ax1.semilogx(lams, accs, "o-", color=color1, label="Accuracy")
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Sparsity (%)", color=color2)
    ax2.semilogx(lams, sparsities, "s--", color=color2, label="Sparsity")
    ax2.tick_params(axis="y", labelcolor=color2)

    # combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")

    ax1.set_title("Accuracy vs Sparsity Trade-off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(preds: List[int], labels: List[int], path: str) -> None:
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=CIFAR10_CLASSES)
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45)
    ax.set_title("Confusion Matrix (best model)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
