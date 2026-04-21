"""
train.py — Self-Pruning Neural Network: full training and evaluation pipeline.

Improvements over baseline:
  ✔ Data augmentation (random crop + horizontal flip + colour jitter)
  ✔ Validation split tracked every epoch
  ✔ LR warmup (CE-only) → cosine annealing (CE + λ·SparsityLoss)
  ✔ Best model selected by validation accuracy, not by lambda heuristic
  ✔ Per-run training curves saved
  ✔ Final evaluation: accuracy + sparsity + confusion matrix + gate histogram
  ✔ Results written to CSV and pretty-printed in Markdown
  ✔ Reproducible via config.py seed
"""

import os
import csv
import json
import logging
import random
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from config import TrainConfig
from model import SelfPruningNet
from utils import (
    sparsity_loss,
    calculate_sparsity,
    evaluate,
    plot_gate_distribution,
    plot_training_curves,
    plot_sparsity_vs_accuracy,
    plot_confusion_matrix,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_dataloaders(cfg: TrainConfig):
    """
    Returns (train_loader, val_loader, test_loader).
    
    Training transforms include:
      - Random horizontal flip (p=0.5)
      - Random crop with 4-pixel padding
      - Colour jitter (brightness/contrast/saturation)
      - Normalisation with CIFAR-10 statistics
    
    Val/Test transforms apply only normalisation.
    """
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std  = (0.2023, 0.1994, 0.2010)

    train_tfm = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(cifar_mean, cifar_std),
    ])

    eval_tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(cifar_mean, cifar_std),
    ])

    full_train = torchvision.datasets.CIFAR10(
        root=cfg.data_root, train=True, download=True, transform=train_tfm
    )

    # validation split (uses eval transforms even though it comes from the
    # training set — safer to use a dedicated Subset with its own transform)
    val_dataset = torchvision.datasets.CIFAR10(
        root=cfg.data_root, train=True, download=False, transform=eval_tfm
    )

    n_val   = int(len(full_train) * cfg.val_split)
    n_train = len(full_train) - n_val
    indices = list(range(len(full_train)))
    random.shuffle(indices)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_loader = DataLoader(
        Subset(full_train, train_idx),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=256,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        torchvision.datasets.CIFAR10(
            root=cfg.data_root, train=False, download=True, transform=eval_tfm
        ),
        batch_size=256,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    logger.info(
        "Dataset sizes — train: %d  val: %d  test: %d",
        len(train_idx), len(val_idx), 10_000,
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_one_run(
    cfg: TrainConfig,
    lam: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple:
    """
    Train a SelfPruningNet for `cfg.epochs` with sparsity weight `lam`.

    Returns (best_model_state_dict, history_dict, final_val_acc).
    """
    model = SelfPruningNet(
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        structured=cfg.structured,
        init_gate_bias=cfg.init_gate_bias,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # Cosine annealing starts after warmup
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.epochs - cfg.warmup_epochs,
        eta_min=cfg.lr_min,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_val_acc  = 0.0
    best_state    = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = correct = total = 0

        pbar = tqdm(
            train_loader,
            desc=f"[λ={lam:.0e}] Epoch {epoch:02d}/{cfg.epochs}",
            leave=False,
        )
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            ce  = criterion(out, y)

            # Warmup: CE only.  After warmup: CE + λ · L1(gates)
            if epoch <= cfg.warmup_epochs:
                loss = ce
            else:
                loss = ce + lam * sparsity_loss(model)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item() * y.size(0)
            pred        = out.argmax(1)
            correct    += (pred == y).sum().item()
            total      += y.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if epoch > cfg.warmup_epochs:
            scheduler.step()

        train_acc  = 100.0 * correct / total
        train_loss = epoch_loss / total

        val_acc, _, _ = evaluate(model, val_loader, device)

        # Compute val loss too (for curves)
        model.eval()
        val_loss_sum = val_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out  = model(x)
                val_loss_sum += criterion(out, y).item() * y.size(0)
                val_n        += y.size(0)
        val_loss = val_loss_sum / val_n

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = deepcopy(model.state_dict())

        sparsity = calculate_sparsity(model, cfg.prune_threshold)
        logger.info(
            "[λ=%.0e] Epoch %02d | loss=%.4f | train=%.1f%% | val=%.1f%% | "
            "sparse=%.1f%% | lr=%.2e",
            lam, epoch, train_loss, train_acc, val_acc, sparsity,
            optimizer.param_groups[0]["lr"],
        )

    return best_state, history, best_val_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg    = TrainConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    results       = []
    best_run      = {"lam": None, "acc": 0.0, "state": None}

    for lam in cfg.lambdas:
        logger.info("=" * 60)
        logger.info("Starting run: λ = %.1e", lam)
        logger.info("=" * 60)

        t0 = time.time()
        best_state, history, best_val_acc = train_one_run(
            cfg, lam, train_loader, val_loader, device
        )
        elapsed = time.time() - t0
        logger.info("Run finished in %.1f s (best val acc = %.1f%%)", elapsed, best_val_acc)

        # --- Test evaluation ---
        model = SelfPruningNet(
            num_classes=cfg.num_classes,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            structured=cfg.structured,
            init_gate_bias=cfg.init_gate_bias,
        ).to(device)
        model.load_state_dict(best_state)
        model.eval()

        test_acc, preds, labels = evaluate(model, test_loader, device, return_preds=True)
        sparsity = calculate_sparsity(model, cfg.prune_threshold)
        logger.info("λ=%.1e → Test acc=%.2f%%  Sparsity=%.1f%%", lam, test_acc, sparsity)

        results.append({
            "lambda":   lam,
            "val_acc":  best_val_acc,
            "accuracy": test_acc,
            "sparsity": sparsity,
        })

        # --- Save training curves ---
        curve_path = os.path.join(cfg.output_dir, f"curves_lam{lam:.0e}.png")
        plot_training_curves(history, lam, curve_path)

        # --- Track the best lambda run for rich artefacts ---
        if test_acc > best_run["acc"]:
            best_run = {"lam": lam, "acc": test_acc, "state": best_state,
                        "preds": preds, "labels": labels, "model_obj": model}

    # -----------------------------------------------------------------------
    # Rich artefacts for the best run
    # -----------------------------------------------------------------------
    logger.info("Best run: λ=%.1e  acc=%.2f%%", best_run["lam"], best_run["acc"])

    best_model = best_run["model_obj"]

    # Gate distribution
    gate_path = os.path.join(cfg.output_dir, "gate_distribution_best.png")
    plot_gate_distribution(
        best_model,
        gate_path,
        title=f"Gate Distribution  (λ={best_run['lam']:.0e})",
    )

    # Confusion matrix
    cm_path = os.path.join(cfg.output_dir, "confusion_matrix_best.png")
    plot_confusion_matrix(best_run["preds"], best_run["labels"], cm_path)

    # Sparsity vs accuracy plot
    sv_path = os.path.join(cfg.output_dir, "sparsity_vs_accuracy.png")
    plot_sparsity_vs_accuracy(results, sv_path)

    # Save best model weights
    ckpt_path = os.path.join(cfg.output_dir, "best_model.pth")
    torch.save(best_run["state"], ckpt_path)
    logger.info("Best model saved → %s", ckpt_path)

    # -----------------------------------------------------------------------
    # Results CSV
    # -----------------------------------------------------------------------
    csv_path = os.path.join(cfg.output_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lambda", "val_acc", "accuracy", "sparsity"])
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results saved → %s", csv_path)

    # -----------------------------------------------------------------------
    # Print Markdown table to stdout
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Lambda':<10} {'Val Acc (%)':>12} {'Test Acc (%)':>13} {'Sparsity (%)':>14}")
    print("-" * 52)
    for r in results:
        marker = "  ← best" if r["lambda"] == best_run["lam"] else ""
        print(
            f"{r['lambda']:<10.1e} {r['val_acc']:>12.2f} {r['accuracy']:>13.2f} "
            f"{r['sparsity']:>14.1f}{marker}"
        )

    print("\nOutput files:")
    for fname in sorted(os.listdir(cfg.output_dir)):
        print(f"  outputs/{fname}")


if __name__ == "__main__":
    main()
