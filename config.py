"""
config.py — Centralised hyperparameter configuration.

All training knobs live here so the train.py script is easy to read
and reproduce by just changing this file (or passing a JSON override).
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainConfig:
    # ── Dataset ───────────────────────────────────────────────────────────
    data_root:       str   = "./data"
    num_workers:     int   = 2
    batch_size:      int   = 128
    val_split:       float = 0.1   # fraction of train set used for validation

    # ── Architecture ─────────────────────────────────────────────────────
    num_classes:     int   = 10
    hidden_dim:      int   = 512
    dropout:         float = 0.3
    structured:      bool  = False  # True → neuron-level (structured) pruning
    init_gate_bias:  float = 2.0    # sigmoid(2) ≈ 0.88 → gates start "open"

    # ── Optimiser ─────────────────────────────────────────────────────────
    lr:              float = 1e-3
    weight_decay:    float = 1e-4
    epochs:          int   = 30
    warmup_epochs:   int   = 5     # train CE-only before adding sparsity loss

    # ── LR scheduler ──────────────────────────────────────────────────────
    # CosineAnnealingLR from warmup_epochs to epochs
    lr_min:          float = 1e-5

    # ── Sparsity ──────────────────────────────────────────────────────────
    lambdas:         List[float] = field(
        default_factory=lambda: [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
    )
    prune_threshold: float = 1e-2

    # ── Output ────────────────────────────────────────────────────────────
    output_dir:      str   = "./outputs"
    best_lambda:     float = 1e-4   # which run to save full artefacts for

    # ── Reproducibility ───────────────────────────────────────────────────
    seed:            int   = 42
