"""
layers.py — Custom prunable layer implementations.

Key improvements over baseline:
  - Gate scores initialized with a positive bias so gates start near 1.0
    (the network begins "fully connected" and prunes toward sparsity).
  - Hard-gate mode: gates can be binarized at inference without re-training.
  - Row-wise (neuron-level) gate variant for structured sparsity.
  - get_stats() helper exposes per-layer diagnostics without extra boilerplate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear with a learnable gate on every weight.

    Forward pass:
        gates      = sigmoid(gate_scores)          # shape: (out, in)
        eff_weight = weight * gates                # element-wise mask
        out        = eff_weight @ x.T + bias

    Gradients flow through both `weight` and `gate_scores` automatically
    because sigmoid and element-wise multiply are both differentiable.

    Args:
        in_features  (int):  Input dimensionality.
        out_features (int):  Output dimensionality.
        bias         (bool): Whether to include a bias term.
        init_gate_bias (float): Added to gate_scores at init so sigmoid output
                                starts near this value.  Default 2.0 → ~0.88.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init_gate_bias: float = 2.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # --- standard weight / bias, Kaiming init for ReLU networks ---
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # --- gate scores: same shape as weight ---
        # Positive init_gate_bias → sigmoid ≈ 0.88, so all connections
        # are "on" at the start and the optimizer has to push them to 0.
        self.gate_scores = nn.Parameter(
            torch.randn(out_features, in_features) + init_gate_bias
        )

    # ------------------------------------------------------------------
    # Gate helpers
    # ------------------------------------------------------------------

    def get_gates(self) -> torch.Tensor:
        """Return gates in [0, 1] (differentiable)."""
        return torch.sigmoid(self.gate_scores)

    def get_hard_gates(self, threshold: float = 1e-2) -> torch.Tensor:
        """Return binary gates for inference (non-differentiable)."""
        return (self.get_gates() >= threshold).float()

    def get_stats(self, threshold: float = 1e-2) -> dict:
        """Per-layer sparsity statistics (detached, no grad)."""
        with torch.no_grad():
            g = self.get_gates()
            n_total = g.numel()
            n_pruned = (g < threshold).sum().item()
        return {
            "total_weights": n_total,
            "pruned": n_pruned,
            "sparsity_pct": 100.0 * n_pruned / n_total,
            "mean_gate": g.mean().item(),
            "min_gate": g.min().item(),
            "max_gate": g.max().item(),
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates()                   # (out, in)
        pruned_weight = self.weight * gates         # element-wise product
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


class PrunableLinearStructured(nn.Module):
    """
    Neuron-level (row-wise / structured) pruning variant.

    Instead of one gate per weight, there is one gate per output neuron.
    When a neuron's gate → 0, the *entire row* of weights is zeroed out,
    which means the neuron can be physically removed for inference speed-up.

    This is coarser than element-wise pruning but produces a network whose
    actual FLOP count drops after pruning, not just its parameter count.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init_gate_bias: float = 2.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # One gate per output neuron (row), broadcast across columns
        self.gate_scores = nn.Parameter(
            torch.randn(out_features) + init_gate_bias
        )

    def get_gates(self) -> torch.Tensor:
        """Shape: (out_features,) — broadcast over input dimension."""
        return torch.sigmoid(self.gate_scores)

    def get_stats(self, threshold: float = 1e-2) -> dict:
        with torch.no_grad():
            g = self.get_gates()
            n_total = g.numel()
            n_pruned = (g < threshold).sum().item()
        return {
            "total_neurons": n_total,
            "pruned_neurons": n_pruned,
            "sparsity_pct": 100.0 * n_pruned / n_total,
            "mean_gate": g.mean().item(),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.get_gates().unsqueeze(1)       # (out, 1)
        pruned_weight = self.weight * gates          # broadcast → (out, in)
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, structured=True"
