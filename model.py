"""
model.py — Self-pruning CNN for CIFAR-10.

Architecture improvements over baseline:
  - Deeper CNN backbone (3 conv blocks with BatchNorm + Dropout).
  - Adaptive average pooling so the FC head is resolution-agnostic.
  - Three prunable FC layers instead of two, giving the sparsity loss
    more to work with.
  - Optional structured-pruning head for a second experimental track.
"""

import torch
import torch.nn as nn
from layers import PrunableLinear, PrunableLinearStructured


# ---------------------------------------------------------------------------
# CNN backbone
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv → BN → ReLU → (optional MaxPool)."""

    def __init__(self, in_c: int, out_c: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ---------------------------------------------------------------------------
# Self-pruning model
# ---------------------------------------------------------------------------

class SelfPruningNet(nn.Module):
    """
    CNN backbone with a prunable fully-connected classifier head.

    The conv layers are standard (unpruned) to ensure the feature extractor
    stays strong.  All pruning happens in the FC head, which is the target
    of the sparsity regularizer.

    Args:
        num_classes    (int): Number of output classes (10 for CIFAR-10).
        hidden_dim     (int): Width of the hidden FC layers.
        dropout        (float): Dropout rate applied before each PrunableLinear.
        structured     (bool): If True, use neuron-level (structured) pruning
                               in the classifier.
        init_gate_bias (float): Gate initialisation bias (see PrunableLinear).
    """

    def __init__(
        self,
        num_classes: int = 10,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        structured: bool = False,
        init_gate_bias: float = 2.0,
    ):
        super().__init__()
        self.structured = structured
        Linear = PrunableLinearStructured if structured else PrunableLinear

        # ── Feature extraction ────────────────────────────────────────────
        self.features = nn.Sequential(
            ConvBlock(3,   64,  pool=True),   # 32 → 16
            ConvBlock(64,  128, pool=True),   # 16 →  8
            ConvBlock(128, 256, pool=True),   #  8 →  4
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))   # → 256 * 4 = 1024

        # ── Prunable classifier ───────────────────────────────────────────
        feat_dim = 256 * 2 * 2  # 1024

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            Linear(feat_dim,   hidden_dim, init_gate_bias=init_gate_bias),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            Linear(hidden_dim, hidden_dim // 2, init_gate_bias=init_gate_bias),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            Linear(hidden_dim // 2, num_classes, init_gate_bias=init_gate_bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def prunable_layers(self):
        """Yield all PrunableLinear (or structured) modules."""
        LayerCls = PrunableLinearStructured if self.structured else PrunableLinear
        return [m for m in self.modules() if isinstance(m, LayerCls)]

    def all_gates(self) -> torch.Tensor:
        """Concatenate all gate values into a 1-D tensor (for histograms)."""
        return torch.cat([m.get_gates().detach().cpu().flatten()
                          for m in self.prunable_layers()])

    def sparsity_summary(self, threshold: float = 1e-2) -> dict:
        """Global sparsity across all prunable layers."""
        total = pruned = 0
        for m in self.prunable_layers():
            stats = m.get_stats(threshold)
            key = "total_neurons" if self.structured else "total_weights"
            total  += stats[key]
            pruned += stats["pruned_neurons" if self.structured else "pruned"]
        return {
            "total": total,
            "pruned": pruned,
            "sparsity_pct": 100.0 * pruned / total if total else 0.0,
        }

    def parameter_count(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
