"""ManiGate-KV: Manifold-Calibrated Intra-Layer Gating for Latent KV Memory."""

from .schemas import (
    BlockTrustReport,
    GatingConfig,
    KVBlock,
    LayerManifoldStats,
    ManifoldProfile,
)
from .manifold import ManifoldCalibrator
from .dynamics import DynamicsCalibrator
from .gating import ManiGateController, compute_lse_gated_attention, layer_support
from .scoring import ManiGateBackend, aggregate_reports

__all__ = [
    "BlockTrustReport",
    "DynamicsCalibrator",
    "GatingConfig",
    "KVBlock",
    "LayerManifoldStats",
    "ManiGateBackend",
    "ManiGateController",
    "ManifoldCalibrator",
    "ManifoldProfile",
    "aggregate_reports",
    "compute_lse_gated_attention",
    "layer_support",
]
