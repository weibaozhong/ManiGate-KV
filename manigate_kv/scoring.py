"""Multi-view median and participation-ratio adaptive scoring backend for ManiGate-KV."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from .backends.hf_gpu import HFGPUBackend


def aggregate_reports(reports, adaptive: bool = True):
    """Aggregate multi-view trust reports while preserving global and head signals."""
    def head(r):
        if not adaptive:
            return r.head_subspace_z
        reliability = 0.5 + 0.5 * max(0.0, min(1.0, r.head_support))
        return r.subspace_z + reliability * max(0.0, r.head_subspace_z - r.subspace_z)

    return replace(
        reports[0],
        subspace_z=median(r.subspace_z for r in reports),
        head_subspace_z=median(map(head, reports)),
        head_support=median(r.head_support for r in reports),
        wall_ms=sum(r.wall_ms for r in reports),
    )


class ManiGateBackend(HFGPUBackend):
    """Production HuggingFace GPU backend with multi-view median and adaptive head scoring."""

    adaptive: bool = True
    repeat: bool = True

    def _fast_assess_block(self, block, controller, salt_seed, max_tokens: int = 128):
        # Evaluate 3 reproducible token views for long blocks across calibration and test equally.
        count = 3 if self.repeat and block.seq_len > max_tokens + 1 else 1
        assess = super()._fast_assess_block
        samples = [
            assess(block, controller, salt_seed + 104729 * i, max_tokens)
            for i in range(count)
        ]
        report = aggregate_reports(samples, self.adaptive)
        return controller.rescore_report(report)
