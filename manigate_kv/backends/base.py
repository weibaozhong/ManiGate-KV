"""Abstract shared backend contract for CPU unit/E2E prototyping and GPU production runs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..gating import ManiGateController
from ..schemas import BlockTrustReport, KVBlock, ManifoldProfile


class KVMemoryBackend(ABC):
    """Unified interface implemented by both `ToyGQABackend` (CPU) and `HFGPUBackend` (GPU)."""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        ...

    @property
    @abstractmethod
    def num_q_heads(self) -> int:
        ...

    @property
    @abstractmethod
    def num_kv_heads(self) -> int:
        ...

    @property
    @abstractmethod
    def head_dim(self) -> int:
        ...

    @property
    @abstractmethod
    def device(self) -> torch.device:
        ...

    @abstractmethod
    def tokenize_answer_first_token(self, answer_text: str) -> int:
        """Return canonical first token ID for exact next-token logit evaluation."""
        ...

    @abstractmethod
    def decode_token(self, token_id: int) -> str:
        ...

    @abstractmethod
    def encode_memory_block(
        self,
        text: str,
        block_id: str,
        source_tag: str = "external",
    ) -> KVBlock:
        """Run frozen forward pass on `text` and return a post-RoPE `KVBlock`."""
        ...

    @abstractmethod
    def recover_pre_rope_keys(self, block: KVBlock) -> Dict[int, torch.Tensor]:
        """Recover exact pre-RoPE keys for every layer in `block`."""
        ...

    @abstractmethod
    def forward_next_token_logits(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        mode: str = "unprotected",
        controller: Optional[ManiGateController] = None,
        reports: Optional[Sequence[BlockTrustReport]] = None,
        differentiable: bool = False,
        conflict_block_threshold: float = 0.25,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run single-pass forward returning `(next_token_logits [1, V], diagnostics)`."""
        ...

    @abstractmethod
    def generate_answer(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        max_new_tokens: int = 12,
        mode: str = "unprotected",
        controller: Optional[ManiGateController] = None,
        reports: Optional[Sequence[BlockTrustReport]] = None,
        conflict_block_threshold: float = 0.25,
        seed: int = 0,
    ) -> Tuple[str, Dict[str, float]]:
        """Greedy-decode answer text under the chosen KV arbitration mode."""
        ...

    @abstractmethod
    def plaintext_rag_logits(self, context_text: str, query_text: str) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Full plaintext re-prefill gold reference returning `(logits, timing_stats)`."""
        ...

    @abstractmethod
    def calibrate_profile(
        self,
        clean_texts: Sequence[str],
        val_clean_texts: Sequence[str],
        target_layers: Optional[Sequence[int]] = None,
        target_fpr: float = 0.05,
        rank_ratio: float = 0.25,
        retrieval_head_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        top_k_heads: int = 8,
    ) -> ManifoldProfile:
        """Fit zero-attack ManifoldProfile + sparse retrieval head map."""
        ...
