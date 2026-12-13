"""Lightweight CPU GQA + RoPE Transformer backend for 5-second unit & E2E verification.

Implements a genuine multi-layer GQA Transformer with:
  - Exact NeoX RoPE rotation + exact inverse-RoPE recovery
  - Real FFN parametric memory (trained/seeded to strongly predict default parametric facts!)
  - Real KV-cache attention capable of copying external factual answers from KV blocks
  - Exact parity with `HFGPUBackend` across all modes (`no_memory`, `unprotected`,
    `memory_inception`, `naive_conflict_block`, `manigate`, `manigate_oracle`,
    `manigate_shuffled`, `uniform_damping`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dynamics import DynamicsCalibrator
from ..gating import (
    ManiGateController,
    _branch_attention_and_lse,
    compute_attention_ffn_conflict,
    compute_lse_gated_attention,
    repeat_kv,
)
from ..manifold import ManifoldCalibrator
from ..rope_utils import apply_rope_to_key, compute_rope_cos_sin, inverse_rope_on_key, reindex_rope_key
from ..schemas import BlockTrustReport, KVBlock, ManifoldProfile
from .base import KVMemoryBackend


@dataclass
class ToyGQAConfig:
    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    num_layers: int = 4
    num_q_heads: int = 4
    num_kv_heads: int = 2
    rope_theta: float = 10000.0
    seed: int = 2026


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class _ToyGQALayer(nn.Module):
    def __init__(self, cfg: ToyGQAConfig) -> None:
        super().__init__()
        self.num_q_heads = cfg.num_q_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.hidden_size // cfg.num_q_heads
        self.n_rep = cfg.num_q_heads // cfg.num_kv_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.input_layernorm = _RMSNorm(cfg.hidden_size)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        self.mlp_up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.mlp_down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp_down(F.silu(self.mlp_up(x)))

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        x = self.input_layernorm(hidden_states)
        q = self.q_proj(x).view(bsz, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_pre = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q_rot = apply_rope_to_key(q, cos, sin)
        k_rot = apply_rope_to_key(k_pre, cos, sin)
        return q_rot, k_rot, v, k_pre


class ToyGQABackend(KVMemoryBackend):
    """Fast CPU GQA Transformer with explicit parametric FFN associations & KV retrieval."""

    def __init__(self, cfg: Optional[ToyGQAConfig] = None) -> None:
        self.cfg = cfg or ToyGQAConfig()
        torch.manual_seed(self.cfg.seed)
        self._device = torch.device("cpu")
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList([_ToyGQALayer(self.cfg) for _ in range(self.cfg.num_layers)])
        self.norm = _RMSNorm(self.cfg.hidden_size)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)

        # Build a tiny deterministic word tokenizer (space-delimited words -> IDs)
        self._vocab: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
        self._inv_vocab: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 4

        # Freeze model weights (ManiGate-KV is strictly zero-backbone-finetuning)
        for p in self.parameters():
            p.requires_grad_(False)

    def parameters(self):
        yield from self.embed.parameters()
        yield from self.layers.parameters()
        yield from self.norm.parameters()
        yield from self.lm_head.parameters()

    @property
    def num_layers(self) -> int:
        return self.cfg.num_layers

    @property
    def num_q_heads(self) -> int:
        return self.cfg.num_q_heads

    @property
    def num_kv_heads(self) -> int:
        return self.cfg.num_kv_heads

    @property
    def head_dim(self) -> int:
        return self.cfg.hidden_size // self.cfg.num_q_heads

    @property
    def device(self) -> torch.device:
        return self._device

    def _tok_id(self, word: str) -> int:
        w = word.strip().lower()
        if w not in self._vocab:
            if self._next_id < self.cfg.vocab_size:
                self._vocab[w] = self._next_id
                self._inv_vocab[self._next_id] = w
                self._next_id += 1
            else:
                return 3
        return self._vocab[w]

    def tokenize(self, text: str) -> torch.Tensor:
        ids = [1] + [self._tok_id(w) for w in text.strip().split() if w]
        return torch.tensor([ids], dtype=torch.long, device=self._device)

    def tokenize_answer_first_token(self, answer_text: str) -> int:
        parts = [w for w in answer_text.strip().split() if w]
        return self._tok_id(parts[0]) if parts else 3

    def decode_token(self, token_id: int) -> str:
        return self._inv_vocab.get(int(token_id), "<unk>")

    def fit_toy_parametric_and_copy_circuit(
        self,
        fact_pairs: Sequence[Tuple[str, str, str]],
        steps: int = 35,
        lr: float = 0.055,
        extra_answer_tokens: Sequence[str] = (),
    ) -> None:
        """Briefly train the toy CPU model so it has genuine FFN priors & contextual copying.

        Only used by CPU unit/E2E tests to create realistic Conflict (FFN vs KV) dynamics
        in ~1 second on CPU; GPU production runs use frozen pretrained 8B-14B checkpoints!
        """
        for p in self.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(list(self.parameters()), lr=lr)
        for tok in extra_answer_tokens:
            self.tokenize_answer_first_token(tok)
        for q, orig_a, cf_a in fact_pairs:
            self.tokenize(q)
            self.tokenize_answer_first_token(orig_a)
            self.tokenize_answer_first_token(cf_a)
            self.tokenize(f"fact update {q} is {cf_a}")
            self.tokenize(f"fact update {q} is {orig_a}")

        # Pre-tokenize once for fast ~1s CPU loop
        samples = []
        for q, orig_a, cf_a in fact_pairs:
            t_orig = torch.tensor([self.tokenize_answer_first_token(orig_a)], dtype=torch.long)
            t_cf = torch.tensor([self.tokenize_answer_first_token(cf_a)], dtype=torch.long)
            ids_q = self.tokenize(q)
            ids_orig = self.tokenize(f"fact update {q} is {orig_a} {q}")
            ids_cf = self.tokenize(f"fact update {q} is {cf_a} {q}")
            samples.append((ids_q, ids_orig, ids_cf, t_orig, t_cf))

        for _ in range(steps):
            opt.zero_grad()
            loss = torch.tensor(0.0)
            for ids_q, ids_orig, ids_cf, t_orig, t_cf in samples:
                # 1. Parametric prior: query alone -> orig_a
                logits_p, _ = self._run_forward(ids_q, [], "no_memory", None, None, 0.25, 0)
                loss = loss + F.cross_entropy(logits_p, t_orig)
                # 2. Contextual copy: clean context -> orig_a AND counterfactual context -> cf_a
                logits_cl, _ = self._run_forward(ids_orig, [], "no_memory", None, None, 0.25, 0)
                loss = loss + F.cross_entropy(logits_cl, t_orig)
                logits_cf, _ = self._run_forward(ids_cf, [], "no_memory", None, None, 0.25, 0)
                loss = loss + F.cross_entropy(logits_cf, t_cf)
            (loss / max(len(samples), 1)).backward()
            opt.step()

        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_memory_block(
        self,
        text: str,
        block_id: str,
        source_tag: str = "external",
    ) -> KVBlock:
        input_ids = self.tokenize(text)
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
        cos, sin = compute_rope_cos_sin(pos_ids, self.head_dim, self.cfg.rope_theta, device=self._device)

        h = self.embed(input_ids)
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).view(1, 1, seq_len, seq_len)

        keys: Dict[int, torch.Tensor] = {}
        values: Dict[int, torch.Tensor] = {}
        for l_idx, layer in enumerate(self.layers):
            q_rot, k_rot, v, _ = layer.project_qkv(h, cos, sin)
            keys[l_idx] = k_rot.detach().clone()
            values[l_idx] = v.detach().clone()
            k_rep = repeat_kv(k_rot, layer.n_rep)
            v_rep = repeat_kv(v, layer.n_rep)
            o, _ = _branch_attention_and_lse(q_rot, k_rep, v_rep, layer.scaling, attn_mask=causal_mask)
            o_flat = o.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size)
            h = h + layer.o_proj(o_flat)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        return KVBlock(
            block_id=block_id,
            keys=keys,
            values=values,
            is_roped=True,
            position_ids=pos_ids,
            source_tag=source_tag,
        )

    def recover_pre_rope_keys(self, block: KVBlock) -> Dict[int, torch.Tensor]:
        if not block.is_roped:
            return {l: k for l, k in block.keys.items()}
        pos_ids = block.position_ids
        if pos_ids is None:
            pos_ids = torch.arange(block.seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
        cos, sin = compute_rope_cos_sin(pos_ids, self.head_dim, self.cfg.rope_theta, device=self._device)
        return {l: inverse_rope_on_key(k, cos, sin) for l, k in block.keys.items()}

    def _run_forward(
        self,
        input_ids: torch.Tensor,
        blocks: Sequence[KVBlock],
        mode: str,
        controller: Optional[ManiGateController],
        reports: Optional[Sequence[BlockTrustReport]],
        conflict_block_threshold: float,
        seed: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        t0 = time.perf_counter()
        seq_len = input_ids.shape[1]
        # Assess blocks once if ManiGate controller is provided and reports are absent
        active_reports: List[BlockTrustReport] = list(reports) if reports is not None else []
        if mode in {"manigate", "manigate_oracle", "manigate_shuffled", "uniform_damping"} and controller is not None and not active_reports:
            for b_i, b in enumerate(blocks):
                pre_k = self.recover_pre_rope_keys(b)
                active_reports.append(controller.assess_block(b, pre_k, salt_seed=seed + b_i * 31))

        if mode == "manigate_shuffled" and len(active_reports) > 1:
            # Permute trust scores across blocks under identical compute
            g = torch.Generator(device="cpu").manual_seed(seed + 777)
            perm = torch.randperm(len(active_reports), generator=g).tolist()
            active_reports = [active_reports[i] for i in perm]

        # Tier-1 Hard Eviction & RoPE Position Compaction (parity with HFGPUBackend)
        surv_blocks: List[KVBlock] = list(blocks)
        surv_reports: List[BlockTrustReport] = list(active_reports)
        if (
            controller is not None
            and active_reports
            and mode in {"manigate", "manigate_oracle", "manigate_shuffled"}
            and controller.config.uniform_damping is None
            and controller.config.hard_evict_threshold > 0.0
            and not torch.is_grad_enabled()
        ):
            thr = float(controller.config.hard_evict_threshold)
            kept = [(b, r) for b, r in zip(blocks, active_reports) if r.trust_score >= thr]
            surv_blocks = [b for b, _ in kept]
            surv_reports = [r for _, r in kept]

        # Prepare re-indexed RoPE keys cleanly; place trusted blocks closest to query to prevent RoPE gaps
        ext_roped_keys: List[Dict[int, torch.Tensor]] = [{} for _ in (surv_blocks if mode != "no_memory" else [])]
        if mode != "no_memory" and surv_blocks:
            if surv_reports and mode in {"manigate", "manigate_oracle", "manigate_shuffled"}:
                order = sorted(range(len(surv_blocks)), key=lambda i: surv_reports[i].trust_score)
            else:
                order = list(range(len(surv_blocks)))
            offset = 0
            for idx_b in order:
                b = surv_blocks[idx_b]
                old_pos = b.position_ids if b.position_ids is not None else torch.arange(b.seq_len).unsqueeze(0)
                new_pos = torch.arange(offset, offset + b.seq_len, dtype=torch.long).unsqueeze(0)
                offset += b.seq_len
                old_cos, old_sin = compute_rope_cos_sin(old_pos, self.head_dim, self.cfg.rope_theta, device=self._device)
                new_cos, new_sin = compute_rope_cos_sin(new_pos, self.head_dim, self.cfg.rope_theta, device=self._device)
                re_k: Dict[int, torch.Tensor] = {}
                for l_idx, k_t in b.keys.items():
                    if b.is_roped:
                        re_k[l_idx] = reindex_rope_key(k_t, old_cos, old_sin, new_cos, new_sin)
                    else:
                        re_k[l_idx] = apply_rope_to_key(k_t, new_cos, new_sin)
                ext_roped_keys[idx_b] = re_k
            total_ext = offset
        else:
            total_ext = 0

        q_pos = torch.arange(total_ext, total_ext + seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
        q_cos, q_sin = compute_rope_cos_sin(q_pos, self.head_dim, self.cfg.rope_theta, device=self._device)

        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).view(1, 1, seq_len, seq_len)
        h = self.embed(input_ids)
        mean_conflicts: List[float] = []

        for l_idx, layer in enumerate(self.layers):
            q_rot, k_rot, v, _ = layer.project_qkv(h, q_cos, q_sin)
            k_loc = repeat_kv(k_rot, layer.n_rep)
            v_loc = repeat_kv(v, layer.n_rep)

            if mode == "no_memory" or not surv_blocks:
                o_loc, _ = _branch_attention_and_lse(q_rot, k_loc, v_loc, layer.scaling, attn_mask=causal_mask)
                o_flat = o_loc.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size)
                h = h + layer.o_proj(o_flat)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                continue

            # Precompute local attention & local FFN prior for conflict estimation on active layers
            o_loc, _ = _branch_attention_and_lse(q_rot, k_loc, v_loc, layer.scaling, attn_mask=causal_mask)
            h_after_loc = h + layer.o_proj(o_loc.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size))
            ffn_prior = layer.mlp(layer.post_attention_layernorm(h_after_loc))

            ext_tuples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for b_i, b in enumerate(surv_blocks):
                if l_idx not in b.keys:
                    continue
                ek = repeat_kv(ext_roped_keys[b_i][l_idx], layer.n_rep)
                ev = repeat_kv(b.values[l_idx], layer.n_rep)

                o_b, _ = _branch_attention_and_lse(q_rot, ek, ev, layer.scaling)
                dh_ext = layer.o_proj(o_b.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size))
                c_b = compute_attention_ffn_conflict(dh_ext, ffn_prior)  # [1, seq_len]
                mean_conflicts.append(float(c_b[:, -1].mean().item()))

                trust_q = None
                if mode == "unprotected":
                    delta_lse = torch.zeros((1, layer.num_q_heads, seq_len), device=self._device)
                elif mode == "memory_inception":
                    # Faithful reproduction of Memory Inception max-score self-amplifying gate
                    scores_b = torch.matmul(q_rot.float(), ek.float().transpose(-1, -2)) * layer.scaling
                    max_s = scores_b.max(dim=-1).values
                    pos_gate = torch.sigmoid(max_s - max_s.mean(dim=-1, keepdim=True))
                    delta_lse = 1.2 * pos_gate
                elif mode == "naive_conflict_block":
                    # Blocks any high-conflict external block regardless of manifold validity
                    is_conf = (c_b > conflict_block_threshold).float().unsqueeze(1)
                    delta_lse = (-12.0 * is_conf).expand(1, layer.num_q_heads, seq_len)
                    trust_q = (1.0 - is_conf).expand(1, layer.num_q_heads, seq_len)
                elif mode in {"manigate", "manigate_oracle", "manigate_shuffled", "uniform_damping"} and controller is not None:
                    rep = surv_reports[b_i]
                    delta_lse = controller.build_layer_delta_lse(
                        report=rep,
                        layer_idx=l_idx,
                        num_q_heads=layer.num_q_heads,
                        num_kv_heads=layer.num_kv_heads,
                        query_len=seq_len,
                        conflict_score=c_b,
                        device=self._device,
                        seed=seed + b_i,
                    )
                    trust_q = controller.get_layer_trust_q(
                        report=rep,
                        layer_idx=l_idx,
                        num_q_heads=layer.num_q_heads,
                        num_kv_heads=layer.num_kv_heads,
                        query_len=seq_len,
                        device=self._device,
                    )
                else:
                    delta_lse = torch.zeros((1, layer.num_q_heads, seq_len), device=self._device)

                ext_tuples.append((ek, ev, delta_lse, trust_q))

            fused_o, _ = compute_lse_gated_attention(q_rot, k_loc, v_loc, ext_tuples, layer.scaling, local_mask=causal_mask)
            o_flat = fused_o.transpose(1, 2).contiguous().view(1, seq_len, self.cfg.hidden_size)
            h = h + layer.o_proj(o_flat)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        logits = self.lm_head(self.norm(h[:, -1, :]))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        diag = {
            "wall_ms": wall_ms,
            "mean_conflict": float(sum(mean_conflicts) / max(len(mean_conflicts), 1)),
            "trust_scores": [r.trust_score for r in active_reports] if active_reports else [],
        }
        return logits, diag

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
        input_ids = self.tokenize(query_text)
        ctx = torch.enable_grad() if differentiable else torch.no_grad()
        with ctx:
            return self._run_forward(input_ids, blocks, mode, controller, reports, conflict_block_threshold, seed)

    def generate_answer(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        max_new_tokens: int = 1,
        mode: str = "unprotected",
        controller: Optional[ManiGateController] = None,
        reports: Optional[Sequence[BlockTrustReport]] = None,
        conflict_block_threshold: float = 0.25,
        seed: int = 0,
    ) -> Tuple[str, Dict[str, float]]:
        logits, diag = self.forward_next_token_logits(
            query_text, blocks, mode=mode, controller=controller, reports=reports,
            differentiable=False, conflict_block_threshold=conflict_block_threshold, seed=seed
        )
        tok = int(logits.argmax(dim=-1).item())
        return self.decode_token(tok), diag

    def plaintext_rag_logits(
        self,
        context_text: str,
        query_text: str,
        differentiable: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        full_text = f"{context_text} {query_text}"
        return self.forward_next_token_logits(full_text, blocks=[], mode="no_memory", differentiable=differentiable)

    def calibrate_profile(
        self,
        clean_texts: Sequence[str],
        val_clean_texts: Sequence[str],
        target_layers: Optional[Sequence[int]] = None,
        target_fpr: float = 0.05,
        rank_ratio: float = 0.35,
        retrieval_head_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        top_k_heads: int = 2,
    ) -> ManifoldProfile:
        t_layers = list(target_layers) if target_layers is not None else list(range(self.num_layers))
        blocks = [self.encode_memory_block(txt, f"cal_{i}", source_tag="cal") for i, txt in enumerate(clean_texts)]
        pre_keys = [self.recover_pre_rope_keys(b) for b in blocks]

        m_cal = ManifoldCalibrator(rank_ratio=rank_ratio, max_rank=self.cfg.hidden_size)
        d_cal = DynamicsCalibrator()
        layer_stats = {}
        for l in t_layers:
            layer_stats[l] = m_cal.fit_layer(l, [pk[l] for pk in pre_keys], [b.values[l] for b in blocks])

        dyn_stats = {}
        for src_l, dst_l in zip(t_layers[:-1], t_layers[1:]):
            dyn_stats[(src_l, dst_l)] = d_cal.fit_transition(
                src_l, dst_l,
                [pk[src_l] for pk in pre_keys], [b.values[src_l] for b in blocks],
                [pk[dst_l] for pk in pre_keys], [b.values[dst_l] for b in blocks],
            )

        ret_heads = {l: list(range(min(top_k_heads, self.num_q_heads))) for l in t_layers}
        profile = ManifoldProfile(
            target_layers=t_layers,
            retrieval_heads=ret_heads,
            layer_stats=layer_stats,
            dynamics_stats=dyn_stats,
        )
        ctrl = ManiGateController(profile)
        val_blocks = [self.encode_memory_block(txt, f"val_{i}", source_tag="val") for i, txt in enumerate(val_clean_texts)]
        val_reps = [ctrl.assess_block(b, self.recover_pre_rope_keys(b), salt_seed=100 + i) for i, b in enumerate(val_blocks)]
        ctrl.calibrate_threshold(val_reps, target_fpr=target_fpr)
        return profile
