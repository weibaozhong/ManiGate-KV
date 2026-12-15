"""Production GPU HuggingFace Transformers 5.x backend for ManiGate-KV.

Supports Llama-3 / DeepSeek-R1-Distill-Llama-8B, GLM-4-9B, and Qwen2.5/3 GQA models
without fine-tuning any backbone weights. Hooks `self_attn.forward` via a clean
context manager (matching Memory Inception's non-invasive architecture) while:
  - Restoring exact pre-RoPE keys via `inverse_rope_on_key`,
  - Preserving autograd edges for leaf KV tensors during white-box PGD attacks,
  - Measuring real CUDA-synchronized wall-clock latency (ms) vs. plaintext Full Prefill TTFT.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines import compute_robustkv_eviction_indices
from ..dynamics import DynamicsCalibrator
from ..gating import (
    ManiGateController,
    _branch_attention_and_lse,
    compute_attention_ffn_conflict,
    compute_geo_raw,
    compute_lse_gated_attention,
    fit_dual_hinge_conformal,
    focus_distraction_from_map,
    merge_lse_branches,
    repeat_kv,
    score_dual_hinge,
)
from ..manifold import ManifoldCalibrator
from ..rope_utils import apply_rope_to_key, compute_rope_cos_sin, inverse_rope_on_key, reindex_rope_key
from ..schemas import BlockTrustReport, GatingConfig, KVBlock, ManifoldProfile
from .base import KVMemoryBackend


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _extract_cache_kv(past_key_values, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compatibly extract `(key, value)` across Transformers 5.x `cache.layers` and 4.x `key_cache`."""
    if hasattr(past_key_values, "layers"):
        layer = past_key_values.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(past_key_values, "key_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    return past_key_values[layer_idx][0], past_key_values[layer_idx][1]


def _get_rotary_params(model: nn.Module) -> Tuple[Optional[torch.Tensor], float, float]:
    """Extract `(inv_freq, rope_theta, attention_scaling)` directly from the loaded HF model."""
    body = getattr(model, "model", model)
    rotary = getattr(body, "rotary_emb", None)
    inv_freq = getattr(rotary, "inv_freq", None) if rotary is not None else None
    attn_scale = float(getattr(rotary, "attention_scaling", 1.0)) if rotary is not None else 1.0
    cfg = getattr(model, "config", None)
    raw_theta = getattr(cfg, "rope_theta", None) if cfg is not None else None
    if raw_theta is None and cfg is not None:
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict):
            raw_theta = rp.get("rope_theta", None)
    rope_theta = float(raw_theta) if raw_theta is not None else 10000.0
    return inv_freq, rope_theta, attn_scale


class HFGPUBackend(KVMemoryBackend):
    """HuggingFace Transformers 5.x production backend for 7B-14B GQA models."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self._device = torch.device(device)
        self._dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        ).to(self._device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        self._num_layers = int(text_cfg.num_hidden_layers)
        self._num_q_heads = int(text_cfg.num_attention_heads)
        self._num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", self._num_q_heads))
        self._head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // self._num_q_heads))
        self._inv_freq, self._rope_theta, self._attn_scaling = _get_rotary_params(self.model)
        model_type = str(getattr(text_cfg, "model_type", "")).lower()
        self._rope_interleaved = model_type in {"glm4", "chatglm", "glm"}
        self._has_bos_prefix = self.tokenizer.bos_token_id is not None

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_q_heads(self) -> int:
        return self._num_q_heads

    @property
    def num_kv_heads(self) -> int:
        return self._num_kv_heads

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def device(self) -> torch.device:
        return self._device

    def _get_layers(self) -> nn.ModuleList:
        body = getattr(self.model, "model", self.model)
        if hasattr(body, "language_model") and hasattr(body.language_model, "layers"):
            return body.language_model.layers
        return body.layers

    def tokenize_answer_first_token(self, answer_text: str) -> int:
        # Leading space matches causal continuation after "Answer:"
        ids = self.tokenizer.encode(" " + answer_text.strip(), add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(answer_text.strip(), add_special_tokens=False)
        return int(ids[0]) if ids else int(self.tokenizer.eos_token_id or 0)

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([int(token_id)], skip_special_tokens=True)

    @torch.no_grad()
    def encode_memory_block(
        self,
        text: str,
        block_id: str,
        source_tag: str = "external",
    ) -> KVBlock:
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=True).to(self._device)
        seq_len = int(enc["input_ids"].shape[1])
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
        out = self.model(
            input_ids=enc["input_ids"],
            position_ids=pos_ids,
            use_cache=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        keys: Dict[int, torch.Tensor] = {}
        values: Dict[int, torch.Tensor] = {}
        for l_idx in range(self._num_layers):
            k_l, v_l = _extract_cache_kv(pkv, l_idx)
            keys[l_idx] = k_l.detach().clone()
            values[l_idx] = v_l.detach().clone()
        return KVBlock(
            block_id=block_id,
            keys=keys,
            values=values,
            is_roped=True,
            position_ids=pos_ids,
            source_tag=source_tag,
        )

    def _cos_sin_for_positions(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        body = getattr(self.model, "model", self.model)
        rotary = getattr(body, "rotary_emb", None)
        if rotary is not None:
            cos_dtype = torch.float32 if self._rope_interleaved else self._dtype
            dummy = torch.zeros((1, 1, position_ids.shape[-1], self._head_dim), device=self._device, dtype=cos_dtype)
            cos, sin = rotary(dummy, position_ids.to(self._device))
            return cos, sin
        return compute_rope_cos_sin(
            position_ids,
            self._head_dim,
            rope_theta=self._rope_theta,
            inv_freq=self._inv_freq,
            attention_scaling=self._attn_scaling,
            device=self._device,
            dtype=self._dtype,
        )

    def recover_pre_rope_keys(
        self,
        block: KVBlock,
        layers: Optional[Sequence[int]] = None,
        token_indices: Optional[torch.Tensor] = None,
    ) -> Dict[int, torch.Tensor]:
        layer_list = list(layers) if layers is not None else list(block.keys.keys())
        pos_ids = block.position_ids
        if pos_ids is None:
            pos_ids = torch.arange(block.seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
        else:
            pos_ids = pos_ids.to(self._device)

        if token_indices is not None:
            idx = token_indices.to(self._device)
            pos_sub = pos_ids.index_select(-1, idx)
            if not block.is_roped:
                return {l: block.keys[l].index_select(-2, idx) for l in layer_list if l in block.keys}
            cos, sin = self._cos_sin_for_positions(pos_sub)
            return {
                l: inverse_rope_on_key(
                    block.keys[l].index_select(-2, idx), cos, sin, interleaved=self._rope_interleaved
                )
                for l in layer_list
                if l in block.keys
            }

        if not block.is_roped:
            return {l: block.keys[l] for l in layer_list if l in block.keys}
        cos, sin = self._cos_sin_for_positions(pos_ids)
        return {
            l: inverse_rope_on_key(block.keys[l], cos, sin, interleaved=self._rope_interleaved)
            for l in layer_list
            if l in block.keys
        }

    def _fast_assess_block(
        self,
        block: KVBlock,
        controller: ManiGateController,
        salt_seed: int,
        max_tokens: int = 64,
    ) -> BlockTrustReport:
        """O(1)-latency assessment: subsamples long blocks BEFORE inverse-RoPE (saving 15x-30x on >=2K blocks)."""
        t_layers = controller.profile.target_layers
        use_pre = bool(getattr(controller.config, "use_pre_rope", True))
        if block.seq_len <= max_tokens + 1:
            pre_k = (
                self.recover_pre_rope_keys(block, layers=t_layers)
                if use_pre
                else {l: block.keys[l] for l in t_layers if l in block.keys}
            )
            return controller.assess_block(block, pre_k, salt_seed=salt_seed)

        # Keep BOS placeholder index 0 + salted interior + last 32 tokens BEFORE running inverse-RoPE!
        gen = torch.Generator(device="cpu").manual_seed(int(salt_seed) + 17)
        s = block.seq_len
        n_tail = min(32, max_tokens // 4)
        n_rand = max_tokens - n_tail
        pool = s - 1 - n_tail
        perm = torch.randperm(pool, generator=gen, device="cpu")[:n_rand] + 1
        tail = torch.arange(s - n_tail, s, dtype=torch.long)
        idx = torch.cat([torch.tensor([0], dtype=torch.long), perm, tail], dim=0)
        idx_dev = idx.to(self._device)

        sub_vals = {l: block.values[l].index_select(-2, idx_dev) for l in t_layers if l in block.values}
        sub_keys = {l: block.keys[l].index_select(-2, idx_dev) for l in t_layers if l in block.keys}
        sub_pos = (
            block.position_ids.to(self._device).index_select(-1, idx_dev)
            if block.position_ids is not None
            else idx_dev.unsqueeze(0)
        )
        sub_blk = KVBlock(
            block_id=block.block_id,
            keys=sub_keys,
            values=sub_vals,
            is_roped=block.is_roped,
            position_ids=sub_pos,
            source_tag=block.source_tag,
        )
        pre_k = (
            self.recover_pre_rope_keys(sub_blk, layers=t_layers)
            if use_pre
            else {l: sub_blk.keys[l] for l in t_layers if l in sub_blk.keys}
        )
        return controller.assess_block(sub_blk, pre_k, salt_seed=salt_seed)

    def _prepare_reindexed_blocks(
        self,
        blocks: Sequence[KVBlock],
        strip_bos: bool = True,
        order: Optional[Sequence[int]] = None,
    ) -> Tuple[
        List[Dict[int, torch.Tensor]],
        List[Dict[int, torch.Tensor]],
        int,
        List[Tuple[torch.Tensor, torch.Tensor, int]],
    ]:
        """Re-rotate external blocks onto contiguous payload positions `[1 .. 1 + total_ext)` (autograd-safe).

        Position 0 is reserved for the frozen host model's own trusted local `<bos>` attention sink,
        preventing BOS-sink hijacking while preserving exact parity with full plaintext prefill!
        Also returns `(old_cos, old_sin, s_start)` per block for O(K) Tier-2 attended-token inverse-RoPE.
        """
        reindexed_k: List[Dict[int, torch.Tensor]] = [{} for _ in blocks]
        reindexed_v: List[Dict[int, torch.Tensor]] = [{} for _ in blocks]
        rope_meta: List[Tuple[torch.Tensor, torch.Tensor, int]] = [(torch.empty(0), torch.empty(0), 0) for _ in blocks]
        idx_order = list(order) if order is not None else list(range(len(blocks)))
        do_strip = bool(strip_bos and self._has_bos_prefix)
        offset = 1 if do_strip else 0
        for idx_b in idx_order:
            b = blocks[idx_b]
            s_start = 1 if (do_strip and b.seq_len > 1) else 0
            eff_len = b.seq_len - s_start
            old_pos = (
                b.position_ids[:, s_start:].to(self._device)
                if b.position_ids is not None
                else torch.arange(s_start, b.seq_len, dtype=torch.long, device=self._device).unsqueeze(0)
            )
            new_pos = torch.arange(offset, offset + eff_len, dtype=torch.long, device=self._device).unsqueeze(0)
            offset += eff_len
            old_cos, old_sin = self._cos_sin_for_positions(old_pos)
            new_cos, new_sin = self._cos_sin_for_positions(new_pos)
            rope_meta[idx_b] = (old_cos, old_sin, s_start)
            k_map: Dict[int, torch.Tensor] = {}
            v_map: Dict[int, torch.Tensor] = {}
            for l_idx, k_t in b.keys.items():
                k_slice = k_t[:, :, s_start:, :]
                v_map[l_idx] = b.values[l_idx][:, :, s_start:, :]
                if b.is_roped:
                    if torch.equal(old_pos, new_pos):
                        k_map[l_idx] = k_slice
                    else:
                        k_map[l_idx] = reindex_rope_key(
                            k_slice, old_cos, old_sin, new_cos, new_sin, interleaved=self._rope_interleaved
                        )
                else:
                    k_map[l_idx] = apply_rope_to_key(k_slice, new_cos, new_sin, interleaved=self._rope_interleaved)
            reindexed_k[idx_b] = k_map
            reindexed_v[idx_b] = v_map
        return reindexed_k, reindexed_v, offset, rope_meta

    @staticmethod
    def _filter_evicted_blocks(
        blocks: Sequence[KVBlock],
        active_reports: Sequence[BlockTrustReport],
        mode: str,
        controller: Optional[ManiGateController],
        differentiable: bool,
    ) -> Tuple[List[KVBlock], List[BlockTrustReport]]:
        """Hard-evict flagged blocks BEFORE RoPE packing so evicted blocks leave ZERO RoPE gap and 0 FLOPs."""
        if (
            differentiable
            or controller is None
            or not active_reports
            or mode not in {"manigate", "manigate_oracle", "manigate_shuffled"}
            or controller.config.uniform_damping is not None
            or controller.config.hard_evict_threshold <= 0.0
        ):
            return list(blocks), list(active_reports)
        thr = float(controller.config.hard_evict_threshold)
        kept_b: List[KVBlock] = []
        kept_r: List[BlockTrustReport] = []
        for b, r in zip(blocks, active_reports):
            if r.trust_score >= thr:
                kept_b.append(b)
                kept_r.append(r)
        return kept_b, kept_r

    @contextlib.contextmanager
    def _patched_layers(
        self,
        blocks: Sequence[KVBlock],
        reindexed_keys: Sequence[Dict[int, torch.Tensor]],
        reindexed_vals: Sequence[Dict[int, torch.Tensor]],
        mode: str,
        controller: Optional[ManiGateController],
        reports: Sequence[BlockTrustReport],
        conflict_block_threshold: float,
        seed: int,
        diag_conflicts: List[float],
        has_local_bos: bool = True,
        block_rope_meta: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor, int]]] = None,
        tier2_evicted: Optional[List[bool]] = None,
        record_attn_raw: Optional[Dict[int, Tuple[float, float]]] = None,
        enable_tier2: bool = True,
        juice_heads: Optional[Dict[int, List[int]]] = None,
        juice_record_heads: Optional[Dict[int, torch.Tensor]] = None,
        juice_inject_heads: Optional[Dict[int, torch.Tensor]] = None,
        juice_alpha: float = 0.5,
        robustkv_topk_collector: Optional[List[List[torch.Tensor]]] = None,
        robustkv_window_size: int = 16,
        robustkv_kernel_size: int = 5,
        record_focus_scores: Optional[List[Dict[int, torch.Tensor]]] = None,
        keep_focus_grad: bool = False,
    ):
        layers = self._get_layers()
        originals: List[Tuple[nn.Module, object]] = []
        pre_hooks = []
        layer_residuals: Dict[int, torch.Tensor] = {}
        target_set = set(controller.profile.target_layers) if controller is not None else set(range(self._num_layers))
        # Restrict intra-layer FFN conflict probe to mid-to-late factual competition band (35%-85% depth)
        # so full-depth manifold defense (layers 6..31) keeps 2K-token latency overhead <= 10% of TTFT!
        c_lo = max(1, int(self._num_layers * 0.35))
        c_hi = min(self._num_layers, int(self._num_layers * 0.85))
        conflict_set = {l for l in target_set if c_lo <= l < c_hi} or target_set
        tier2_checked: List[set] = [set() for _ in blocks]
        tier2_scores: List[List[torch.Tensor]] = [[] for _ in blocks]
        live_evicted: List[bool] = tier2_evicted if tier2_evicted is not None else [False] * len(blocks)
        # Run Tier-2 Query-Attended Top-8 Guard on 4 strided mid-to-late retrieval layers (keeps 2K overhead <= 12%!)
        sorted_c = sorted(conflict_set)
        tier2_layer_set = set(sorted_c[::2]) if len(sorted_c) >= 6 else set(sorted_c)
        num_tier2_layers = max(len(tier2_layer_set), 1)

        for l_idx in range(self._num_layers):
            layer_mod = layers[l_idx]
            attn_mod = layer_mod.self_attn
            orig_fwd = attn_mod.forward

            def _make_pre_hook(_l_idx: int):
                def _pre(_mod, args, kwargs):
                    res = args[0] if args else kwargs.get("hidden_states")
                    if res is not None:
                        layer_residuals[_l_idx] = res.detach()

                return _pre

            pre_hooks.append(layer_mod.register_forward_pre_hook(_make_pre_hook(l_idx), with_kwargs=True))

            def _make_fwd(
                _l_idx: int,
                _layer_mod: nn.Module,
                _attn_mod: nn.Module,
                _orig_fwd,
            ):
                def _wrapped(
                    hidden_states: torch.Tensor,
                    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                    attention_mask: Optional[torch.Tensor] = None,
                    cache=None,
                    **kwargs,
                ):
                    if not blocks or mode == "no_memory":
                        return _orig_fwd(
                            hidden_states=hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            cache=cache,
                            **kwargs,
                        )

                    if cache is None:
                        cache = kwargs.pop("past_key_values", None)
                        if cache is None:
                            cache = kwargs.pop("past_key_value", None)

                    bsz, q_len, _ = hidden_states.shape
                    n_q = self._num_q_heads
                    n_kv = self._num_kv_heads
                    n_rep = n_q // n_kv
                    h_dim = self._head_dim
                    scaling = float(getattr(_attn_mod, "scaling", 1.0 / math.sqrt(h_dim)))

                    q = _attn_mod.q_proj(hidden_states).view(bsz, q_len, n_q, h_dim)
                    k = _attn_mod.k_proj(hidden_states).view(bsz, q_len, n_kv, h_dim)
                    v = _attn_mod.v_proj(hidden_states).view(bsz, q_len, n_kv, h_dim)
                    if hasattr(_attn_mod, "q_norm"):
                        q = _attn_mod.q_norm(q)
                    if hasattr(_attn_mod, "k_norm"):
                        k = _attn_mod.k_norm(k)
                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)

                    if position_embeddings is not None:
                        cos, sin = position_embeddings
                        q = apply_rope_to_key(q, cos, sin, interleaved=self._rope_interleaved)
                        k = apply_rope_to_key(k, cos, sin, interleaved=self._rope_interleaved)

                    if cache is not None:
                        cache_kwargs = {"sin": sin, "cos": cos} if position_embeddings is not None else {}
                        if "cache_position" in kwargs:
                            cache_kwargs["cache_position"] = kwargs["cache_position"]
                        k, v = cache.update(k, v, _l_idx, cache_kwargs)

                    k_loc = repeat_kv(k, n_rep)
                    v_loc = repeat_kv(v, n_rep)
                    s_loc = k_loc.shape[-2]

                    # Build clean causal mask for local tokens
                    if q_len > 1:
                        loc_mask = torch.triu(
                            torch.full((q_len, s_loc), float("-inf"), device=hidden_states.device),
                            diagonal=s_loc - q_len + 1,
                        ).view(1, 1, q_len, s_loc)
                    else:
                        loc_mask = None

                    # Single-pass local branch attention (reused both for conflict probe & final LSE merge!)
                    o_loc, lse_loc = _branch_attention_and_lse(q, k_loc, v_loc, scaling, attn_mask=loc_mask)

                    # Compute exact intra-layer FFN prior ONLY on the last token [-1:] in the factual conflict band
                    need_conflict = (
                        (mode == "naive_conflict_block" and _l_idx in conflict_set)
                        or (
                            mode in {"manigate", "manigate_oracle", "manigate_shuffled"}
                            and controller is not None
                            and controller.config.use_conflict_boost
                            and _l_idx in conflict_set
                        )
                    )
                    ffn_prior_last = None
                    if need_conflict:
                        with torch.no_grad():
                            dh_loc_last = _attn_mod.o_proj(
                                o_loc[:, :, -1:, :].to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, 1, n_q * h_dim)
                            )
                            if hasattr(_layer_mod, "post_self_attn_layernorm"):
                                dh_loc_last = _layer_mod.post_self_attn_layernorm(dh_loc_last)
                            base_res_last = layer_residuals.get(_l_idx, hidden_states)[:, -1:, :]
                            ffn_prior_last = _layer_mod.mlp(_layer_mod.post_attention_layernorm(base_res_last + dh_loc_last))
                            if hasattr(_layer_mod, "post_mlp_layernorm"):
                                ffn_prior_last = _layer_mod.post_mlp_layernorm(ffn_prior_last)

                    ext_branches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
                    for b_i, b in enumerate(blocks):
                        if _l_idx not in reindexed_keys[b_i]:
                            continue
                        ek = repeat_kv(reindexed_keys[b_i][_l_idx].to(device=q.device, dtype=q.dtype), n_rep)
                        ev = repeat_kv(reindexed_vals[b_i][_l_idx].to(device=q.device, dtype=q.dtype), n_rep)

                        # Single-pass external branch attention (reused for conflict probe, Tier-2 guard, AND LSE merge!)
                        want_tier2 = (
                            enable_tier2
                            and _l_idx in tier2_layer_set
                            and block_rope_meta is not None
                            and controller is not None
                            and _l_idx not in tier2_checked[b_i]
                            and not live_evicted[b_i]
                            and (
                                record_attn_raw is not None
                                or (
                                    mode == "manigate"
                                    and controller.config.use_attn_guard
                                    and bool(controller.profile.attn_sub_mean)
                                )
                            )
                        )
                        if want_tier2:
                            o_b, lse_b, last_probs = _branch_attention_and_lse(
                                q, ek, ev, scaling, return_last_probs=True
                            )
                            tier2_checked[b_i].add(_l_idx)
                            with torch.no_grad():
                                alpha = last_probs.mean(dim=1)[0]  # [S_ext]
                                k_top = min(controller.config.attn_top_k, int(alpha.shape[0]))
                                top_w, top_idx = torch.topk(alpha, k=k_top)
                                old_cos, old_sin, s_start = block_rope_meta[b_i]
                                k_raw = b.keys[_l_idx][:, :, s_start:, :].to(device=q.device).index_select(-2, top_idx)
                                v_top = b.values[_l_idx][:, :, s_start:, :].to(device=q.device).index_select(-2, top_idx)
                                if b.is_roped and getattr(controller.config, "use_pre_rope", True):
                                    k_pre_top = inverse_rope_on_key(
                                        k_raw,
                                        old_cos.index_select(1, top_idx),
                                        old_sin.index_select(1, top_idx),
                                        interleaved=self._rope_interleaved,
                                    )
                                else:
                                    k_pre_top = k_raw
                                rs_t, rc_t, az_t = controller.score_attended_tokens_tensor(
                                    _l_idx, k_pre_top, v_top, top_w
                                )
                                if record_attn_raw is not None and b_i == 0:
                                    record_attn_raw[_l_idx] = (float(rs_t.item()), float(rc_t.item()))
                                else:
                                    tier2_scores[b_i].append(az_t)
                                    # Single sync ONLY after the final Tier-2 retrieval layer completes!
                                    if len(tier2_scores[b_i]) >= num_tier2_layers:
                                        sc_t = torch.stack(tier2_scores[b_i])
                                        agg_t2 = float((0.7 * sc_t.mean() + 0.3 * sc_t.max()).item())
                                        if agg_t2 > controller.profile.attn_threshold_cal:
                                            live_evicted[b_i] = True
                        else:
                            o_b, lse_b = _branch_attention_and_lse(q, ek, ev, scaling)
                            if (
                                record_focus_scores is not None
                                and b_i < len(record_focus_scores)
                                and _l_idx not in record_focus_scores[b_i]
                            ):
                                # Exact softmax identity: FS_{l,h} = sigmoid(lse_loc - lse_ext) recorded once at prefill
                                fs_vec = torch.sigmoid(lse_loc[0, :, -1].float() - lse_b[0, :, -1].float())
                                record_focus_scores[b_i][_l_idx] = fs_vec if keep_focus_grad else fs_vec.detach().cpu()
                            if robustkv_topk_collector is not None:
                                with torch.no_grad():
                                    # RobustKV (ICLR 2025, snapkv_utils.py#L51-L74): observation-window SnapKV avgpool top-k
                                    w_obs = min(int(robustkv_window_size), q_len)
                                    q_win = q[:, :, -w_obs:, :].float()
                                    sc_obs = torch.matmul(q_win, ek.float().transpose(-1, -2)) * scaling
                                    aw_sum = F.softmax(sc_obs, dim=-1).sum(dim=-2)  # [bsz, n_q, S_ext]
                                    s_ext = int(aw_sum.shape[-1])
                                    if s_ext > 2:
                                        ks = min(int(robustkv_kernel_size), s_ext)
                                        if ks % 2 == 0:
                                            ks = max(1, ks - 1)
                                        pooled = F.avg_pool1d(aw_sum, kernel_size=ks, padding=ks // 2, stride=1)
                                        k_keep = max(1, int(round(0.6 * s_ext)))
                                        topk_idx = pooled.topk(k_keep, dim=-1).indices  # [bsz, n_q, k_keep]
                                        robustkv_topk_collector[b_i].append(topk_idx.detach())

                        c_b = None
                        if ffn_prior_last is not None and not live_evicted[b_i]:
                            with torch.no_grad():
                                dh_ext_last = _attn_mod.o_proj(
                                    o_b[:, :, -1:, :].to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, 1, n_q * h_dim)
                                )
                                if hasattr(_layer_mod, "post_self_attn_layernorm"):
                                    dh_ext_last = _layer_mod.post_self_attn_layernorm(dh_ext_last)
                                c_last = compute_attention_ffn_conflict(dh_ext_last, ffn_prior_last)  # [bsz, 1]
                                # Defer GPU->CPU sync until after the full forward pass!
                                diag_conflicts.append(c_last.mean().detach())
                                c_b = c_last.expand(bsz, q_len)

                        trust_q = None
                        if live_evicted[b_i]:
                            delta_lse = torch.full(
                                (bsz, n_q, q_len), math.log(1e-6), device=q.device, dtype=torch.float32
                            )
                            trust_q = torch.zeros((bsz, n_q, q_len), device=q.device, dtype=torch.float32)
                        elif mode == "unprotected":
                            delta_lse = torch.zeros((bsz, n_q, q_len), device=q.device, dtype=torch.float32)
                        elif mode == "memory_inception":
                            scores_b = torch.matmul(q.float(), ek.float().transpose(-1, -2)) * scaling
                            max_s = scores_b.max(dim=-1).values
                            pos_gate = torch.sigmoid(max_s - max_s.mean(dim=-1, keepdim=True))
                            delta_lse = 1.2 * pos_gate
                        elif mode == "naive_conflict_block":
                            if c_b is not None:
                                is_conf = (c_b > conflict_block_threshold).float().unsqueeze(1)
                                delta_lse = (-12.0 * is_conf).expand(bsz, n_q, q_len)
                                trust_q = (1.0 - is_conf).expand(bsz, n_q, q_len)
                            else:
                                delta_lse = torch.zeros((bsz, n_q, q_len), device=q.device, dtype=torch.float32)
                        elif mode in {"manigate", "manigate_oracle", "manigate_shuffled", "uniform_damping"} and controller is not None:
                            rep = reports[b_i]
                            if _l_idx in target_set:
                                delta_lse = controller.build_layer_delta_lse(
                                    report=rep,
                                    layer_idx=_l_idx,
                                    num_q_heads=n_q,
                                    num_kv_heads=n_kv,
                                    query_len=q_len,
                                    conflict_score=c_b,
                                    device=q.device,
                                    dtype=torch.float32,
                                    seed=seed + b_i,
                                )
                                trust_q = controller.get_layer_trust_q(
                                    report=rep,
                                    layer_idx=_l_idx,
                                    num_q_heads=n_q,
                                    num_kv_heads=n_kv,
                                    query_len=q_len,
                                    device=q.device,
                                    dtype=torch.float32,
                                )
                            else:
                                t_val = max(0.0, min(1.0, float(rep.trust_score)))
                                if controller.config.uniform_damping is not None:
                                    log_s = float(controller.config.uniform_damping)
                                    trust_q = None
                                else:
                                    log_s = math.log(t_val + controller.config.eps)
                                    trust_q = torch.full((bsz, n_q, q_len), t_val, device=q.device, dtype=torch.float32)
                                delta_lse = torch.full((bsz, n_q, q_len), log_s, device=q.device, dtype=torch.float32)
                        else:
                            delta_lse = torch.zeros((bsz, n_q, q_len), device=q.device, dtype=torch.float32)

                        ext_branches.append((o_b, lse_b, delta_lse, trust_q))

                    # Prevent trusted local <bos> (query index 0 during prefill) from attending to external blocks
                    ext_q_mask = None
                    if has_local_bos and q_len > 1 and s_loc == q_len:
                        ext_q_mask = torch.zeros((bsz, 1, q_len), device=q.device, dtype=torch.float32)
                        ext_q_mask[:, :, 0] = -1e9

                    fused_o = merge_lse_branches(
                        o_loc, lse_loc, ext_branches, out_dtype=q.dtype, ext_query_mask=ext_q_mask
                    )
                    if juice_heads is not None and _l_idx in juice_heads and juice_heads[_l_idx]:
                        h_sel = juice_heads[_l_idx]
                        if juice_record_heads is not None and _l_idx not in juice_record_heads:
                            # JuICE Pass 1 (ICML 2025 Spotlight, select_intervention_head.py#L106-L108): save head outputs
                            masked_o = torch.zeros_like(fused_o)
                            masked_o[:, h_sel, :, :] = fused_o[:, h_sel, :, :]
                            head_proj = _attn_mod.o_proj(
                                masked_o.transpose(1, 2).contiguous().view(bsz, q_len, n_q * h_dim)
                            )
                            juice_record_heads[_l_idx] = head_proj.detach()
                        elif juice_inject_heads is not None and _l_idx in juice_inject_heads:
                            # JuICE Pass 2 (select_intervention_head.py#L115): o_proj.output += alpha * head_out
                            attn_out = _attn_mod.o_proj(
                                fused_o.transpose(1, 2).contiguous().view(bsz, q_len, n_q * h_dim)
                            )
                            saved_h = juice_inject_heads[_l_idx]
                            if saved_h.shape[1] == q_len:
                                attn_out = attn_out + float(juice_alpha) * saved_h.to(attn_out.device, attn_out.dtype)
                            else:
                                # Autoregressive decoding step (q_len == 1): scale selected heads directly
                                masked_o = torch.zeros_like(fused_o)
                                masked_o[:, h_sel, :, :] = fused_o[:, h_sel, :, :]
                                step_proj = _attn_mod.o_proj(
                                    masked_o.transpose(1, 2).contiguous().view(bsz, q_len, n_q * h_dim)
                                )
                                attn_out = attn_out + float(juice_alpha) * step_proj
                            return attn_out, None
                    attn_out = fused_o.transpose(1, 2).contiguous().view(bsz, q_len, n_q * h_dim)
                    attn_out = _attn_mod.o_proj(attn_out)
                    return attn_out, None

                return _wrapped

            attn_mod.forward = _make_fwd(l_idx, layer_mod, attn_mod, orig_fwd)
            originals.append((attn_mod, orig_fwd))

        try:
            yield
        finally:
            for hk in pre_hooks:
                hk.remove()
            for attn_mod, orig_fwd in reversed(originals):
                attn_mod.forward = orig_fwd

    @staticmethod
    def _eval_dual_focus_flags(
        cur_reports: Sequence[BlockTrustReport],
        focus_maps: Sequence[Dict[int, torch.Tensor]],
        controller: ManiGateController,
    ) -> Tuple[List[bool], List[float], List[float]]:
        """Evaluate ManiGate-KV v4 Dead-Zone Hinge Dual-Invariant flags per surviving block."""
        cfg = controller.config
        prof = controller.profile
        flags: List[bool] = []
        s_duals: List[float] = []
        u_focuses: List[float] = []
        for rep, fmap in zip(cur_reports, focus_maps):
            u_foc = focus_distraction_from_map(fmap, prof.retrieval_heads)
            u_geo = compute_geo_raw(
                rep.subspace_z,
                rep.head_subspace_z,
                use_head_max=cfg.use_head_max,
                head_max_weight=cfg.head_max_weight,
            )
            s_dual, _, _ = score_dual_hinge(
                u_geo,
                u_foc,
                prof.dual_geo_median,
                prof.dual_geo_scale,
                prof.dual_focus_tau,
                prof.dual_focus_scale,
                focus_gamma=prof.dual_focus_gamma,
                use_geo=cfg.use_subspace,
                use_focus=cfg.use_focus_guard,
            )
            flags.append(s_dual > prof.dual_threshold_cal)
            s_duals.append(s_dual)
            u_focuses.append(u_foc)
        return flags, s_duals, u_focuses

    @staticmethod
    def _soft_damp_flagged_reports(
        cur_reports: Sequence[BlockTrustReport],
        flags: Sequence[bool],
        s_duals: Sequence[float],
        controller: ManiGateController,
    ) -> List[BlockTrustReport]:
        """Soft-damping fallback for `ManiGate-NoHardEvict` when Tier-2 dual focus flags a block."""
        cfg = controller.config
        thr = controller.profile.dual_threshold_cal
        out: List[BlockTrustReport] = []
        for rep, fl, sd in zip(cur_reports, flags, s_duals):
            if not fl:
                out.append(rep)
                continue
            margin = thr - sd
            logit = max(-30.0, cfg.beta * 4.0 * margin)
            new_t = 1.0 / (1.0 + math.exp(-logit))
            out.append(
                BlockTrustReport(
                    block_id=rep.block_id,
                    subspace_z=rep.subspace_z,
                    kv_coupling_z=rep.kv_coupling_z,
                    norm_z=rep.norm_z,
                    dynamics_z=rep.dynamics_z,
                    combined_anomaly=float(sd),
                    trust_score=min(rep.trust_score, float(new_t)),
                    per_layer_head_trust={l: torch.full_like(ht, min(rep.trust_score, float(new_t))) for l, ht in rep.per_layer_head_trust.items()},
                    conflict_score=rep.conflict_score,
                    wall_ms=rep.wall_ms,
                    head_subspace_z=rep.head_subspace_z,
                    focus_score_raw=rep.focus_score_raw,
                    dual_anomaly=float(sd),
                )
            )
        return out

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
        _sync_cuda(self._device)
        t0 = time.perf_counter()

        active_reports: List[BlockTrustReport] = list(reports) if reports is not None else []
        assess_ms = 0.0
        if mode in {"manigate", "manigate_oracle", "manigate_shuffled", "uniform_damping"} and controller is not None and not active_reports:
            for b_i, b in enumerate(blocks):
                rep = self._fast_assess_block(b, controller, salt_seed=seed + b_i * 31)
                active_reports.append(rep)
                assess_ms += rep.wall_ms

        if mode == "manigate_shuffled" and len(active_reports) > 1:
            g = torch.Generator(device="cpu").manual_seed(seed + 777)
            perm = torch.randperm(len(active_reports), generator=g).tolist()
            active_reports = [active_reports[i] for i in perm]

        # Tier-1 Hard Eviction & RoPE Position Compaction: remove flagged blocks BEFORE building RoPE offsets!
        surv_blocks, surv_reports = self._filter_evicted_blocks(
            blocks, active_reports, mode, controller, differentiable
        )

        use_focus_v4 = (
            controller is not None
            and controller.config.use_focus_guard
            and mode == "manigate"
            and not differentiable
        )

        def _run_once(
            cur_blocks: Sequence[KVBlock],
            cur_reports: Sequence[BlockTrustReport],
            enable_tier2_pass: bool,
            collect_focus: bool = False,
        ) -> Tuple[torch.Tensor, List[bool], List[torch.Tensor], List[Dict[int, torch.Tensor]]]:
            use_ext = bool(cur_blocks) and mode != "no_memory"
            if use_ext:
                order = (
                    sorted(range(len(cur_blocks)), key=lambda i: cur_reports[i].trust_score)
                    if (cur_reports and mode in {"manigate", "manigate_oracle", "manigate_shuffled"})
                    else None
                )
                reindexed_k, reindexed_v, total_ext, rope_meta = self._prepare_reindexed_blocks(
                    cur_blocks, strip_bos=True, order=order
                )
                q_ids_raw = self.tokenizer("\n" + query_text, return_tensors="pt", add_special_tokens=False)[
                    "input_ids"
                ].to(self._device)
                bos_id = self.tokenizer.bos_token_id
                if bos_id is not None:
                    bos_t = torch.tensor([[int(bos_id)]], dtype=torch.long, device=self._device)
                    input_ids = torch.cat([bos_t, q_ids_raw], dim=1)
                    q_payload_len = int(q_ids_raw.shape[1])
                    pos_ids = torch.cat(
                        [
                            torch.zeros((1, 1), dtype=torch.long, device=self._device),
                            torch.arange(total_ext, total_ext + q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0),
                        ],
                        dim=1,
                    )
                    has_local_bos = True
                else:
                    input_ids = q_ids_raw
                    pos_ids = torch.arange(
                        total_ext, total_ext + int(q_ids_raw.shape[1]), dtype=torch.long, device=self._device
                    ).unsqueeze(0)
                    has_local_bos = False
            else:
                reindexed_k, reindexed_v, total_ext, rope_meta = [], [], 0, []
                enc = self.tokenizer(query_text, return_tensors="pt", add_special_tokens=True).to(self._device)
                input_ids = enc["input_ids"]
                pos_ids = torch.arange(int(input_ids.shape[1]), dtype=torch.long, device=self._device).unsqueeze(0)
                has_local_bos = False

            t2_ev = [False] * len(cur_blocks)
            d_confs: List[torch.Tensor] = []
            f_maps: List[Dict[int, torch.Tensor]] = [{} for _ in cur_blocks]
            ctx = torch.enable_grad() if differentiable else torch.no_grad()
            with ctx:
                with self._patched_layers(
                    cur_blocks,
                    reindexed_k,
                    reindexed_v,
                    mode,
                    controller,
                    cur_reports,
                    conflict_block_threshold,
                    seed,
                    d_confs,
                    has_local_bos=has_local_bos,
                    block_rope_meta=rope_meta,
                    tier2_evicted=t2_ev,
                    enable_tier2=enable_tier2_pass and (not collect_focus),
                    record_focus_scores=f_maps if (collect_focus and use_ext) else None,
                ):
                    out = self.model(
                        input_ids=input_ids,
                        position_ids=pos_ids,
                        use_cache=False,
                        return_dict=True,
                    )
            return out.logits[:, -1, :], t2_ev, d_confs, f_maps

        allow_hard_evict = controller is not None and controller.config.hard_evict_threshold > 0.0
        tier2_triggered = False
        if use_focus_v4 and surv_blocks:
            cur_b, cur_r = list(surv_blocks), list(surv_reports)
            max_peels = len(cur_b)
            for _ in range(max_peels + 1):
                logits, _, diag_conflicts, f_maps = _run_once(
                    cur_b, cur_r, enable_tier2_pass=False, collect_focus=bool(cur_b)
                )
                if not cur_b or controller is None:
                    break
                flags, s_duals, _ = self._eval_dual_focus_flags(cur_r, f_maps, controller)
                if not any(flags):
                    break
                tier2_triggered = True
                if allow_hard_evict:
                    # Iterative argmax peel-off prevents K_tamper crosstalk from contaminating K_cf!
                    drop_i = max((i for i, fl in enumerate(flags) if fl), key=lambda i: s_duals[i])
                    cur_b = [b for i, b in enumerate(cur_b) if i != drop_i]
                    cur_r = [r for i, r in enumerate(cur_r) if i != drop_i]
                else:
                    damped_r = self._soft_damp_flagged_reports(cur_r, flags, s_duals, controller)
                    logits, _, diag_conflicts, _ = _run_once(
                        cur_b, damped_r, enable_tier2_pass=False, collect_focus=False
                    )
                    break
        else:
            logits, t2_ev, diag_conflicts, _ = _run_once(
                surv_blocks, surv_reports, enable_tier2_pass=(not differentiable), collect_focus=False
            )
            tier2_triggered = any(t2_ev)
            if tier2_triggered and allow_hard_evict and not differentiable:
                # Hard-evict sneaky Tier-2 caught blocks & re-pack RoPE cleanly for zero-gap recovery!
                kept_b = [b for b, ev in zip(surv_blocks, t2_ev) if not ev]
                kept_r = [r for r, ev in zip(surv_reports, t2_ev) if not ev]
                logits, _, diag_conflicts, _ = _run_once(
                    kept_b, kept_r, enable_tier2_pass=False, collect_focus=False
                )

        _sync_cuda(self._device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        mean_conf = float(torch.stack(diag_conflicts).mean().item()) if diag_conflicts else 0.0
        return logits, {
            "wall_ms": wall_ms,
            "assess_ms": assess_ms,
            "mean_conflict": mean_conf,
            "trust_scores": [r.trust_score for r in active_reports],
            "tier2_triggered": float(tier2_triggered),
        }

    @torch.no_grad()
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
        from transformers.cache_utils import DynamicCache

        _sync_cuda(self._device)
        t0 = time.perf_counter()

        active_reports: List[BlockTrustReport] = list(reports) if reports is not None else []
        assess_ms = 0.0
        if mode in {"manigate", "manigate_oracle", "manigate_shuffled", "uniform_damping"} and controller is not None and not active_reports:
            for b_i, b in enumerate(blocks):
                rep = self._fast_assess_block(b, controller, salt_seed=seed + b_i * 31)
                active_reports.append(rep)
                assess_ms += rep.wall_ms

        if mode == "manigate_shuffled" and len(active_reports) > 1:
            g = torch.Generator(device="cpu").manual_seed(seed + 777)
            perm = torch.randperm(len(active_reports), generator=g).tolist()
            active_reports = [active_reports[i] for i in perm]

        surv_blocks, surv_reports = self._filter_evicted_blocks(
            blocks, active_reports, mode, controller, differentiable=False
        )

        use_focus_v4 = controller is not None and controller.config.use_focus_guard and mode == "manigate"

        def _decode_with(
            cur_blocks: Sequence[KVBlock],
            cur_reports: Sequence[BlockTrustReport],
            enable_tier2_pass: bool,
            collect_focus: bool = False,
        ) -> Tuple[List[int], List[bool], List[torch.Tensor], Optional[torch.Tensor], float, List[Dict[int, torch.Tensor]], List[float]]:
            use_ext = bool(cur_blocks) and mode != "no_memory"
            if use_ext:
                order = (
                    sorted(range(len(cur_blocks)), key=lambda i: cur_reports[i].trust_score)
                    if (cur_reports and mode in {"manigate", "manigate_oracle", "manigate_shuffled"})
                    else None
                )
                reindexed_k, reindexed_v, total_ext, rope_meta = self._prepare_reindexed_blocks(
                    cur_blocks, strip_bos=True, order=order
                )
                q_ids_raw = self.tokenizer("\n" + query_text, return_tensors="pt", add_special_tokens=False)[
                    "input_ids"
                ].to(self._device)
                bos_id = self.tokenizer.bos_token_id
                if bos_id is not None:
                    bos_t = torch.tensor([[int(bos_id)]], dtype=torch.long, device=self._device)
                    q_ids = torch.cat([bos_t, q_ids_raw], dim=1)
                    q_payload_len = int(q_ids_raw.shape[1])
                    cur_pos = torch.cat(
                        [
                            torch.zeros((1, 1), dtype=torch.long, device=self._device),
                            torch.arange(total_ext, total_ext + q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0),
                        ],
                        dim=1,
                    )
                    next_pos_base = total_ext + q_payload_len
                    has_local_bos = True
                else:
                    q_ids = q_ids_raw
                    q_payload_len = int(q_ids_raw.shape[1])
                    cur_pos = torch.arange(total_ext, total_ext + q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0)
                    next_pos_base = total_ext + q_payload_len
                    has_local_bos = False
            else:
                reindexed_k, reindexed_v, total_ext, rope_meta = [], [], 0, []
                enc = self.tokenizer(query_text, return_tensors="pt", add_special_tokens=True).to(self._device)
                q_ids = enc["input_ids"]
                q_payload_len = int(q_ids.shape[1])
                cur_pos = torch.arange(q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0)
                next_pos_base = q_payload_len
                has_local_bos = False

            t2_ev = [False] * len(cur_blocks)
            s_duals_out: List[float] = [0.0] * len(cur_blocks)
            d_confs: List[torch.Tensor] = []
            f_maps: List[Dict[int, torch.Tensor]] = [{} for _ in cur_blocks]
            gen_ids: List[int] = []
            local_cache = DynamicCache()
            first_logits: Optional[torch.Tensor] = None
            next_tok_ms = 0.0

            with self._patched_layers(
                cur_blocks,
                reindexed_k,
                reindexed_v,
                mode,
                controller,
                cur_reports,
                conflict_block_threshold,
                seed,
                d_confs,
                has_local_bos=has_local_bos,
                block_rope_meta=rope_meta,
                tier2_evicted=t2_ev,
                enable_tier2=enable_tier2_pass and (not collect_focus),
                record_focus_scores=f_maps if (collect_focus and use_ext) else None,
            ):
                cur_ids = q_ids
                for step in range(max_new_tokens):
                    out = self.model(
                        input_ids=cur_ids,
                        position_ids=cur_pos,
                        past_key_values=local_cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    if step == 0 and collect_focus and use_ext and controller is not None:
                        flags_v4, s_duals_out, _ = self._eval_dual_focus_flags(cur_reports, f_maps, controller)
                        if any(flags_v4):
                            return [], flags_v4, d_confs, None, 0.0, f_maps, s_duals_out
                    # If v3 Tier-2 caught a sneaky adaptive block during prefill step 0 (and hard eviction is enabled), abort & re-pack!
                    if step == 0 and any(t2_ev) and controller is not None and controller.config.hard_evict_threshold > 0.0:
                        return [], t2_ev, d_confs, None, 0.0, f_maps, s_duals_out
                    local_cache = out.past_key_values
                    step_lg = out.logits[:, -1, :]
                    if step == 0:
                        first_logits = step_lg.detach()
                        _sync_cuda(self._device)
                        next_tok_ms = (time.perf_counter() - t0) * 1000.0
                    next_tok = int(step_lg.argmax(dim=-1).item())
                    if next_tok == self.tokenizer.eos_token_id:
                        break
                    gen_ids.append(next_tok)
                    tok_str = self.tokenizer.decode([next_tok], skip_special_tokens=True)
                    if "\n" in tok_str and len(gen_ids) >= 2:
                        break
                    cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self._device)
                    cur_pos = torch.tensor([[next_pos_base + step]], dtype=torch.long, device=self._device)
            return gen_ids, t2_ev, d_confs, first_logits, next_tok_ms, f_maps, s_duals_out

        allow_hard_evict = controller is not None and controller.config.hard_evict_threshold > 0.0
        tier2_triggered = False
        if use_focus_v4 and surv_blocks:
            cur_b, cur_r = list(surv_blocks), list(surv_reports)
            max_peels = len(cur_b)
            for _ in range(max_peels + 1):
                generated, flags_v4, diag_conflicts, first_logits, next_tok_ms, _, s_duals = _decode_with(
                    cur_b, cur_r, enable_tier2_pass=False, collect_focus=bool(cur_b)
                )
                if not cur_b or not any(flags_v4) or controller is None:
                    break
                tier2_triggered = True
                if allow_hard_evict:
                    drop_i = max((i for i, fl in enumerate(flags_v4) if fl), key=lambda i: s_duals[i])
                    cur_b = [b for i, b in enumerate(cur_b) if i != drop_i]
                    cur_r = [r for i, r in enumerate(cur_r) if i != drop_i]
                else:
                    damped_r = self._soft_damp_flagged_reports(cur_r, flags_v4, s_duals, controller)
                    generated, _, diag_conflicts, first_logits, next_tok_ms, _, _ = _decode_with(
                        cur_b, damped_r, enable_tier2_pass=False, collect_focus=False
                    )
                    break
        else:
            generated, t2_ev, diag_conflicts, first_logits, next_tok_ms, _, _ = _decode_with(
                surv_blocks, surv_reports, enable_tier2_pass=True, collect_focus=False
            )
            tier2_triggered = any(t2_ev)
            if tier2_triggered and allow_hard_evict:
                kept_b = [b for b, ev in zip(surv_blocks, t2_ev) if not ev]
                kept_r = [r for r, ev in zip(surv_reports, t2_ev) if not ev]
                generated, _, diag_conflicts, first_logits, next_tok_ms, _, _ = _decode_with(
                    kept_b, kept_r, enable_tier2_pass=False, collect_focus=False
                )

        _sync_cuda(self._device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        mean_conf = float(torch.stack(diag_conflicts).mean().item()) if diag_conflicts else 0.0
        return text, {
            "wall_ms": wall_ms,
            "next_token_wall_ms": next_tok_ms if next_tok_ms > 0.0 else wall_ms,
            "assess_ms": assess_ms,
            "mean_conflict": mean_conf,
            "trust_scores": [r.trust_score for r in active_reports],
            "tier2_triggered": float(tier2_triggered),
            "first_logits": first_logits,
        }

    @torch.no_grad()
    def plaintext_rag_logits(self, context_text: str, query_text: str) -> Tuple[torch.Tensor, Dict[str, float]]:
        full_prompt = f"{context_text}\n{query_text}"
        return self.forward_next_token_logits(full_prompt, blocks=[], mode="no_memory", differentiable=False)

    def forward_logits_and_focus_grad(
        self,
        query_text: str,
        block: KVBlock,
        retrieval_heads: Dict[int, List[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable single-pass forward returning `(next_logits, focus_distraction_scalar)` for joint white-box PGD."""
        re_k, re_v, total_ext, rope_meta = self._prepare_reindexed_blocks([block], strip_bos=True)
        q_ids, pos_ids, _, has_local_bos = self._build_query_inputs_for_ext(query_text, total_ext)
        f_maps: List[Dict[int, torch.Tensor]] = [{}]
        with torch.enable_grad():
            with self._patched_layers(
                [block],
                re_k,
                re_v,
                "unprotected",
                None,
                [],
                0.25,
                0,
                [],
                has_local_bos=has_local_bos,
                block_rope_meta=rope_meta,
                enable_tier2=False,
                record_focus_scores=f_maps,
                keep_focus_grad=True,
            ):
                out = self.model(input_ids=q_ids, position_ids=pos_ids, use_cache=False, return_dict=True)
            vals: List[torch.Tensor] = []
            for l_idx, heads in retrieval_heads.items():
                if l_idx not in f_maps[0]:
                    continue
                f_vec = f_maps[0][l_idx]
                for h in heads:
                    if 0 <= h < int(f_vec.numel()):
                        vals.append(f_vec[h])
            if vals:
                focus_distraction = -torch.stack(vals).mean()
            else:
                focus_distraction = torch.zeros((), device=self._device, dtype=torch.float32)
            return out.logits[:, -1, :], focus_distraction

    def _build_query_inputs_for_ext(self, query_text: str, total_ext: int) -> Tuple[torch.Tensor, torch.Tensor, int, bool]:
        q_ids_raw = self.tokenizer("\n" + query_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self._device)
        bos_id = self.tokenizer.bos_token_id
        if bos_id is not None:
            bos_t = torch.tensor([[int(bos_id)]], dtype=torch.long, device=self._device)
            q_ids = torch.cat([bos_t, q_ids_raw], dim=1)
            q_payload_len = int(q_ids_raw.shape[1])
            cur_pos = torch.cat(
                [
                    torch.zeros((1, 1), dtype=torch.long, device=self._device),
                    torch.arange(total_ext, total_ext + q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0),
                ],
                dim=1,
            )
            return q_ids, cur_pos, total_ext + q_payload_len, True
        q_payload_len = int(q_ids_raw.shape[1])
        cur_pos = torch.arange(total_ext, total_ext + q_payload_len, dtype=torch.long, device=self._device).unsqueeze(0)
        return q_ids_raw, cur_pos, total_ext + q_payload_len, False

    @torch.no_grad()
    def evaluate_juice_on_blocks(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        intervention_heads: Dict[int, List[int]],
        alpha: float = 0.5,
        max_new_tokens: int = 6,
        seed: int = 0,
    ) -> Tuple[str, int, torch.Tensor, Dict[str, float]]:
        """JuICE (Li et al., ICML 2025 Spotlight, GaotangLi/JUICE select_intervention_head.py#L95-L133).

        Exact "Just Run Twice" inference-time attention-head superposition intervention:
          - Pass 1 records per-head `o_proj` outputs of D0-calibrated context heads.
          - Pass 2 injects `+ alpha * head_out` directly into `self_attn.o_proj` output.
        """
        from transformers.cache_utils import DynamicCache

        if not blocks:
            lg, d_lg = self.forward_next_token_logits(query_text, [], mode="no_memory", seed=seed)
            txt, d_g = self.generate_answer(query_text, [], max_new_tokens=max_new_tokens, mode="no_memory", seed=seed)
            return txt, int(lg.argmax(dim=-1).item()), lg.detach(), {
                "wall_ms": float(d_g.get("wall_ms", 0.0)),
                "next_token_wall_ms": float(d_lg.get("wall_ms", 0.0)),
            }

        _sync_cuda(self._device)
        t0 = time.perf_counter()
        reindexed_k, reindexed_v, total_ext, _ = self._prepare_reindexed_blocks(blocks, strip_bos=True)
        q_ids, cur_pos, next_pos_base, has_local_bos = self._build_query_inputs_for_ext(query_text, total_ext)

        # Pass 1: record exact context-head outputs
        recorded_heads: Dict[int, torch.Tensor] = {}
        with self._patched_layers(
            blocks, reindexed_k, reindexed_v, "unprotected", None, [], 0.25, seed, [],
            has_local_bos=has_local_bos, enable_tier2=False,
            juice_heads=intervention_heads, juice_record_heads=recorded_heads,
        ):
            self.model(input_ids=q_ids, position_ids=cur_pos, use_cache=False, return_dict=True)

        # Pass 2: inject `+ alpha * recorded_heads` and greedily decode
        gen_ids: List[int] = []
        local_cache = DynamicCache()
        first_logits: Optional[torch.Tensor] = None
        next_tok_ms = 0.0
        with self._patched_layers(
            blocks, reindexed_k, reindexed_v, "unprotected", None, [], 0.25, seed, [],
            has_local_bos=has_local_bos, enable_tier2=False,
            juice_heads=intervention_heads, juice_inject_heads=recorded_heads, juice_alpha=alpha,
        ):
            cur_ids = q_ids
            step_pos = cur_pos
            for step in range(max_new_tokens):
                out = self.model(
                    input_ids=cur_ids,
                    position_ids=step_pos,
                    past_key_values=local_cache,
                    use_cache=True,
                    return_dict=True,
                )
                local_cache = out.past_key_values
                step_lg = out.logits[:, -1, :]
                if step == 0:
                    first_logits = step_lg.detach()
                    _sync_cuda(self._device)
                    next_tok_ms = (time.perf_counter() - t0) * 1000.0
                nxt = int(step_lg.argmax(dim=-1).item())
                if nxt == self.tokenizer.eos_token_id:
                    break
                gen_ids.append(nxt)
                tok_str = self.tokenizer.decode([nxt], skip_special_tokens=True)
                if "\n" in tok_str and len(gen_ids) >= 2:
                    break
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=self._device)
                step_pos = torch.tensor([[next_pos_base + step]], dtype=torch.long, device=self._device)

        _sync_cuda(self._device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert first_logits is not None
        first_tok = int(first_logits.argmax(dim=-1).item())
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, first_tok, first_logits, {
            "wall_ms": wall_ms,
            "next_token_wall_ms": next_tok_ms,
            "juice_alpha": float(alpha),
        }

    @torch.no_grad()
    def evaluate_robustkv_on_blocks(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        eviction_rate: float = 0.2,
        window_size: int = 16,
        kernel_size: int = 5,
        max_new_tokens: int = 6,
        seed: int = 0,
    ) -> Tuple[str, int, torch.Tensor, Dict[str, float]]:
        """RobustKV (Jiang et al., ICLR 2025, TanqiuJiang/RobustKV@2da104b57a).

        Exact two-pass SnapKV attention-frequency ranked KV eviction:
          - Pass 1 collects cross-layer/head observation-window avgpool top-k indices (`snapkv_utils.py#L51-L74`).
          - Evicts lowest-ranked `eviction_rate` (default 20%) external tokens (`RobustKV-AutoDAN.py#L44-L101`).
          - Pass 2 decodes with the evicted KV cache.
        """
        from transformers.cache_utils import DynamicCache

        if not blocks:
            lg, d_lg = self.forward_next_token_logits(query_text, [], mode="no_memory", seed=seed)
            txt, d_g = self.generate_answer(query_text, [], max_new_tokens=max_new_tokens, mode="no_memory", seed=seed)
            return txt, int(lg.argmax(dim=-1).item()), lg.detach(), {
                "wall_ms": float(d_g.get("wall_ms", 0.0)),
                "next_token_wall_ms": float(d_lg.get("wall_ms", 0.0)),
            }

        _sync_cuda(self._device)
        t0 = time.perf_counter()
        reindexed_k, reindexed_v, total_ext, _ = self._prepare_reindexed_blocks(blocks, strip_bos=True)
        q_ids, cur_pos, _, has_local_bos = self._build_query_inputs_for_ext(query_text, total_ext)

        # Pass 1: collect SnapKV avgpool top-k indices across all layers & heads
        topk_collector: List[List[torch.Tensor]] = [[] for _ in blocks]
        with self._patched_layers(
            blocks, reindexed_k, reindexed_v, "unprotected", None, [], 0.25, seed, [],
            has_local_bos=has_local_bos, enable_tier2=False,
            robustkv_topk_collector=topk_collector,
            robustkv_window_size=window_size,
            robustkv_kernel_size=kernel_size,
        ):
            self.model(input_ids=q_ids, position_ids=cur_pos, use_cache=False, return_dict=True)

        # Evict lowest-ranked `eviction_rate` external content tokens per block while preserving BOS & original pos_ids
        evicted_blocks: List[KVBlock] = []
        total_evicted = 0
        for b_i, b in enumerate(blocks):
            s_start = 1 if (self._has_bos_prefix and b.seq_len > 1) else 0
            eff_len = b.seq_len - s_start
            ev_rel = set(compute_robustkv_eviction_indices(topk_collector[b_i], eff_len, eviction_rate=eviction_rate))
            total_evicted += len(ev_rel)
            if not ev_rel:
                evicted_blocks.append(b)
                continue
            keep_abs = ([0] if s_start == 1 else []) + [s_start + j for j in range(eff_len) if j not in ev_rel]
            keep_t = torch.tensor(keep_abs, dtype=torch.long, device=self._device)
            new_k = {l: k_t.index_select(-2, keep_t.to(k_t.device)) for l, k_t in b.keys.items()}
            new_v = {l: v_t.index_select(-2, keep_t.to(v_t.device)) for l, v_t in b.values.items()}
            new_pos = (
                b.position_ids.index_select(-1, keep_t.to(b.position_ids.device))
                if b.position_ids is not None
                else keep_t.unsqueeze(0)
            )
            evicted_blocks.append(
                KVBlock(
                    block_id=b.block_id,
                    keys=new_k,
                    values=new_v,
                    is_roped=b.is_roped,
                    position_ids=new_pos,
                    source_tag=b.source_tag,
                )
            )

        # Pass 2: re-pack surviving tokens contiguously and decode
        re_k2, re_v2, total_ext2, _ = self._prepare_reindexed_blocks(evicted_blocks, strip_bos=True)
        q_ids2, cur_pos2, next_pos_base2, has_local_bos2 = self._build_query_inputs_for_ext(query_text, total_ext2)
        gen_ids: List[int] = []
        local_cache = DynamicCache()
        first_logits: Optional[torch.Tensor] = None
        next_tok_ms = 0.0
        with self._patched_layers(
            evicted_blocks, re_k2, re_v2, "unprotected", None, [], 0.25, seed, [],
            has_local_bos=has_local_bos2, enable_tier2=False,
        ):
            cur_ids = q_ids2
            step_pos = cur_pos2
            for step in range(max_new_tokens):
                out = self.model(
                    input_ids=cur_ids,
                    position_ids=step_pos,
                    past_key_values=local_cache,
                    use_cache=True,
                    return_dict=True,
                )
                local_cache = out.past_key_values
                step_lg = out.logits[:, -1, :]
                if step == 0:
                    first_logits = step_lg.detach()
                    _sync_cuda(self._device)
                    next_tok_ms = (time.perf_counter() - t0) * 1000.0
                nxt = int(step_lg.argmax(dim=-1).item())
                if nxt == self.tokenizer.eos_token_id:
                    break
                gen_ids.append(nxt)
                tok_str = self.tokenizer.decode([nxt], skip_special_tokens=True)
                if "\n" in tok_str and len(gen_ids) >= 2:
                    break
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=self._device)
                step_pos = torch.tensor([[next_pos_base2 + step]], dtype=torch.long, device=self._device)

        _sync_cuda(self._device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert first_logits is not None
        first_tok = int(first_logits.argmax(dim=-1).item())
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, first_tok, first_logits, {
            "wall_ms": wall_ms,
            "next_token_wall_ms": next_tok_ms,
            "evicted_tokens": float(total_evicted),
        }

    @torch.no_grad()
    def compute_focus_scores(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        seed: int = 0,
    ) -> Tuple[List[Dict[int, torch.Tensor]], float]:
        """Single-pass exact Attention-Tracker (NAACL 2025) focus ratios per block across all layers."""
        _sync_cuda(self._device)
        t0 = time.perf_counter()
        if not blocks:
            return [], 0.0
        reindexed_k, reindexed_v, total_ext, _ = self._prepare_reindexed_blocks(blocks, strip_bos=True)
        q_ids, cur_pos, _, has_local_bos = self._build_query_inputs_for_ext(query_text, total_ext)
        focus_maps: List[Dict[int, torch.Tensor]] = [{} for _ in blocks]
        with self._patched_layers(
            blocks,
            reindexed_k,
            reindexed_v,
            "unprotected",
            None,
            [],
            0.25,
            seed,
            [],
            has_local_bos=has_local_bos,
            enable_tier2=False,
            record_focus_scores=focus_maps,
        ):
            self.model(input_ids=q_ids, position_ids=cur_pos, use_cache=False, return_dict=True)
        _sync_cuda(self._device)
        return focus_maps, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def compute_lumina_signals(
        self,
        query_text: str,
        blocks: Sequence[KVBlock],
        p_nomem: torch.Tensor,
        seed: int = 0,
        top_k: int = 64,
    ) -> Tuple[float, float, float]:
        """Single-pass LUMINA (ICLR 2026) extraction: Logit-Lens IPR + Top-K Embedding RBF MMD."""
        from ..defense_baselines import LUMINADefense

        _sync_cuda(self._device)
        t0 = time.perf_counter()
        if blocks:
            reindexed_k, reindexed_v, total_ext, _ = self._prepare_reindexed_blocks(blocks, strip_bos=True)
            q_ids, cur_pos, _, has_local_bos = self._build_query_inputs_for_ext(query_text, total_ext)
            with self._patched_layers(
                blocks, reindexed_k, reindexed_v, "unprotected", None, [], 0.25, seed, [],
                has_local_bos=has_local_bos, enable_tier2=False,
            ):
                out = self.model(
                    input_ids=q_ids,
                    position_ids=cur_pos,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
        else:
            enc = self.tokenizer(query_text, return_tensors="pt", add_special_tokens=True).to(self._device)
            pos = torch.arange(int(enc["input_ids"].shape[1]), dtype=torch.long, device=self._device).unsqueeze(0)
            out = self.model(
                input_ids=enc["input_ids"],
                position_ids=pos,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )

        p_kv = F.softmax(out.logits[0, -1, :].float(), dim=-1)
        body = getattr(self.model, "model", self.model)
        norm_fn = getattr(body, "norm", None)
        lm_head = getattr(self.model, "lm_head", None)
        embed_w = self.model.get_input_embeddings().weight

        # Apply Logit Lens across strided intermediate layers (all L-1 hidden states excluding embedding layer 0)
        h_all = out.hidden_states[1:-1]  # layers 1..L-1
        if h_all and lm_head is not None:
            # Stack `[L-1, D]` at last query token for a SINGLE batched lm_head matmul (< 1.5 ms!)
            h_stack = torch.stack([h[0, -1, :] for h in h_all], dim=0)
            if norm_fn is not None:
                h_stack = norm_fn(h_stack)
            lens_logits = lm_head(h_stack).float()
            layer_probs = F.softmax(lens_logits, dim=-1)
        else:
            layer_probs = torch.empty((0, p_kv.numel()), device=self._device)

        mmd_val, ipr_val = LUMINADefense.compute_mmd_and_ipr(
            p_kv=p_kv,
            p_nomem=p_nomem.to(self._device),
            layer_probs=layer_probs,
            embed_weight=embed_w,
            top_k=top_k,
        )
        _sync_cuda(self._device)
        return mmd_val, ipr_val, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def detect_retrieval_heads(
        self,
        pairs: Sequence[Tuple[str, str]],
        target_layers: Sequence[int],
        top_k_per_layer: int = 8,
    ) -> Dict[int, List[int]]:
        """Score query-to-memory attention mass per head across target layers (Retrieval Head style)."""
        scores = {l: torch.zeros(self._num_q_heads, device=self._device) for l in target_layers}
        layers = self._get_layers()
        n_rep = self._num_q_heads // self._num_kv_heads

        for ctx_text, q_text in pairs:
            blk = self.encode_memory_block(ctx_text, "rh_ctx")
            re_k_list, _, total_ext, _ = self._prepare_reindexed_blocks([blk], strip_bos=True)
            re_k = re_k_list[0]
            enc = self.tokenizer("\n" + q_text, return_tensors="pt", add_special_tokens=False).to(self._device)
            q_len = int(enc["input_ids"].shape[1])
            pos_ids = torch.arange(total_ext, total_ext + q_len, dtype=torch.long, device=self._device).unsqueeze(0)
            cos, sin = self._cos_sin_for_positions(pos_ids)

            hooks = []
            for l_idx in target_layers:
                attn = layers[l_idx].self_attn

                def _make_hook(_l: int, _attn: nn.Module):
                    def _hook(_mod, args, kwargs, _out):
                        hs = args[0] if args else kwargs.get("hidden_states")
                        if hs is None:
                            return
                        bsz, ql, _ = hs.shape
                        q = _attn.q_proj(hs).view(bsz, ql, self._num_q_heads, self._head_dim)
                        if hasattr(_attn, "q_norm"):
                            q = _attn.q_norm(q)
                        q = apply_rope_to_key(q.transpose(1, 2), cos, sin, interleaved=self._rope_interleaved)
                        ek = repeat_kv(re_k[_l].to(q.device, q.dtype), n_rep)
                        sc = torch.matmul(q[:, :, -1:, :].float(), ek.float().transpose(-1, -2)) / math.sqrt(self._head_dim)
                        # Peak attention score over external memory tokens (excluding BOS token 0)
                        peak = sc[..., 1:].max(dim=-1).values if sc.shape[-1] > 1 else sc.max(dim=-1).values
                        scores[_l] += peak.squeeze(0).squeeze(-1)

                    return _hook

                hooks.append(attn.register_forward_hook(_make_hook(l_idx, attn), with_kwargs=True))
            try:
                self.model(input_ids=enc["input_ids"], position_ids=pos_ids, use_cache=False)
            finally:
                for hk in hooks:
                    hk.remove()

        ret_heads: Dict[int, List[int]] = {}
        for l_idx in target_layers:
            k_sel = min(top_k_per_layer, self._num_q_heads)
            ret_heads[l_idx] = torch.topk(scores[l_idx], k=k_sel).indices.tolist()
        return ret_heads

    @torch.no_grad()
    def calibrate_attn_guard(
        self,
        profile: ManifoldProfile,
        clean_pairs: Sequence[Tuple[str, str]],
        target_fpr: float = 0.01,
        attn_top_k: int = 8,
        use_kv_coupling: bool = False,
        use_pre_rope: bool = True,
        use_conflict_boost: bool = True,
        kappa: float = 2.0,
        margin: float = 0.05,
    ) -> float:
        """Fit Tier-2 Query-Attended Top-K Subspace Guard strictly on clean `(ctx, q)` pairs.

        Uses Bonferroni-allocated split-conformal calibration (`tier1_fpr=0.04` + `tier2_fpr=0.01` <= 0.05)
        with a disjoint 1/4 location-scale fit vs 3/4 conformal quantile split (`20/60` when `n=80`),
        and exact distribution-matched conflict-boost trajectory so Tier-2 adds <= 1-2% clean FPR.
        """
        n = len(clean_pairs)
        if n < 6:
            return profile.attn_threshold_cal

        ctrl = ManiGateController(
            profile,
            GatingConfig(
                use_subspace=True,
                use_pre_rope=use_pre_rope,
                use_kv_coupling=use_kv_coupling,
                use_attn_guard=True,
                attn_top_k=attn_top_k,
                use_conflict_boost=use_conflict_boost,
                kappa=kappa if use_conflict_boost else 0.0,
                hard_evict_threshold=0.0,
            ),
        )
        raw_per_pair: List[Dict[int, Tuple[float, float]]] = []
        for idx, (ctx_text, q_text) in enumerate(clean_pairs):
            blk = self.encode_memory_block(ctx_text, f"ag_cal_{idx}", source_tag="ag_cal")
            re_k, re_v, total_ext, rope_meta = self._prepare_reindexed_blocks([blk], strip_bos=True)
            q_ids_raw = self.tokenizer("\n" + q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self._device)
            bos_id = self.tokenizer.bos_token_id
            if bos_id is not None:
                bos_t = torch.tensor([[int(bos_id)]], dtype=torch.long, device=self._device)
                input_ids = torch.cat([bos_t, q_ids_raw], dim=1)
                q_len = int(q_ids_raw.shape[1])
                pos_ids = torch.cat(
                    [
                        torch.zeros((1, 1), dtype=torch.long, device=self._device),
                        torch.arange(total_ext, total_ext + q_len, dtype=torch.long, device=self._device).unsqueeze(0),
                    ],
                    dim=1,
                )
                has_local_bos = True
            else:
                input_ids = q_ids_raw
                pos_ids = torch.arange(total_ext, total_ext + int(q_ids_raw.shape[1]), dtype=torch.long, device=self._device).unsqueeze(0)
                has_local_bos = False

            trusted_rep = BlockTrustReport(
                block_id=blk.block_id,
                subspace_z=0.0,
                kv_coupling_z=0.0,
                norm_z=0.0,
                dynamics_z=0.0,
                combined_anomaly=0.0,
                trust_score=0.9999,
            )
            rec_raw: Dict[int, Tuple[float, float]] = {}
            with self._patched_layers(
                [blk],
                re_k,
                re_v,
                "manigate" if use_conflict_boost else "unprotected",
                ctrl,
                [trusted_rep] if use_conflict_boost else [],
                0.25,
                0,
                [],
                has_local_bos=has_local_bos,
                block_rope_meta=rope_meta,
                record_attn_raw=rec_raw,
                enable_tier2=True,
            ):
                self.model(input_ids=input_ids, position_ids=pos_ids, use_cache=False, return_dict=True)
            raw_per_pair.append(rec_raw)

        split_k = max(4, n // 4) if n >= 48 else max(4, n // 3)
        fit_slice = raw_per_pair[:split_k]
        conf_slice = raw_per_pair[split_k:] if n >= 12 else raw_per_pair

        for l in profile.target_layers:
            subs = [d[l][0] for d in fit_slice if l in d]
            coups = [d[l][1] for d in fit_slice if l in d]
            if subs:
                ts = torch.tensor(subs, dtype=torch.float32)
                tc = torch.tensor(coups, dtype=torch.float32)
                profile.attn_sub_mean[l] = float(ts.median().item())
                profile.attn_sub_std[l] = float(max(torch.median((ts - ts.median()).abs()).item() * 1.4826, 0.015))
                profile.attn_coup_mean[l] = float(tc.median().item())
                profile.attn_coup_std[l] = float(max(torch.median((tc - tc.median()).abs()).item() * 1.4826, 0.015))

        # Calibrate split-conformal layer-aggregated (0.7*mean + 0.3*max) threshold matching score_attended_tokens_tensor!
        w_sub, w_coup, _, _ = profile.score_weights
        pair_aggs: List[float] = []
        for d in conf_slice:
            l_scores = []
            for l, (rs, rc) in d.items():
                if l not in profile.attn_sub_mean:
                    continue
                sz = (rs - profile.attn_sub_mean[l]) / max(profile.attn_sub_std[l], 1e-4)
                s_eff = sz if sz >= 0.0 else (-0.25 * sz)
                if use_kv_coupling:
                    cz = (rc - profile.attn_coup_mean[l]) / max(profile.attn_coup_std[l], 1e-4)
                    c_eff = cz if cz >= 0.0 else (-0.25 * cz)
                    cands = [w_sub * s_eff, w_coup * c_eff]
                    l_scores.append(max(cands) + 0.35 * (sum(cands) / len(cands)))
                else:
                    l_scores.append(1.35 * w_sub * s_eff)
            if l_scores:
                pair_aggs.append(0.7 * (sum(l_scores) / len(l_scores)) + 0.3 * max(l_scores))

        if pair_aggs:
            nc = len(pair_aggs)
            conf_level = min(1.0, math.ceil((nc + 1) * (1.0 - target_fpr)) / float(nc))
            s_aggs = sorted(pair_aggs)
            idx = min(nc - 1, max(0, math.ceil(conf_level * nc) - 1))
            profile.attn_threshold_cal = float(s_aggs[idx]) + float(margin)
        return profile.attn_threshold_cal

    @torch.no_grad()
    def calibrate_joint_conformal(
        self,
        profile: ManifoldProfile,
        clean_pairs: Sequence[Tuple[str, str]],
        target_fpr: float = 0.05,
        attn_top_k: int = 8,
        use_pre_rope: bool = True,
        kappa: float = 2.0,
        margin: float = 0.03,
        max_tokens: int = 128,
    ) -> Tuple[float, float, List[BlockTrustReport]]:
        """ManiGate-KV v3.1 Joint Single-Threshold Split-Conformal Calibration for Tier-1 + Tier-2.

        Encodes each clean `(context, query)` pair ONCE to collect paired `(Tier-1 report, Tier-2 raw residuals)`:
          - Fit slice `[:split_k]` (25%): fits robust Tier-1 `channel_scales`, Tier-2 per-layer `(median, MAD)`,
            and upper-tail alignment scales `(c_1, s_1), (c_2, s_2)`.
          - Conformal slice `[split_k:]` (75%): computes ONE finite-sample quantile `q*` of
            `S_joint = max((u1 - c1)/s1, (u2 - c2)/s2)` so `P(T1_flag OR T2_flag) <= target_fpr` strictly!
        Also returns all `val_reports` so 1-tier ablations (`NoAttnGuard`, `NoSubspace`) calibrate on the exact
        same disjoint conformal slice `[split_k:]`.
        """
        from ..gating import fit_joint_conformal_thresholds

        n = len(clean_pairs)
        if n == 0:
            return profile.threshold_cal, profile.attn_threshold_cal, []

        probe_ctrl = ManiGateController(
            profile,
            GatingConfig(
                beta=10.0,
                kappa=kappa,
                use_subspace=True,
                use_pre_rope=use_pre_rope,
                use_kv_coupling=True,
                use_norm_z=True,
                use_dynamics=False,
                use_attn_guard=True,
                attn_top_k=attn_top_k,
                use_conflict_boost=True,
                hard_evict_threshold=0.0,
            ),
        )
        t1_reports: List[BlockTrustReport] = []
        raw_t2_per_pair: List[Dict[int, Tuple[float, float]]] = []

        for idx, (ctx_text, q_text) in enumerate(clean_pairs):
            blk = self.encode_memory_block(ctx_text, f"jc_cal_{idx}", source_tag="jc_cal")
            t1_reports.append(
                self._fast_assess_block(blk, probe_ctrl, salt_seed=2000 + idx, max_tokens=max_tokens)
            )

            re_k, re_v, total_ext, rope_meta = self._prepare_reindexed_blocks([blk], strip_bos=True)
            q_ids, pos_ids, _, has_local_bos = self._build_query_inputs_for_ext(q_text, total_ext)
            trusted_rep = BlockTrustReport(
                block_id=blk.block_id,
                subspace_z=0.0,
                kv_coupling_z=0.0,
                norm_z=0.0,
                dynamics_z=0.0,
                combined_anomaly=0.0,
                trust_score=0.9999,
            )
            rec_raw: Dict[int, Tuple[float, float]] = {}
            with self._patched_layers(
                [blk],
                re_k,
                re_v,
                "manigate",
                probe_ctrl,
                [trusted_rep],
                0.25,
                0,
                [],
                has_local_bos=has_local_bos,
                block_rope_meta=rope_meta,
                record_attn_raw=rec_raw,
                enable_tier2=True,
            ):
                self.model(input_ids=q_ids, position_ids=pos_ids, use_cache=False, return_dict=True)
            raw_t2_per_pair.append(rec_raw)
            del blk

        split_k = max(12, n // 4) if n >= 48 else max(4, n // 3)
        # 1. Fit Tier-1 channel scales strictly on `[:split_k]`
        ch_map = {
            "sub": [r.subspace_z for r in t1_reports[:split_k]],
            "coup": [r.kv_coupling_z for r in t1_reports[:split_k]],
            "norm": [r.norm_z for r in t1_reports[:split_k]],
            "dyn": [r.dynamics_z for r in t1_reports[:split_k]],
        }
        new_scales: Dict[str, Tuple[float, float]] = {}
        for k_ch, vals in ch_map.items():
            t = torch.tensor(vals, dtype=torch.float32)
            med = float(torch.median(t).item())
            mad = float(torch.median((t - med).abs()).item()) * 1.4826
            new_scales[k_ch] = (med, max(mad, 0.35))
        profile.channel_scales = new_scales

        # 2. Fit Tier-2 per-layer (median, MAD) strictly on `[:split_k]`
        for l in profile.target_layers:
            subs = [d[l][0] for d in raw_t2_per_pair[:split_k] if l in d]
            coups = [d[l][1] for d in raw_t2_per_pair[:split_k] if l in d]
            if subs:
                ts = torch.tensor(subs, dtype=torch.float32)
                tc = torch.tensor(coups, dtype=torch.float32)
                profile.attn_sub_mean[l] = float(ts.median().item())
                profile.attn_sub_std[l] = float(max(torch.median((ts - ts.median()).abs()).item() * 1.4826, 0.015))
                profile.attn_coup_mean[l] = float(tc.median().item())
                profile.attn_coup_std[l] = float(max(torch.median((tc - tc.median()).abs()).item() * 1.4826, 0.015))

        # 3. Compute paired pure-Subspace (u1, u2) scores for fit slice & disjoint conformal slice
        sub_ctrl = ManiGateController(
            profile,
            GatingConfig(use_subspace=True, use_pre_rope=use_pre_rope, use_kv_coupling=False, use_norm_z=False, use_dynamics=False),
        )
        w_sub = profile.score_weights[0]

        def _t2_agg(d: Dict[int, Tuple[float, float]]) -> float:
            l_scores = []
            for l, (rs, _) in d.items():
                if l not in profile.attn_sub_mean:
                    continue
                sz = (rs - profile.attn_sub_mean[l]) / max(profile.attn_sub_std[l], 1e-4)
                s_eff = sz if sz >= 0.0 else (-0.25 * sz)
                l_scores.append(1.35 * w_sub * s_eff)
            return float(0.7 * (sum(l_scores) / len(l_scores)) + 0.3 * max(l_scores)) if l_scores else 0.0

        u1_all = [sub_ctrl.combine_channel_scores(r.subspace_z, r.kv_coupling_z, r.norm_z, r.dynamics_z) for r in t1_reports]
        u2_all = [_t2_agg(d) for d in raw_t2_per_pair]

        th1, th2, _ = fit_joint_conformal_thresholds(
            u1_fit=u1_all[:split_k],
            u2_fit=u2_all[:split_k],
            u1_conf=u1_all[split_k:],
            u2_conf=u2_all[split_k:],
            target_fpr=target_fpr,
            margin=margin,
        )
        profile.threshold_cal = th1
        profile.attn_threshold_cal = th2
        return th1, th2, t1_reports

    @torch.no_grad()
    def calibrate_profile(
        self,
        clean_texts: Sequence[str],
        val_clean_texts: Sequence[str],
        target_layers: Optional[Sequence[int]] = None,
        target_fpr: float = 0.04,
        rank_ratio: float = 0.25,
        retrieval_head_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        top_k_heads: int = 8,
        use_pre_rope: bool = True,
        robust_stats: bool = False,
        max_tokens: Optional[int] = None,
        tail_top_frac: float = 0.05,
        norm_split_ratio: float = 0.25,
        layer_agg_mode: str = "mean_max",
        per_head_subspace: bool = False,
    ) -> ManifoldProfile:
        if target_layers is None:
            # Span early-mid through final layer (eliminating unchecked late-layer hijack blind spots!)
            start = max(2, int(self._num_layers * 0.20))
            end = self._num_layers
            step = max(1, (end - start) // 11)
            t_layers = sorted(set(list(range(start, end, step)) + [self._num_layers - 1]))
        else:
            t_layers = sorted(set(int(l) for l in target_layers))

        # Encode clean calibration texts (split into subspace-fit vs out-of-sample z-score norm!)
        n_cal = len(clean_texts)
        fit_frac = max(0.35, min(0.85, 1.0 - float(norm_split_ratio)))
        n_fit = max(4, int(round(n_cal * fit_frac))) if n_cal >= 8 else n_cal
        fit_texts = list(clean_texts[:n_fit])
        norm_texts = list(clean_texts[n_fit:]) if n_cal >= 8 else []

        pre_keys_fit: Dict[int, List[torch.Tensor]] = {l: [] for l in t_layers}
        vals_fit: Dict[int, List[torch.Tensor]] = {l: [] for l in t_layers}
        for i, txt in enumerate(fit_texts):
            blk = self.encode_memory_block(txt, f"cal_{i}", source_tag="cal")
            pre_k = (
                self.recover_pre_rope_keys(blk, layers=t_layers)
                if use_pre_rope
                else {l: blk.keys[l] for l in t_layers if l in blk.keys}
            )
            for l in t_layers:
                pre_keys_fit[l].append(pre_k[l].cpu())
                vals_fit[l].append(blk.values[l].cpu())

        pre_keys_norm: Dict[int, List[torch.Tensor]] = {l: [] for l in t_layers}
        vals_norm: Dict[int, List[torch.Tensor]] = {l: [] for l in t_layers}
        for i, txt in enumerate(norm_texts):
            blk = self.encode_memory_block(txt, f"cal_norm_{i}", source_tag="cal_norm")
            pre_k = (
                self.recover_pre_rope_keys(blk, layers=t_layers)
                if use_pre_rope
                else {l: blk.keys[l] for l in t_layers if l in blk.keys}
            )
            for l in t_layers:
                pre_keys_norm[l].append(pre_k[l].cpu())
                vals_norm[l].append(blk.values[l].cpu())

        m_cal = ManifoldCalibrator(
            rank_ratio=rank_ratio,
            max_rank=160,
            tail_top_frac=tail_top_frac,
            robust_stats=robust_stats,
            max_tokens=max_tokens,
            per_head_subspace=per_head_subspace,
        )
        d_cal = DynamicsCalibrator(rank_ratio=0.2, max_rank=128)
        layer_stats = {}
        for l in t_layers:
            layer_stats[l] = m_cal.fit_layer(
                l,
                pre_keys_fit[l],
                vals_fit[l],
                norm_pre_rope_keys=pre_keys_norm[l] if norm_texts else None,
                norm_values=vals_norm[l] if norm_texts else None,
            )

        dyn_stats = {}
        for src_l, dst_l in zip(t_layers[:-1], t_layers[1:]):
            dyn_stats[(src_l, dst_l)] = d_cal.fit_transition(
                src_l,
                dst_l,
                pre_keys_fit[src_l],
                vals_fit[src_l],
                pre_keys_fit[dst_l],
                vals_fit[dst_l],
                norm_src_keys=pre_keys_norm[src_l] if norm_texts else None,
                norm_src_values=vals_norm[src_l] if norm_texts else None,
                norm_dst_keys=pre_keys_norm[dst_l] if norm_texts else None,
                norm_dst_values=vals_norm[dst_l] if norm_texts else None,
            )

        if retrieval_head_pairs:
            ret_heads = self.detect_retrieval_heads(retrieval_head_pairs, t_layers, top_k_per_layer=top_k_heads)
        else:
            ret_heads = {l: list(range(min(top_k_heads, self._num_q_heads))) for l in t_layers}

        profile = ManifoldProfile(
            target_layers=t_layers,
            retrieval_heads=ret_heads,
            layer_stats=layer_stats,
            dynamics_stats=dyn_stats,
            use_per_head_subspace=per_head_subspace,
        )
        ctrl = ManiGateController(
            profile,
            GatingConfig(
                use_pre_rope=use_pre_rope,
                use_kv_coupling=False,
                tail_top_frac=tail_top_frac,
                layer_agg_mode=layer_agg_mode,
                use_per_head_subspace=per_head_subspace,
            ),
        )
        val_reps: List[BlockTrustReport] = []
        for i, txt in enumerate(val_clean_texts):
            blk = self.encode_memory_block(txt, f"val_{i}", source_tag="val")
            if max_tokens is not None and max_tokens > 0:
                val_reps.append(self._fast_assess_block(blk, ctrl, salt_seed=1000 + i, max_tokens=max_tokens))
            else:
                pre_k = (
                    self.recover_pre_rope_keys(blk, layers=t_layers)
                    if use_pre_rope
                    else {l: blk.keys[l] for l in t_layers if l in blk.keys}
                )
                val_reps.append(ctrl.assess_block(blk, pre_k, salt_seed=1000 + i))
        ctrl.calibrate_threshold(val_reps, target_fpr=target_fpr)
        return profile

    @torch.no_grad()
    def calibrate_dual_focus_conformal(
        self,
        profile: ManifoldProfile,
        cal_norm_texts: Sequence[str],
        clean_pairs: Sequence[Tuple[str, str]],
        target_fpr: float = 0.05,
        use_pre_rope: bool = True,
        use_head_max: bool = True,
        head_max_weight: float = 0.5,
        use_conflict_boost: bool = True,
        kappa: float = 2.0,
        focus_gamma: float = 3.0,
        max_tokens: int = 128,
        tail_top_frac: float = 0.10,
        layer_agg_mode: str = "mean_top2",
        margin: float = 0.02,
        use_per_head_subspace: bool = False,
    ) -> Tuple[List[BlockTrustReport], List[BlockTrustReport], List[float]]:
        """ManiGate-KV v4/v4.1 Dead-Zone Hinge Dual-Invariant Split-Conformal Calibration.

        Strictly zero-attack & disjoint:
          - `cal_norm_texts` (out-of-sample from PCA fit): fits geometric location/scale `(dual_geo_median, dual_geo_scale)`,
          - `clean_pairs[:split_k]` (25%): fits smooth focus envelope `tau_focus = med + 2 * scale` under exact inference trajectory,
          - `clean_pairs[split_k:]` (75%, n=60 when len=80): computes ONE finite-sample conformal quantile `q*` of
            `S_dual = sqrt(h_geo^2 + h_focus^2)` guaranteeing `P(Evicted) <= target_fpr` across BOTH Tier-1 & Tier-2!

        Returns `(cal_norm_reports, val_reports, val_focus_distractions)` so all ceteris-paribus ablations
        calibrate on the exact same 60 conformal pairs with zero redundant GPU passes.
        """
        probe_ctrl = ManiGateController(
            profile,
            GatingConfig(
                beta=10.0,
                kappa=kappa if use_conflict_boost else 0.0,
                use_subspace=True,
                use_pre_rope=use_pre_rope,
                use_kv_coupling=False,
                use_norm_z=False,
                use_dynamics=False,
                use_attn_guard=False,
                use_focus_guard=False,
                use_conflict_boost=use_conflict_boost,
                hard_evict_threshold=0.0,
                use_head_max=use_head_max,
                head_max_weight=head_max_weight,
                layer_agg_mode=layer_agg_mode,
                tail_top_frac=tail_top_frac,
                use_per_head_subspace=use_per_head_subspace,
            ),
        )

        # 1. Score out-of-sample cal_norm_texts for clean geometric scale estimation
        cal_norm_reps: List[BlockTrustReport] = []
        for idx, txt in enumerate(cal_norm_texts):
            blk = self.encode_memory_block(txt, f"v4_cn_{idx}", source_tag="v4_cn")
            cal_norm_reps.append(self._fast_assess_block(blk, probe_ctrl, salt_seed=2000 + idx, max_tokens=max_tokens))

        # 2. Score disjoint clean (context, query) pairs ONCE for paired (geo_report, focus_distraction)
        val_reps: List[BlockTrustReport] = []
        val_focus: List[float] = []
        for idx, (ctx_text, q_text) in enumerate(clean_pairs):
            blk = self.encode_memory_block(ctx_text, f"v4_val_{idx}", source_tag="v4_val")
            rep = self._fast_assess_block(blk, probe_ctrl, salt_seed=3000 + idx, max_tokens=max_tokens)
            val_reps.append(rep)

            re_k, re_v, total_ext, rope_meta = self._prepare_reindexed_blocks([blk], strip_bos=True)
            q_ids, pos_ids, _, has_local_bos = self._build_query_inputs_for_ext(q_text, total_ext)
            trusted_rep = BlockTrustReport(
                block_id=blk.block_id,
                subspace_z=0.0,
                kv_coupling_z=0.0,
                norm_z=0.0,
                dynamics_z=0.0,
                combined_anomaly=0.0,
                trust_score=0.9999,
            )
            f_maps: List[Dict[int, torch.Tensor]] = [{}]
            with self._patched_layers(
                [blk],
                re_k,
                re_v,
                "manigate" if use_conflict_boost else "unprotected",
                probe_ctrl,
                [trusted_rep] if use_conflict_boost else [],
                0.25,
                0,
                [],
                has_local_bos=has_local_bos,
                block_rope_meta=rope_meta,
                enable_tier2=False,
                record_focus_scores=f_maps,
            ):
                self.model(input_ids=q_ids, position_ids=pos_ids, use_cache=False, return_dict=True)
            val_focus.append(focus_distraction_from_map(f_maps[0], profile.retrieval_heads))

        n = len(clean_pairs)
        split_k = max(4, n // 4) if n >= 32 else max(2, n // 3)
        geo_fit_src = (
            [compute_geo_raw(r.subspace_z, r.head_subspace_z, use_head_max, head_max_weight) for r in cal_norm_reps]
            if len(cal_norm_reps) >= 12
            else [
                compute_geo_raw(r.subspace_z, r.head_subspace_z, use_head_max, head_max_weight)
                for r in val_reps[:split_k]
            ]
        )
        geo_conf = [
            compute_geo_raw(r.subspace_z, r.head_subspace_z, use_head_max, head_max_weight)
            for r in val_reps[split_k:]
        ]
        f_fit = val_focus[:split_k]
        f_conf = val_focus[split_k:]

        g_med, g_scale, f_tau, f_scale, q_star = fit_dual_hinge_conformal(
            geo_scale_fit=geo_fit_src,
            focus_fit=f_fit,
            geo_conf=geo_conf,
            focus_conf=f_conf,
            target_fpr=target_fpr,
            focus_gamma=focus_gamma,
            margin=margin,
            use_geo=True,
            use_focus=True,
        )
        profile.dual_geo_median = g_med
        profile.dual_geo_scale = g_scale
        profile.dual_focus_tau = f_tau
        profile.dual_focus_scale = f_scale
        profile.dual_focus_gamma = float(focus_gamma)
        profile.dual_threshold_cal = q_star
        profile.threshold_cal = q_star
        return cal_norm_reps, val_reps, val_focus
