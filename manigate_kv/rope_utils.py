"""Exact RoPE forward and inverse rotation utilities for pre-RoPE KV recovery.

Inspired by Block-Attention's `apply_pkv_rerotary_position_embeddings`, enabling
position-independent pre-RoPE spectral analysis and re-indexing of cached keys.
"""

from __future__ import annotations

from typing import Tuple

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input (Llama / Qwen NeoX half-split convention)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Rotates interleaved even/odd pairs (GLM-4 / ChatGLM / RoFormer convention)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _prepare_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    interleaved: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    cos_u = cos.unsqueeze(unsqueeze_dim).to(device=device, dtype=dtype)
    sin_u = sin.unsqueeze(unsqueeze_dim).to(device=device, dtype=dtype)
    if interleaved:
        cos_u = cos_u[..., : cos_u.shape[-1] // 2].repeat_interleave(2, dim=-1)
        sin_u = sin_u[..., : sin_u.shape[-1] // 2].repeat_interleave(2, dim=-1)
    return cos_u, sin_u, int(cos_u.shape[-1])


def compute_rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float = 10000.0,
    inv_freq: torch.Tensor | None = None,
    attention_scaling: float = 1.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(cos, sin)` of shape `[batch, seq_len, head_dim]` matching HuggingFace RoPE."""
    if device is None:
        device = position_ids.device
    if inv_freq is None:
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
    else:
        inv_freq = inv_freq.to(device=device, dtype=torch.float32)

    pos = position_ids.to(device=device, dtype=torch.float32)
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    # [batch, seq_len, head_dim // 2]
    freqs = torch.einsum("bs,d->bsd", pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * attention_scaling
    sin = emb.sin() * attention_scaling
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def apply_rope_to_key(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
) -> torch.Tensor:
    """Apply forward RoPE rotation to keys `[B, H, S, D]` (supports full/partial & NeoX/interleaved)."""
    cos_u, sin_u, rotary_dim = _prepare_cos_sin(cos, sin, unsqueeze_dim, k.device, k.dtype, interleaved)
    rot_fn = rotate_half_interleaved if interleaved else rotate_half
    if rotary_dim < k.shape[-1]:
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        k_embed = (k_rot * cos_u) + (rot_fn(k_rot) * sin_u)
        return torch.cat((k_embed, k_pass), dim=-1)
    return (k * cos_u) + (rot_fn(k) * sin_u)


def inverse_rope_on_key(
    k_roped: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
) -> torch.Tensor:
    """Exact algebraic inverse of RoPE rotation: R(-theta) = (cos, -sin).

    Because R(theta) is block-orthogonal with 2x2 rotation blocks (and identity on unrotated
    dimensions when partial_rotary_factor < 1), R(theta)^{-1} x_rot = x_rot * cos - rot_fn(x_rot) * sin.
    """
    cos_u, sin_u, rotary_dim = _prepare_cos_sin(cos, sin, unsqueeze_dim, k_roped.device, k_roped.dtype, interleaved)
    rot_fn = rotate_half_interleaved if interleaved else rotate_half
    if rotary_dim < k_roped.shape[-1]:
        k_rot, k_pass = k_roped[..., :rotary_dim], k_roped[..., rotary_dim:]
        k_pre = (k_rot * cos_u) - (rot_fn(k_rot) * sin_u)
        return torch.cat((k_pre, k_pass), dim=-1)
    return (k_roped * cos_u) - (rot_fn(k_roped) * sin_u)


def reindex_rope_key(
    k_roped: torch.Tensor,
    old_cos: torch.Tensor,
    old_sin: torch.Tensor,
    new_cos: torch.Tensor,
    new_sin: torch.Tensor,
    interleaved: bool = False,
) -> torch.Tensor:
    """Strip old RoPE positions and apply new global RoPE positions in float32 precision."""
    orig_dtype = k_roped.dtype
    k_pre = inverse_rope_on_key(k_roped.float(), old_cos.float(), old_sin.float(), interleaved=interleaved)
    k_new = apply_rope_to_key(k_pre, new_cos.float(), new_sin.float(), interleaved=interleaved)
    return k_new.to(dtype=orig_dtype)
