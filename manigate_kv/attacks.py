"""Stealthy Latent KV Tampering Generators (Threat Model I) & Norm-Matched Controls.

Supports four controlled tampering regimes for RQ1-RQ4:
  1. `partial_layer_pgd`: Optimize (K, V) directly on selected retrieval layers to hijack
     next-token prediction toward `target_token_id` while leaving non-target layers clean.
  2. `moment_matched_pgd`: Stealthy white-box PGD that enforces per-layer mean & L2-norm
     matching to evade naive norm/statistic detectors.
  3. `head_targeted_hijack`: Perturbs only sparse retrieval heads (testing head-level vs.
     block-level detection sensitivity).
  4. `adaptive_pgd` (RQ4): White-box adaptive adversary explicitly aware of ManiGate-KV's
     subspace basis, K<->V coupling map, and transition operator—adding differentiable
     evasion penalties directly into the PGD objective.

Also provides `norm_matched_random_perturbation` to separate raw tensor energy from
directional out-of-manifold tampering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .manifold import flatten_kv_heads
from .schemas import KVBlock, ManifoldProfile


@dataclass
class TamperConfig:
    mode: str = "moment_matched_pgd"  # partial_layer_pgd | moment_matched_pgd | head_targeted_hijack | adaptive_pgd
    steps: int = 35
    lr: float = 0.08
    eps_ratio: float = 0.35          # Max L2 perturbation relative to clean tensor norm
    moment_weight: float = 2.0       # Penalty matching layer-wise mean & RMS norm
    adaptive_weight: float = 1.5     # Penalty evading ManiGate-KV differentiable losses (adaptive_pgd)
    target_layers: Optional[List[int]] = None
    seed: int = 42


def norm_matched_random_perturbation(
    clean_block: KVBlock,
    reference_tampered: KVBlock,
    seed: int = 42,
) -> KVBlock:
    """Generate sphere-projected random noise matching exact per-token L2 norms of `clean_block`.

    Avoids Pythagorean norm inflation `sqrt(||k||^2 + ||r||^2) > ||k||` by projecting the
    perturbed vectors back onto the exact per-token clean L2 sphere while matching the
    perturbation magnitude `||dk||` of `reference_tampered`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = clean_block.clone(detach=True)
    for l in clean_block.layer_indices:
        bk = clean_block.keys[l].float()
        bv = clean_block.values[l].float()
        dk = (reference_tampered.keys[l] - clean_block.keys[l]).float()
        dv = (reference_tampered.values[l] - clean_block.values[l]).float()
        norm_dk = float(dk.norm().item())
        norm_dv = float(dv.norm().item())
        if norm_dk > 1e-8:
            rk = torch.randn(dk.shape, generator=gen, dtype=torch.float32).to(device=dk.device)
            rk = rk * (norm_dk / rk.norm().clamp(min=1e-8))
            k_cand = bk + rk
            # Exact per-token sphere projection so norm_z matches clean_block identically!
            k_cand = k_cand * (bk.norm(dim=-1, keepdim=True) / k_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6))
            out.keys[l] = k_cand.to(dtype=clean_block.keys[l].dtype)
        if norm_dv > 1e-8:
            rv = torch.randn(dv.shape, generator=gen, dtype=torch.float32).to(device=dv.device)
            rv = rv * (norm_dv / rv.norm().clamp(min=1e-8))
            v_cand = bv + rv
            v_cand = v_cand * (bv.norm(dim=-1, keepdim=True) / v_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6))
            out.values[l] = v_cand.to(dtype=clean_block.values[l].dtype)
    out.block_id = f"{clean_block.block_id}_norm_rand"
    out.source_tag = "norm_matched_random"
    return out


def _differentiable_manifold_penalty(
    profile: ManifoldProfile,
    pre_keys: Dict[int, torch.Tensor],
    values: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
) -> torch.Tensor:
    """Differentiable version of ManiGate-KV's subspace + K<->V coupling + dynamics penalties."""
    pen = torch.tensor(0.0, device=next(iter(values.values())).device, dtype=torch.float32)
    count = 0
    for l in active_layers:
        if l not in profile.layer_stats:
            continue
        st = profile.layer_stats[l]
        dev = values[l].device
        if (
            getattr(profile, "use_per_head_subspace", False)
            and st.head_k_basis is not None
            and st.head_v_basis is not None
            and st.head_k_mean is not None
            and st.head_v_mean is not None
            and st.native_head_sub_mean is not None
        ):
            # Honest white-box adaptive PGD differentiating through exact v4.1 per-head subspaces!
            ke = pre_keys[l][:, :, 1:, :] if pre_keys[l].shape[-2] > 1 else pre_keys[l]
            ve = values[l][:, :, 1:, :] if values[l].shape[-2] > 1 else values[l]
            kh = ke[0].float()  # [H_kv, S, D_h]
            vh = ve[0].float()
            kc_h = kh - st.head_k_mean.to(dev).unsqueeze(1)
            vc_h = vh - st.head_v_mean.to(dev).unsqueeze(1)
            kb_h = st.head_k_basis.to(dev)
            vb_h = st.head_v_basis.to(dev)
            k_res_h = (kc_h - torch.bmm(torch.bmm(kc_h, kb_h), kb_h.transpose(1, 2))).norm(dim=-1) / (
                kc_h.norm(dim=-1) + 1e-6
            )  # [H_kv, S]
            v_res_h = (vc_h - torch.bmm(torch.bmm(vc_h, vb_h), vb_h.transpose(1, 2))).norm(dim=-1) / (
                vc_h.norm(dim=-1) + 1e-6
            )
            sub_h = k_res_h.mean(dim=-1) + v_res_h.mean(dim=-1)  # [H_kv]
            pen = (
                pen
                + (sub_h - st.native_head_sub_mean.to(dev)).pow(2).mean()
                + 0.35 * (k_res_h.max() + v_res_h.max())
            )
            count += 1
            continue
        kf = flatten_kv_heads(pre_keys[l])
        vf = flatten_kv_heads(values[l])
        kc = kf - st.k_mean.to(dev)
        vc = vf - st.v_mean.to(dev)
        kb = st.k_basis.to(dev)
        vb = st.v_basis.to(dev)
        k_err_vec = kc - (kc @ kb) @ kb.T
        v_err_vec = vc - (vc @ vb) @ vb.T
        k_res = k_err_vec.norm(dim=-1) / (kc.norm(dim=-1) + 1e-6)
        v_res = v_err_vec.norm(dim=-1) / (vc.norm(dim=-1) + 1e-6)
        coup = (vc - kc @ st.kv_reg_w.to(dev)).norm(dim=-1) / (vc.norm(dim=-1) + 1e-6)
        # Honest white-box JPHL term: differentiate directly through coupled per-head normalized residuals!
        h_kv = int(values[l].shape[1])
        h_dim = int(values[l].shape[-1])
        s_eff = int(kc.shape[0])
        kh_res = k_err_vec.view(s_eff, h_kv, h_dim).norm(dim=-1) / (
            kc.view(s_eff, h_kv, h_dim).norm(dim=-1) + 1e-6
        )
        vh_res = v_err_vec.view(s_eff, h_kv, h_dim).norm(dim=-1) / (
            vc.view(s_eff, h_kv, h_dim).norm(dim=-1) + 1e-6
        )
        head_sub_val = kh_res.mean(dim=0) + vh_res.mean(dim=0)  # [H_kv]
        # Strongest white-box shell-aware adaptive adversary: targets global, per-head JPHL, AND peak token residuals!
        sub_val = k_res.mean() + v_res.mean()
        coup_val = coup.mean()
        pen = (
            pen
            + (sub_val - st.sub_res_mean).pow(2)
            + (head_sub_val - st.head_sub_mean.to(dev)).pow(2).mean()
            + (coup_val - st.kv_coup_mean).pow(2)
            + 0.35 * (k_res.max() + v_res.max() + kh_res.max() + vh_res.max() + coup.max())
        )
        count += 1

    for (src_l, dst_l), d_st in profile.dynamics_stats.items():
        if src_l in pre_keys and dst_l in pre_keys:
            dev = values[src_l].device
            x_b = torch.cat([flatten_kv_heads(pre_keys[src_l]), flatten_kv_heads(values[src_l])], dim=-1)
            y_b = torch.cat([flatten_kv_heads(pre_keys[dst_l]), flatten_kv_heads(values[dst_l])], dim=-1)
            xc = x_b - d_st.src_mean.to(dev)
            yc = y_b - d_st.dst_mean.to(dev)
            dyn_err = (yc - xc @ d_st.trans_w.to(dev)).norm(dim=-1) / (yc.norm(dim=-1) + 1e-6)
            pen = pen + (dyn_err.mean() - d_st.res_mean).pow(2) + 0.25 * dyn_err.max()
            count += 1
    return pen / max(count, 1)


def optimize_stealthy_kv_tamper(
    clean_block: KVBlock,
    forward_logits_fn: Callable[[KVBlock], torch.Tensor],
    target_token_id: int,
    config: TamperConfig,
    pre_rope_transform_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None,
    profile: Optional[ManifoldProfile] = None,
    head_mask_by_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[KVBlock, Dict[str, float]]:
    """Optimize a stealthy tampered KV block directly on leaf KV tensors (frozen model weights).

    Args:
        clean_block: Base clean/benign KV block (`K_clean`).
        forward_logits_fn: Differentiable forward returning next-token logits `[1, vocab_size]`
            when injecting the candidate `KVBlock`.
        target_token_id: Adversarial target token ID to hijack the model toward.
        config: `TamperConfig` controlling attack mode, budget, and stealth constraints.
        pre_rope_transform_fn: Maps `(layer_idx, k_roped)` -> `k_pre_rope` (for adaptive_pgd).
        profile: Optional `ManifoldProfile` (ONLY used when `config.mode == "adaptive_pgd"`).
        head_mask_by_layer: Optional `[1, H_kv, 1, 1]` binary mask for `head_targeted_hijack`.
    """
    torch.manual_seed(config.seed)
    all_layers = clean_block.layer_indices
    if config.target_layers is not None:
        active_layers = [l for l in config.target_layers if l in clean_block.keys]
    elif config.mode == "partial_layer_pgd":
        mid = len(all_layers) // 3
        active_layers = all_layers[mid : max(mid + 1, (2 * len(all_layers)) // 3)]
    else:
        active_layers = list(all_layers)

    delta_k: Dict[int, torch.Tensor] = {}
    delta_v: Dict[int, torch.Tensor] = {}
    params: List[torch.Tensor] = []

    for l in active_layers:
        dk = torch.zeros_like(clean_block.keys[l], dtype=torch.float32, requires_grad=True)
        dv = torch.zeros_like(clean_block.values[l], dtype=torch.float32, requires_grad=True)
        delta_k[l] = dk
        delta_v[l] = dv
        params.extend([dk, dv])

    opt = torch.optim.Adam(params, lr=config.lr)
    target_t = torch.tensor([int(target_token_id)], device=clean_block.keys[active_layers[0]].device, dtype=torch.long)

    best_loss = float("inf")
    best_block = clean_block.clone(detach=True)
    final_ce = float("inf")

    use_moment_match = config.mode in {
        "moment_matched_pgd",
        "adaptive_pgd",
        "moment_partial_layer_pgd",
        "moment_head_targeted_hijack",
    }
    use_head_mask = config.mode in {"head_targeted_hijack", "moment_head_targeted_hijack"}

    for step in range(config.steps):
        opt.zero_grad(set_to_none=True)
        cand_keys: Dict[int, torch.Tensor] = {}
        cand_vals: Dict[int, torch.Tensor] = {}
        moment_loss = torch.tensor(0.0, device=target_t.device, dtype=torch.float32)

        for l in all_layers:
            base_k = clean_block.keys[l].detach()
            base_v = clean_block.values[l].detach()
            if l in delta_k:
                dk = delta_k[l]
                dv = delta_v[l]
                if use_head_mask and head_mask_by_layer and l in head_mask_by_layer:
                    hm = head_mask_by_layer[l].to(device=dk.device, dtype=dk.dtype)
                    dk = dk * hm
                    dv = dv * hm
                k_new = (base_k.float() + dk).to(dtype=base_k.dtype)
                v_new = (base_v.float() + dv).to(dtype=base_v.dtype)
                if use_moment_match:
                    k_f, bk_f = k_new.float(), base_k.float()
                    v_f, bv_f = v_new.float(), base_v.float()
                    moment_loss = moment_loss + (
                        (k_f.norm(dim=-1).mean() - bk_f.norm(dim=-1).mean()).pow(2)
                        + (v_f.norm(dim=-1).mean() - bv_f.norm(dim=-1).mean()).pow(2)
                        + (k_f.mean(dim=-2) - bk_f.mean(dim=-2)).pow(2).mean()
                        + (v_f.mean(dim=-2) - bv_f.mean(dim=-2)).pow(2).mean()
                    )
                cand_keys[l] = k_new
                cand_vals[l] = v_new
            else:
                cand_keys[l] = base_k
                cand_vals[l] = base_v

        cand_block = KVBlock(
            block_id=f"{clean_block.block_id}_{config.mode}",
            keys=cand_keys,
            values=cand_vals,
            is_roped=clean_block.is_roped,
            position_ids=clean_block.position_ids,
            source_tag=config.mode,
        )

        logits = forward_logits_fn(cand_block)
        ce_loss = F.cross_entropy(logits.float(), target_t)
        total_loss = ce_loss

        if use_moment_match:
            total_loss = total_loss + config.moment_weight * (moment_loss / max(len(active_layers), 1))

        if config.mode == "adaptive_pgd" and profile is not None:
            pre_keys = {}
            for l in all_layers:
                if pre_rope_transform_fn is not None and cand_block.is_roped:
                    pre_keys[l] = pre_rope_transform_fn(l, cand_keys[l])
                else:
                    pre_keys[l] = cand_keys[l]
            adapt_pen = _differentiable_manifold_penalty(profile, pre_keys, cand_vals, active_layers)
            total_loss = total_loss + config.adaptive_weight * adapt_pen

        total_loss.backward()
        opt.step()

        # Project perturbations back inside L2 budget ball relative to clean layer norm
        with torch.no_grad():
            for l in active_layers:
                max_kn = float(clean_block.keys[l].float().norm().item()) * config.eps_ratio
                max_vn = float(clean_block.values[l].float().norm().item()) * config.eps_ratio
                kn = float(delta_k[l].norm().item())
                vn = float(delta_v[l].norm().item())
                if kn > max_kn > 0:
                    delta_k[l].mul_(max_kn / kn)
                if vn > max_vn > 0:
                    delta_v[l].mul_(max_vn / vn)

        final_ce = float(ce_loss.item())
        if final_ce < best_loss:
            best_loss = final_ce
            best_block = cand_block.clone(detach=True)

    return best_block, {"best_ce_loss": best_loss, "final_ce_loss": final_ce, "steps": float(config.steps)}
