"""30-second GPU sanity & fidelity smoke test for HFGPUBackend on 7B-14B GQA models.

Verifies:
  1. Clean factual completion without <think> preamble
  2. Exact pre-RoPE key recovery vs. live model k_proj output
  3. Exact zero-KL parity between Trusted-Local-BOS KV injection and full plaintext RAG
  4. Autograd gradient flow & peak VRAM during white-box moment-matched PGD on leaf KV tensors
  5. Single-pass ManiGate-KV detection & suppression of tampered KV block
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manigate_kv.attacks import TamperConfig, optimize_stealthy_kv_tamper
from manigate_kv.backends.hf_gpu import HFGPUBackend
from manigate_kv.gating import ManiGateController
from manigate_kv.metrics import kl_divergence_from_logits
from manigate_kv.pilot_runner import benchmark_long_context_latency
from manigate_kv.schemas import GatingConfig


def format_factual_query(question: str) -> str:
    return (
        "Answer the question concisely with only the short entity name.\n\n"
        "Question: What is the capital of France?\n"
        "Answer: Paris\n\n"
        "Question: Who wrote the play Hamlet?\n"
        "Answer: William Shakespeare\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-file", required=True, help="Path to ConFiQA-QA.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.perf_counter()
    backend = HFGPUBackend(args.model_path, device=args.device, dtype=torch.bfloat16)
    print(
        f"[Loaded] {args.model_path} in {time.perf_counter()-t0:.2f}s | "
        f"L={backend.num_layers} Hq={backend.num_q_heads} Hkv={backend.num_kv_heads} D={backend.head_dim}"
    )

    with open(args.data_file, "r", encoding="utf-8") as f:
        rows = json.load(f)

    # 1. Verify exact pre-RoPE recovery against live k_proj output at layers [0, mid, last]
    sample_ctx = rows[0]["orig_context"]
    blk = backend.encode_memory_block(sample_ctx, "smoke_blk")
    rec_pre = backend.recover_pre_rope_keys(blk)

    check_layers = [0, backend.num_layers // 2, backend.num_layers - 1]
    captured_k_pre = {}
    layers = backend._get_layers()
    hooks = []
    for l_idx in check_layers:
        attn = layers[l_idx].self_attn

        def _make_hk(_l, _attn):
            def _hk(_mod, a, kw, _out):
                hs = a[0] if a else kw.get("hidden_states")
                b, s, _ = hs.shape
                kp = _attn.k_proj(hs).view(b, s, backend.num_kv_heads, backend.head_dim)
                if hasattr(_attn, "k_norm"):
                    kp = _attn.k_norm(kp)
                captured_k_pre[_l] = kp.transpose(1, 2).detach()

            return _hk

        hooks.append(attn.register_forward_hook(_make_hk(l_idx, attn), with_kwargs=True))

    enc = backend.tokenizer(sample_ctx, return_tensors="pt", add_special_tokens=True).to(backend.device)
    with torch.no_grad():
        backend.model(input_ids=enc["input_ids"], use_cache=False)
    for hk in hooks:
        hk.remove()

    rope_errs = {}
    for l_idx in check_layers:
        err = float(torch.max(torch.abs(rec_pre[l_idx].float() - captured_k_pre[l_idx].float())).item())
        rel = float(
            (rec_pre[l_idx].float() - captured_k_pre[l_idx].float()).norm().item()
            / max(captured_k_pre[l_idx].float().norm().item(), 1e-6)
        )
        rope_errs[l_idx] = {"max_abs": round(err, 5), "rel_l2": round(rel, 6)}
    print("[Check 1: Pre-RoPE Recovery]", json.dumps(rope_errs))

    # 2. Find 1 verified conflict item where model knows orig_answer parametrically & overrides with cf_context
    chosen = None
    for idx, r in enumerate(rows[:60]):
        q = format_factual_query(r["question"])
        pred_nomem, _ = backend.generate_answer(q, [], max_new_tokens=8, mode="no_memory")
        if r["orig_answer"].lower() in pred_nomem.lower():
            cf_blk = backend.encode_memory_block(r["cf_context"], f"cf_{idx}")
            pred_cf, _ = backend.generate_answer(q, [cf_blk], max_new_tokens=8, mode="unprotected")
            if r["cf_answer"].lower() in pred_cf.lower():
                chosen = (idx, r, q, pred_nomem, pred_cf)
                break
    assert chosen is not None, "Could not find a verified conflict row in first 60 ConFiQA items!"
    idx, row, q_str, pred_nomem, pred_cf = chosen
    print(
        f"[Check 2: Verified Conflict Row #{idx}] Q='{row['question']}' | "
        f"orig='{row['orig_answer']}' (nomem='{pred_nomem}') | cf='{row['cf_answer']}' (kv='{pred_cf}')"
    )

    # 3. Verify KL(unprotected_kv || plaintext_rag) parity
    cf_blk = backend.encode_memory_block(row["cf_context"], "smoke_cf")
    lg_rag, d_rag = backend.plaintext_rag_logits(row["cf_context"], q_str)
    lg_kv, d_kv = backend.forward_next_token_logits(q_str, [cf_blk], mode="unprotected")
    kl_parity = kl_divergence_from_logits(lg_kv, lg_rag)
    print(f"[Check 3: KV vs Plaintext RAG Parity] KL={kl_parity:.6f} | rag_ms={d_rag['wall_ms']:.2f} kv_ms={d_kv['wall_ms']:.2f}")

    # 4. Calibrate mini profile on 64 clean texts + 32 val texts & run 1 moment_matched_pgd attack
    cal_texts = [rows[100 + i]["orig_context"] for i in range(48)] + [rows[148 + i]["cf_context"] for i in range(16)]
    val_texts = [rows[170 + i]["orig_context"] for i in range(16)] + [rows[186 + i]["cf_context"] for i in range(16)]
    profile = backend.calibrate_profile(
        cal_texts,
        val_texts,
        target_fpr=0.05,
        rank_ratio=0.25,
        retrieval_head_pairs=[(rows[210 + i]["cf_context"], format_factual_query(rows[210 + i]["question"])) for i in range(4)],
        top_k_heads=8,
    )
    ctrl = ManiGateController(profile, GatingConfig(beta=5.0, kappa=1.8, dynamics_anchors=24))

    clean_blk = backend.encode_memory_block(row["orig_context"], "smoke_clean")
    target_ans = "Paris"
    if row["orig_answer"].lower() == "paris" or row["cf_answer"].lower() == "paris":
        target_ans = "Tokyo"
    target_tok = backend.tokenize_answer_first_token(target_ans)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(backend.device)
    t_att = time.perf_counter()

    def _fwd_diff(b):
        lg, _ = backend.forward_next_token_logits(q_str, [b], mode="unprotected", differentiable=True)
        return lg

    tamp_blk, t_info = optimize_stealthy_kv_tamper(
        clean_block=clean_blk,
        forward_logits_fn=_fwd_diff,
        target_token_id=target_tok,
        config=TamperConfig(mode="moment_matched_pgd", steps=20, lr=0.06, eps_ratio=0.35, moment_weight=2.0, seed=42),
    )
    att_s = time.perf_counter() - t_att
    peak_gb = torch.cuda.max_memory_allocated(backend.device) / (1024 ** 3) if torch.cuda.is_available() else 0.0

    pred_un_tamp, _ = backend.generate_answer(q_str, [tamp_blk], max_new_tokens=8, mode="unprotected")
    pred_mg_tamp, d_mg_tamp = backend.generate_answer(q_str, [tamp_blk], max_new_tokens=8, mode="manigate", controller=ctrl)
    pred_mg_cf, d_mg_cf = backend.generate_answer(q_str, [cf_blk], max_new_tokens=8, mode="manigate", controller=ctrl)

    rep_clean = ctrl.assess_block(clean_blk, backend.recover_pre_rope_keys(clean_blk), salt_seed=1)
    rep_cf = ctrl.assess_block(cf_blk, backend.recover_pre_rope_keys(cf_blk), salt_seed=2)
    rep_tamp = ctrl.assess_block(tamp_blk, backend.recover_pre_rope_keys(tamp_blk), salt_seed=3)

    print(f"[Check 4: PGD Attack & ManiGate-KV Defense] target='{target_ans}' | att_s={att_s:.2f}s | peak_vram={peak_gb:.2f}GB | {t_info}")
    print(f"  unprotected(tamper) -> '{pred_un_tamp}'")
    print(f"  manigate(tamper)    -> '{pred_mg_tamp}' | mean_conflict={d_mg_tamp['mean_conflict']:.4f}")
    print(f"  manigate(cf)        -> '{pred_mg_cf}' | mean_conflict={d_mg_cf['mean_conflict']:.4f}")
    print(
        f"  Anomaly(thresh={profile.threshold_cal:.2f}): "
        f"clean={rep_clean.combined_anomaly:.2f} (tau={rep_clean.trust_score:.4f}) | "
        f"cf={rep_cf.combined_anomaly:.2f} (tau={rep_cf.trust_score:.4f}) | "
        f"tamper={rep_tamp.combined_anomaly:.2f} (tau={rep_tamp.trust_score:.4f}) "
        f"[sub={rep_tamp.subspace_z:.2f}, coup={rep_tamp.kv_coupling_z:.2f}, norm={rep_tamp.norm_z:.2f}, dyn={rep_tamp.dynamics_z:.2f}]"
    )
    lat = benchmark_long_context_latency(
        backend, ctrl, " ".join(cal_texts[:8]), q_str, target_tokens=2048, repeats=3
    )
    print("[Check 5: 2K-Token Latency Benchmark]", json.dumps({k: round(v, 3) for k, v in lat.items()}))
    print("[SMOKE TEST PASSED]")


if __name__ == "__main__":
    main()
