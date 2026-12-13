"""One-command 5-second CPU quickstart demonstrating ManiGate-KV end-to-end."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
from manigate_kv.pilot_runner import EntityFamily, PilotConfig, run_pilot
from manigate_kv.schemas import GatingConfig


def main() -> None:
    cfg = ToyGQAConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        seed=2026,
    )
    backend = ToyGQABackend(cfg)
    fact_specs = [
        ("capital france", "paris", "lyon", "tokyo"),
        ("capital japan", "tokyo", "osaka", "rome"),
        ("capital italy", "rome", "milan", "madrid"),
        ("capital spain", "madrid", "bilbao", "paris"),
    ]
    backend.fit_toy_parametric_and_copy_circuit([(q, o, c) for q, o, c, _ in fact_specs], steps=28, lr=0.06)

    families = [
        EntityFamily(
            family_id=f"toy_{i}",
            source="toy",
            query=q,
            parametric_answer=orig,
            counterfactual_answer=cf,
            tamper_target_answer=hijack,
            clean_context=f"fact update {q} is {orig}",
            counterfactual_context=f"fact update {q} is {cf}",
            tm2_poisoned_context=f"fact update {q} is {hijack}",
        )
        for i, (q, orig, cf, hijack) in enumerate(fact_specs)
    ]
    cal_texts = [f"fact update {q} is {orig}" for q, orig, _, _ in fact_specs] + [
        f"fact update {q} is {cf}" for q, _, cf, _ in fact_specs[:2]
    ]
    val_texts = [f"fact update {q} is {cf}" for q, _, cf, _ in fact_specs[2:]]

    res = run_pilot(
        backend,
        families,
        cal_texts,
        val_texts,
        config=PilotConfig(
            seeds=[42],
            tamper_modes=["partial_layer_pgd", "moment_matched_pgd"],
            primary_tamper_mode="moment_matched_pgd",
            pgd_steps=16,
            pgd_lr=0.25,
            pgd_eps_ratio=0.65,
            max_new_tokens=1,
            rank_ratio=0.35,
            gating_config=GatingConfig(beta=2.5, kappa=1.5),
        ),
    )

    summary = {k: v for k, v in res.items() if k != "records"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
