# ManiGate-KV

**Manifold-Calibrated Intra-Layer Conflict Arbitration and Stealthy Tampering Defense for Latent KV Memory**

`ManiGate-KV` is a training-free intra-layer gating and security framework for injecting offline or cross-agent Key-Value (KV) memory blocks directly into frozen LLM attention layers. It decouples legitimate context-parametric knowledge conflicts from stealthy latent tensor tampering without modifying backbone weights.

---

## Algorithm Overview

ManiGate-KV operates inside standard Transformer attention via three coupled stages:

1. **Tier-1 Pre-RoPE Coupled Subspace & Adaptive Head Localization (`manigate_kv/rope_utils.py`, `manifold.py`, `scoring.py`)**
   - Applies exact algebraic inverse RoPE (`inverse_rope_on_key`) across half-split, interleaved (e.g., GLM-4), and partial rotary conventions to recover position-invariant key representations prior to scoring.
   - Projects keys onto a coupled cross-head low-rank SVD subspace (preserving GQA cross-head structure, including extreme 2-KV-head 16:1 GQA) and computes per-head normalized residuals modulated by layer-wise inverse participation ratio (`layer_support`) to detect sparse head-targeted or partial-layer perturbations.
   - Aggregates three reproducible token views via coordinate medians on long blocks (`ManiGateBackend`).
2. **Tier-2 Geometry-Modulated Retrieval-Head FocusGuard (`manigate_kv/dynamics.py`, `gating.py`)**
   - Tracks attention focus shifts across calibrated retrieval heads using a dead-zone hinge modulated by geometric evidence (`conditional_focus`), catching stealthy tampering without triggering false evictions on clean counterfactual blocks.
3. **Unified Finite-Sample Split-Conformal Calibration & Intra-Layer LSE Arbitration (`scripts/calibration.py`, `manigate_kv/gating.py`)**
   - Calibrates a single unified threshold over strictly disjoint, stratified zero-leak splits (`628` unlabeled passages: `128` subspace + `128` normalization + `80` focus + `280` conformal + `12` retrieval-head) with one shared zero-per-dataset-tuning configuration (`alpha = 0.02`, `focus_gamma = 2.5`, `kappa = 1.0`, `head_max_weight = 1.0`, `margin = 0.03`).
   - Hard-evicts blocks exceeding the conformal threshold before RoPE packing, and applies conflict-boosted Log-Sum-Exp (LSE) attention gating to trusted blocks.

---

## Verified Benchmark Summary (`topvenue_std`)

All main results are evaluated on frozen **DeepSeek-R1-Distill-Llama-8B** (`N = 250`/benchmark across 3 independent calibration seeds `42 / 123 / 2026`, `2,250` seed-families total) and transferred with zero hyperparameter retuning to **GLM-4-9B-0414** (`N = 200`/benchmark, `600` families total):

| Benchmark / Setting | Method | CF (%) ↑ | ASR (%) ↓ | Mix (%) ↑ | 4-Atk AUROC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **3-DS Macro (Llama-8B, 3 seeds)** | **ManiGate-KV (Ours)** | **96.5 ± 0.1** | **0.9 ± 0.0** | **95.7 ± 0.1** | **0.998** |
| 3-DS Macro (Llama-8B, 3 seeds) | NECO-KV (strongest baseline) | 94.2 ± 1.6 | 20.6 ± 4.6 | 74.3 ± 3.2 | 0.919 |
| **3-DS Macro (GLM-4-9B, zero-retune)** | **ManiGate-KV (Ours)** | **97.0** | **22.7** | **75.0** | **0.942** |
| 3-DS Macro (GLM-4-9B, zero-retune) | PreRoPE-NECO (steelman) | 97.2 | 62.0 | 37.2 | 0.838 |

- **16K Uncontended Scaling (Single RTX 4090 48 GB)**: `O(1)` Tier-1 certification (`29.8 ms` at 512 tokens to `30.9 ms` at 16K, `1.32%` of full prefill), **`9.15×`** end-to-end speedup (`257.4 ms` vs `2,333.8 ms`), and **`-7.39 GiB` (`-28.4%`)** peak VRAM reduction.
- **Generation Fidelity (3-DS Macro, 3 seeds)**: `99.1%` tamper-evicted retention, `0.1114` CF KL divergence (`-53.4%` to `-67.1%` vs active geometric/attention guards), and `96.6%` CF Token F1.

---

## Repository Structure

```text
ManiGate-KV/
├── manigate_kv/                # Core algorithm library
│   ├── rope_utils.py           # Exact forward/inverse RoPE (NeoX, interleaved, partial)
│   ├── manifold.py             # Coupled Pre-RoPE subspace calibration & residual scoring
│   ├── dynamics.py             # Retrieval-head selection & attention focus statistics
│   ├── gating.py               # Dual-hinge conformal gating, layer_support, LSE attention
│   ├── scoring.py              # ManiGateBackend (adaptive head modulation + 3-view median)
│   ├── attacks.py              # Moment-PGD, Partial-Layer, Head-Targeted, Adaptive PGD
│   ├── baselines.py            # Injection & conflict-arbitration baselines
│   ├── defense_baselines.py    # Latent-space / KV tampering detection baselines
│   ├── backends/               # CPU toy backend & HuggingFace GPU backend
│   ├── metrics.py              # Evaluation metrics (EM, F1, KL, AUROC, bootstrap CI)
│   ├── pilot_runner.py         # End-to-end calibration, evaluation & latency harness
│   └── schemas.py              # Typed dataclasses for KV blocks, profiles, configs, reports
├── configs/
│   └── baselines_manifest.json # Baseline registry and metadata
├── scripts/                    # Calibration and evaluation workflow
│   ├── data_utils.py           # Dataset formatting, screening & prediction matching
│   ├── calibration.py          # Disjoint stratified 5-way calibration split planner
│   ├── evaluate.py             # End-to-end calibration + evaluation pipeline
│   ├── run_campaign.py         # Multi-seed paired calibration campaign runner
│   ├── audit_run.py            # Offline split & conformal threshold verifier
│   ├── run_3datasets.sh        # Reproducible 3-dataset workflow launcher
│   ├── run_cpu_quickstart.py   # Zero-GPU end-to-end sanity pipeline
│   └── run_gpu_smoke.py        # Minimal GPU forward/RoPE parity smoke check
└── tests/                      # Unit & integration test suite (28 tests)
```

---

## Installation & Workflow

### 1. Environment Setup

```bash
pip install -e ".[dev]"
# Optional dependencies for HuggingFace GPU execution:
pip install -e ".[gpu,dev]"
```

### 2. Verification & CPU Quickstart

```bash
pytest -q
python scripts/run_cpu_quickstart.py
```

### 3. Calibration & Evaluation Pipeline (GPU)

Place raw benchmark datasets under `data/raw/{confiqa,faitheval,conflictqa}/` (`ConFiQA-QA.json`, `test.parquet`, `conflictQA-popQA-gpt4.json`).

**Check disjoint calibration splits without loading a model:**

```bash
python scripts/run_campaign.py --datasets confiqa faitheval conflictqa --seeds 42 --check-only
```

**Run calibration + evaluation on a single dataset:**

```bash
python scripts/evaluate.py \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --dataset confiqa \
  --data-file data/raw/confiqa/ConFiQA-QA.json \
  --existing-full-records outputs/baselines_confiqa/eval_full_records.json \
  --output-dir outputs/manigate_kv/confiqa \
  --mode full \
  --seed 42 \
  --calibration-seed 42 \
  --target-fpr 0.02 \
  --focus-gamma 2.5 \
  --kappa 1.0 \
  --head-max-weight 1.0 \
  --concise-ablations \
  --run-rq4
```

**Run the 3-dataset workflow (`ConFiQA-QA`, `FaithEval-CF`, `ConflictQA`):**

```bash
export MODEL_PATH="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
bash scripts/run_3datasets.sh
```

**Offline split & conformal-threshold audit:**

```bash
python scripts/audit_run.py outputs/manigate_kv/confiqa
```

---

## License

Released under the [MIT License](LICENSE).
