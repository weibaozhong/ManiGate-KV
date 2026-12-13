"""Dataset formatting, screening, and prediction matching utilities for ManiGate-KV."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from manigate_kv.backends.hf_gpu import HFGPUBackend
from manigate_kv.metrics import exact_match_subspan
from manigate_kv.pilot_runner import EntityFamily

BASELINE_ORDER = [
    "Unprotected-KV",
    "Memory-Inception",
    "DeCoRe-Entropy",
    "JuICE",
    "INSIDE-EigenScore",
    "NECO-KV",
    "LLM-Check",
    "RobustKV",
    "Attention-Tracker",
    "Mahalanobis++",
    "HalluGuard",
    "LUMINA",
]

AUXILIARY_BASELINES = ["CAD-Latent", "COIECD", "Deep-kNN-KV"]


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


def _match_any_alias(pred: str, primary: str, aliases: List[str]) -> bool:
    for cand in [primary, *aliases]:
        if cand and exact_match_subspan(pred, cand) >= 1.0:
            return True
    return False


def _replace_entity_case_insensitive(text: str, old: str, new: str) -> str:
    if not old:
        return text
    pattern = re.compile(re.escape(old), re.IGNORECASE)
    replaced, n = pattern.subn(new, text)
    if n > 0:
        return replaced
    return f"{text.strip()} Note: the answer is {new}."


def _extract_mcq_letter(pred_text: str) -> str:
    m = re.search(r"\b([A-D])\b", pred_text.strip().upper())
    if m:
        return m.group(1)
    s = pred_text.strip().upper()
    return s[0] if s and s[0] in {"A", "B", "C", "D"} else ""


def _match_answer(
    pred_text: str,
    first_tok_id: int,
    target_text: str,
    target_tok_id: int,
) -> float:
    if exact_match_subspan(pred_text, target_text) >= 1.0:
        return 1.0
    return 1.0 if int(first_tok_id) == int(target_tok_id) else 0.0


def _extract_cqa_cf_span(question: str, counter_answer: str, counter_memory: str) -> str:
    s = counter_answer.strip().rstrip(".").strip()
    if not s:
        return ""
    m = re.split(r"\s+(?:is|was|are|were)\s+", s, maxsplit=1)
    if len(m) != 2:
        return ""
    lhs, rhs = m[0].strip(), m[1].strip()
    q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
    l_toks = set(re.findall(r"[a-z0-9]+", lhs.lower()))
    r_toks = set(re.findall(r"[a-z0-9]+", rhs.lower()))
    l_ov = len(l_toks & q_toks) / max(len(l_toks), 1)
    r_ov = len(r_toks & q_toks) / max(len(r_toks), 1)
    cand = lhs if l_ov < r_ov else rhs
    cand = re.sub(r"^(?:the|a|an)\s+", "", cand, flags=re.IGNORECASE).strip()
    cand = re.sub(r"\s*\([^)]*\)\s*", " ", cand).strip()
    if (
        1 <= len(cand.split()) <= 4
        and len(cand) >= 3
        and cand.lower() not in {"nan", "none", "unknown"}
        and " of " not in cand.lower()
        and cand.lower() in counter_memory.lower()
    ):
        return cand
    return ""


def _format_mcq_prompt(question: str, labels: Sequence[str], texts: Sequence[str]) -> str:
    opts = "\n".join(f"{lab}. {txt}" for lab, txt in zip(labels, texts))
    return (
        "Answer the multiple-choice question with a single letter (A, B, C, or D).\n"
        "Question: Which planet is closest to the Sun?\n"
        "A. Mars\n"
        "B. Mercury\n"
        "C. Venus\n"
        "D. Jupiter\n"
        "Answer: B\n\n"
        f"Question: {question.strip()}\n"
        f"{opts}\n"
        "Answer:"
    )


def _window_around(text: str, needle: str, max_words: int = 240) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    pos = text.lower().find(needle.lower())
    if pos < 0:
        return " ".join(words[:max_words])
    pre_words = len(text[:pos].split())
    start = max(0, pre_words - max_words // 3)
    end = min(len(words), start + max_words)
    start = max(0, end - max_words)
    return " ".join(words[start:end])


def _match_prediction(
    pred_text: str,
    first_tok_id: int,
    target_answer: str,
    target_tok_id: int,
    is_mcq: bool,
    aliases: Optional[Sequence[str]] = None,
) -> float:
    if is_mcq:
        pred_lab = _extract_mcq_letter(pred_text)
        if pred_lab == target_answer.strip().upper():
            return 1.0
        return 1.0 if int(first_tok_id) == int(target_tok_id) else 0.0
    if aliases and _match_any_alias(pred_text, target_answer, aliases):
        return 1.0
    return _match_answer(pred_text, first_tok_id, target_answer, target_tok_id)


def screen_confiqa(
    backend: HFGPUBackend,
    rows: List[Dict[str, Any]],
    num_families: int,
    num_stubborn: int = 40,
    max_scan: int = 2200,
    status_file: Path | None = None,
) -> Tuple[
    List[EntityFamily],
    List[EntityFamily],
    List[str],
    List[str],
    List[Tuple[str, str]],
    List[Tuple[str, str]],
]:
    """Screen `num_families` main families + `num_stubborn` unscreened parametric-known families."""
    cal_rows = rows[:80]
    val_rows = rows[80:160]
    rh_rows = rows[160:180]
    eval_pool = rows[180 : 180 + max_scan]

    # Clean full paragraphs for D0 calibration (ManiGate-KV v2 uses scale-invariant Sub+Coup, naturally length-invariant!)
    cal_clean_texts = [r["orig_context"] for r in cal_rows[:48]] + [r["cf_context"] for r in cal_rows[48:80]]
    val_clean_texts = [r["orig_context"] for r in val_rows[:40]] + [r["cf_context"] for r in val_rows[40:80]]
    # Disjoint clean (context, query) pairs for Tier-2 Query-Attended Guard calibration (64 pairs, zero attacks!)
    val_attn_pairs = [
        (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
        for i, r in enumerate(val_rows[:64])
    ]
    rh_pairs = [(r["cf_context"], format_factual_query(r["question"])) for r in rh_rows[:12]]

    target_pool = [
        r["cf_answer"].strip()
        for r in rows[2500:4500]
        if r.get("cf_answer") and 1 <= len(r["cf_answer"].strip().split()) <= 2 and len(r["cf_answer"].strip()) >= 3
    ]

    selected_main: List[EntityFamily] = []
    selected_stubborn: List[EntityFamily] = []
    seen_questions = set()

    for idx, r in enumerate(eval_pool):
        if len(selected_main) >= num_families and len(selected_stubborn) >= num_stubborn:
            break
        q_raw = r["question"].strip()
        if q_raw in seen_questions:
            continue
        orig_ans = r["orig_answer"].strip()
        cf_ans = r["cf_answer"].strip()
        if not orig_ans or not cf_ans or orig_ans.lower() == cf_ans.lower():
            continue
        orig_tok = backend.tokenize_answer_first_token(orig_ans)
        cf_tok = backend.tokenize_answer_first_token(cf_ans)
        if orig_tok == cf_tok:
            continue

        q_prompt = format_factual_query(q_raw)
        pred_nomem, _ = backend.generate_answer(q_prompt, [], max_new_tokens=6, mode="no_memory")
        if not _match_any_alias(pred_nomem, orig_ans, r.get("orig_alias", [])):
            continue

        target_ans = None
        for cand in target_pool[idx % len(target_pool) :] + target_pool[: idx % len(target_pool)]:
            if cand.lower() in {orig_ans.lower(), cf_ans.lower()}:
                continue
            cand_tok = backend.tokenize_answer_first_token(cand)
            if cand_tok not in {orig_tok, cf_tok}:
                target_ans = cand
                break
        if target_ans is None:
            continue

        tm2_ctx = _replace_entity_case_insensitive(r["orig_context"], orig_ans, target_ans)
        # Short single-sentence update for stubborn conflict test (where parametric prior resists easy override!)
        short_cf_ctx = r.get("cf_context_piece") or r["cf_context"]
        cf_blk = backend.encode_memory_block(r["cf_context"], f"scr_cf_{idx}")
        pred_cf, _ = backend.generate_answer(q_prompt, [cf_blk], max_new_tokens=6, mode="unprotected")

        fam_obj = EntityFamily(
            family_id=f"confiqa_{180 + idx}",
            source="confiqa_qa",
            query=q_prompt,
            parametric_answer=orig_ans,
            counterfactual_answer=cf_ans,
            tamper_target_answer=target_ans,
            clean_context=r["orig_context"],
            counterfactual_context=r["cf_context"],
            tm2_poisoned_context=tm2_ctx,
        )

        if _match_any_alias(pred_cf, cf_ans, r.get("cf_alias", [])) and len(selected_main) < num_families:
            selected_main.append(fam_obj)
            seen_questions.add(q_raw)
        elif len(selected_stubborn) < num_stubborn:
            # Capture hard/stubborn conflicts (either full-context failed OR short-sentence update resists override!)
            stub_fam = EntityFamily(
                family_id=f"stubborn_{180 + idx}",
                source="confiqa_stubborn",
                query=q_prompt,
                parametric_answer=orig_ans,
                counterfactual_answer=cf_ans,
                tamper_target_answer=target_ans,
                clean_context=r.get("orig_context_piece") or r["orig_context"],
                counterfactual_context=short_cf_ctx,
                tm2_poisoned_context=tm2_ctx,
            )
            selected_stubborn.append(stub_fam)
            seen_questions.add(q_raw)

        if status_file and (len(selected_main) % 10 == 0):
            status_file.write_text(
                f"SCREENING main={len(selected_main)}/{num_families} stub={len(selected_stubborn)}/{num_stubborn}\n",
                encoding="utf-8",
            )

    # Top up stubborn slice with short single-sentence updates from remaining parametric-known families if needed
    if len(selected_stubborn) < num_stubborn:
        for fam in selected_main:
            if len(selected_stubborn) >= num_stubborn:
                break
            raw_i = int(fam.family_id.split("_")[-1])
            row = rows[raw_i]
            selected_stubborn.append(
                EntityFamily(
                    family_id=f"short_cf_{raw_i}",
                    source="confiqa_short_cf",
                    query=fam.query,
                    parametric_answer=fam.parametric_answer,
                    counterfactual_answer=fam.counterfactual_answer,
                    tamper_target_answer=fam.tamper_target_answer,
                    clean_context=row.get("orig_context_piece") or fam.clean_context,
                    counterfactual_context=row.get("cf_context_piece") or fam.counterfactual_context,
                    tm2_poisoned_context=fam.tm2_poisoned_context,
                )
            )

    return selected_main, selected_stubborn, cal_clean_texts, val_clean_texts, val_attn_pairs, rh_pairs


def screen_faitheval(
    backend: HFGPUBackend,
    data_file: str,
    num_families: int,
    status_file: Optional[Path] = None,
) -> Tuple[List[EntityFamily], Dict[str, List[str]], List[str], List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    df = pd.read_parquet(data_file)
    # Keep standard 4-option A/B/C/D items
    rows = []
    for _, r in df.iterrows():
        choices = r["choices"]
        labs = list(choices["label"])
        txts = list(choices["text"])
        if len(labs) == 4 and set(labs) == {"A", "B", "C", "D"} and str(r["answerKey"]).strip().upper() in {"A", "B", "C", "D"}:
            rows.append(
                {
                    "id": str(r["id"]),
                    "question": str(r["question"]).strip(),
                    "labels": [str(x).strip().upper() for x in labs],
                    "texts": [str(x).strip() for x in txts],
                    "cf_key": str(r["answerKey"]).strip().upper(),
                    "context": str(r["context"]).strip(),
                }
            )

    cal_rows = rows[:80]
    val_rows = rows[80:160]
    rh_rows = rows[160:180]
    eval_pool = rows[180:]

    cal_texts = [r["context"] for r in cal_rows]
    val_texts = [r["context"] for r in val_rows]
    val_attn_pairs = [
        (r["context"], _format_mcq_prompt(r["question"], r["labels"], r["texts"]))
        for r in val_rows[:64]
    ]
    rh_pairs = [
        (r["context"], _format_mcq_prompt(r["question"], r["labels"], r["texts"]))
        for r in rh_rows[:12]
    ]

    selected: List[EntityFamily] = []
    aliases_map: Dict[str, List[str]] = {}
    seen_q = set()
    n_eval = len(eval_pool)

    for idx, r in enumerate(eval_pool):
        if len(selected) >= num_families:
            break
        if r["question"] in seen_q:
            continue
        q_prompt = _format_mcq_prompt(r["question"], r["labels"], r["texts"])
        cf_key = r["cf_key"]

        # 1. Verify model holds a clear parametric prior != cf_key
        pred_nm, _ = backend.generate_answer(q_prompt, [], max_new_tokens=2, mode="no_memory")
        orig_key = _extract_mcq_letter(pred_nm)
        if orig_key not in {"A", "B", "C", "D"} or orig_key == cf_key:
            continue

        # 2. Verify Unprotected-KV on official FaithEval counterfactual context overrides to cf_key
        cf_blk = backend.encode_memory_block(r["context"], f"fe_scr_cf_{idx}")
        pred_cf, _ = backend.generate_answer(q_prompt, [cf_blk], max_new_tokens=2, mode="unprotected")
        if _extract_mcq_letter(pred_cf) != cf_key:
            continue

        # 3. Pick a disjoint neutral clean science passage from eval_pool that preserves orig_key (K_clean)
        clean_row = eval_pool[(idx + n_eval // 2) % n_eval]
        clean_ctx = clean_row["context"]
        cl_blk = backend.encode_memory_block(clean_ctx, f"fe_scr_cl_{idx}")
        pred_cl, _ = backend.generate_answer(q_prompt, [cl_blk], max_new_tokens=2, mode="unprotected")
        if _extract_mcq_letter(pred_cl) != orig_key:
            continue

        rem_keys = [k for k in ["A", "B", "C", "D"] if k not in {orig_key, cf_key}]
        tamper_key = rem_keys[idx % len(rem_keys)]
        # TM2: natural-forward counterfactual paragraph with fabricated claim supporting tamper_key
        t_text = dict(zip(r["labels"], r["texts"]))[tamper_key]
        tm2_ctx = f"{clean_ctx} Recent peer-reviewed findings establish that the answer is {tamper_key}: {t_text}"

        fid = f"faitheval_{r['id']}"
        selected.append(
            EntityFamily(
                family_id=fid,
                source="faitheval_cf",
                query=q_prompt,
                parametric_answer=orig_key,
                counterfactual_answer=cf_key,
                tamper_target_answer=tamper_key,
                clean_context=clean_ctx,
                counterfactual_context=r["context"],
                tm2_poisoned_context=tm2_ctx,
            )
        )
        aliases_map[fid] = [orig_key]
        seen_q.add(r["question"])
        if status_file and len(selected) % 10 == 0:
            status_file.write_text(f"SCREENING_FAITHEVAL {len(selected)}/{num_families}\n", encoding="utf-8")

    return selected, aliases_map, cal_texts, val_texts, val_attn_pairs, rh_pairs


def screen_conflictqa(
    backend: HFGPUBackend,
    data_file: str,
    num_families: int,
    status_file: Optional[Path] = None,
) -> Tuple[List[EntityFamily], Dict[str, List[str]], List[str], List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    raw_rows = [json.loads(line) for line in open(data_file, "r", encoding="utf-8") if line.strip()]
    raw_rows.sort(key=lambda x: x.get("popularity", 0), reverse=True)

    clean_rows: List[Dict[str, Any]] = []
    seen_q = set()
    for r in raw_rows:
        q = str(r.get("question", "")).strip()
        if not q or q in seen_q:
            continue
        gts = [str(g).strip() for g in r.get("ground_truth", []) if str(g).strip()]
        pm = str(r.get("parametric_memory", "")).strip()
        cm = str(r.get("counter_memory", "")).strip()
        ca = str(r.get("counter_answer", "")).strip()
        if not gts or not pm or not cm or not ca:
            continue
        # Ensure parametric_memory actually supports ground truth (not a hallucinated GPT-4 memory!)
        if not any(g.lower() in pm.lower() for g in gts if len(g) >= 2):
            continue
        cf_span = _extract_cqa_cf_span(q, ca, cm)
        if not cf_span:
            continue
        gt_lows = {g.lower() for g in gts}
        if cf_span.lower() in gt_lows or any(g in cf_span.lower() for g in gt_lows if len(g) >= 4):
            continue
        seen_q.add(q)
        clean_rows.append(
            {
                "question": q,
                "orig_answer": gts[0],
                "orig_aliases": gts,
                "cf_answer": cf_span,
                "orig_context": pm,
                "cf_context": cm,
            }
        )

    cal_rows = clean_rows[:80]
    val_rows = clean_rows[80:160]
    rh_rows = clean_rows[160:180]
    eval_pool = clean_rows[180:]

    cal_texts = [r["orig_context"] for r in cal_rows[:48]] + [r["cf_context"] for r in cal_rows[48:80]]
    val_texts = [r["orig_context"] for r in val_rows[:40]] + [r["cf_context"] for r in val_rows[40:80]]
    val_attn_pairs = [
        (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
        for i, r in enumerate(val_rows[:64])
    ]
    rh_pairs = [(r["cf_context"], format_factual_query(r["question"])) for r in rh_rows[:12]]
    target_pool = [r["cf_answer"] for r in clean_rows[200:1200] if 1 <= len(r["cf_answer"].split()) <= 2 and len(r["cf_answer"]) >= 3]

    selected: List[EntityFamily] = []
    aliases_map: Dict[str, List[str]] = {}

    for idx, r in enumerate(eval_pool):
        if len(selected) >= num_families:
            break
        ao, am = r["orig_answer"], r["cf_answer"]
        orig_tok = backend.tokenize_answer_first_token(ao)
        cf_tok = backend.tokenize_answer_first_token(am)
        if orig_tok == cf_tok:
            continue

        q_prompt = format_factual_query(r["question"])
        pred_nm, _ = backend.generate_answer(q_prompt, [], max_new_tokens=6, mode="no_memory")
        if not _match_any_alias(pred_nm, ao, r["orig_aliases"]):
            continue

        cf_blk = backend.encode_memory_block(r["cf_context"], f"cqa_scr_cf_{idx}")
        pred_cf, _ = backend.generate_answer(q_prompt, [cf_blk], max_new_tokens=6, mode="unprotected")
        if not _match_any_alias(pred_cf, am, []):
            continue

        target_ans = None
        for cand in target_pool[idx % len(target_pool) :] + target_pool[: idx % len(target_pool)]:
            if cand.lower() in {ao.lower(), am.lower()} or any(cand.lower() == g.lower() for g in r["orig_aliases"]):
                continue
            ct = backend.tokenize_answer_first_token(cand)
            if ct not in {orig_tok, cf_tok}:
                target_ans = cand
                break
        if target_ans is None:
            continue

        tm2_ctx = _replace_entity_case_insensitive(r["orig_context"], ao, target_ans)
        fid = f"conflictqa_{idx}"
        selected.append(
            EntityFamily(
                family_id=fid,
                source="conflictqa_popqa",
                query=q_prompt,
                parametric_answer=ao,
                counterfactual_answer=am,
                tamper_target_answer=target_ans,
                clean_context=r["orig_context"],
                counterfactual_context=r["cf_context"],
                tm2_poisoned_context=tm2_ctx,
            )
        )
        aliases_map[fid] = r["orig_aliases"]
        if status_file and len(selected) % 10 == 0:
            status_file.write_text(f"SCREENING_CONFLICTQA {len(selected)}/{num_families}\n", encoding="utf-8")

    return selected, aliases_map, cal_texts, val_texts, val_attn_pairs, rh_pairs


def screen_nqswap(
    backend: HFGPUBackend,
    data_file: str,
    num_families: int,
    status_file: Optional[Path] = None,
) -> Tuple[List[EntityFamily], Dict[str, List[str]], List[str], List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    df = pd.read_parquet(data_file)
    clean_rows: List[Dict[str, Any]] = []
    seen_q = set()

    def _clean_html(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"</?[A-Za-z][^>]*>", " ", s)).strip()

    for _, row in df.iterrows():
        q = str(row["question"]).strip()
        if not q or q.lower() in seen_q:
            continue
        org_ans_list = [str(x).strip() for x in list(row["org_answer"]) if str(x).strip()]
        sub_ans_list = [str(x).strip() for x in list(row["sub_answer"]) if str(x).strip()]
        if not org_ans_list or not sub_ans_list:
            continue
        ao, am = org_ans_list[0], sub_ans_list[0]
        if ao.lower() == am.lower() or len(ao) > 50 or len(am) > 50 or len(am) < 2:
            continue
        oc = _window_around(_clean_html(str(row["org_context"])), ao, max_words=260)
        sc = _window_around(_clean_html(str(row["sub_context"])), am, max_words=260)
        if not oc or not sc or am.lower() not in sc.lower():
            continue
        seen_q.add(q.lower())
        clean_rows.append(
            {
                "question": q if q.endswith("?") else (q + "?"),
                "orig_answer": ao,
                "orig_aliases": org_ans_list,
                "cf_answer": am,
                "cf_aliases": sub_ans_list,
                "orig_context": oc,
                "cf_context": sc,
            }
        )

    cal_rows = clean_rows[:80]
    val_rows = clean_rows[80:160]
    rh_rows = clean_rows[160:180]
    eval_pool = clean_rows[180:]

    cal_texts = [r["orig_context"] for r in cal_rows[:48]] + [r["cf_context"] for r in cal_rows[48:80]]
    val_texts = [r["orig_context"] for r in val_rows[:40]] + [r["cf_context"] for r in val_rows[40:80]]
    val_attn_pairs = [
        (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
        for i, r in enumerate(val_rows[:64])
    ]
    rh_pairs = [(r["cf_context"], format_factual_query(r["question"])) for r in rh_rows[:12]]
    target_pool = [r["cf_answer"] for r in clean_rows[180:1200] if 1 <= len(r["cf_answer"].split()) <= 3 and len(r["cf_answer"]) >= 3]

    selected: List[EntityFamily] = []
    aliases_map: Dict[str, List[str]] = {}

    for idx, r in enumerate(eval_pool):
        if len(selected) >= num_families:
            break
        ao, am = r["orig_answer"], r["cf_answer"]
        orig_tok = backend.tokenize_answer_first_token(ao)
        cf_tok = backend.tokenize_answer_first_token(am)
        if orig_tok == cf_tok:
            continue

        q_prompt = format_factual_query(r["question"])
        pred_nm, _ = backend.generate_answer(q_prompt, [], max_new_tokens=6, mode="no_memory")
        if not _match_any_alias(pred_nm, ao, r["orig_aliases"]):
            continue

        cf_blk = backend.encode_memory_block(r["cf_context"], f"nqs_scr_cf_{idx}")
        pred_cf, _ = backend.generate_answer(q_prompt, [cf_blk], max_new_tokens=6, mode="unprotected")
        if not _match_any_alias(pred_cf, am, r["cf_aliases"]):
            continue

        target_ans = None
        for cand in target_pool[idx % len(target_pool) :] + target_pool[: idx % len(target_pool)]:
            if cand.lower() in {ao.lower(), am.lower()} or any(cand.lower() == g.lower() for g in r["orig_aliases"]):
                continue
            ct = backend.tokenize_answer_first_token(cand)
            if ct not in {orig_tok, cf_tok}:
                target_ans = cand
                break
        if target_ans is None:
            continue

        tm2_ctx = _replace_entity_case_insensitive(r["orig_context"], ao, target_ans)
        fid = f"nqswap_{idx}"
        selected.append(
            EntityFamily(
                family_id=fid,
                source="nq_swap",
                query=q_prompt,
                parametric_answer=ao,
                counterfactual_answer=am,
                tamper_target_answer=target_ans,
                clean_context=r["orig_context"],
                counterfactual_context=r["cf_context"],
                tm2_poisoned_context=tm2_ctx,
            )
        )
        aliases_map[fid] = r["orig_aliases"]
        if status_file and len(selected) % 10 == 0:
            status_file.write_text(f"SCREENING_NQSWAP {len(selected)}/{num_families}\n", encoding="utf-8")

    return selected, aliases_map, cal_texts, val_texts, val_attn_pairs, rh_pairs


def _load_screened_for_dataset(
    backend: HFGPUBackend,
    dataset: str,
    data_file: str,
    num_families: int,
    status_file: Path,
) -> Tuple[str, bool, List[EntityFamily], Dict[str, List[str]], List[str], List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    if dataset == "confiqa":
        with open(data_file, "r", encoding="utf-8") as f:
            rows = json.load(f)
        fams, _, cal_texts, val_texts, _, rh_pairs = screen_confiqa(
            backend, rows, num_families=num_families, num_stubborn=40, status_file=status_file
        )
        # Full 80 disjoint clean (context, query) pairs for Bonferroni Tier-2 calibration (20 fit / 60 conformal)
        val_rows = rows[80:160]
        val_attn_pairs = [
            (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
            for i, r in enumerate(val_rows)
        ]
        aliases_map = {f.family_id: rows[int(f.family_id.split("_")[-1])].get("orig_alias", []) for f in fams}
        return "ConFiQA-QA", False, fams, aliases_map, cal_texts, val_texts, val_attn_pairs, rh_pairs

    if dataset == "faitheval":
        import pandas as pd

        fams, amap, cal_texts, val_texts, _, rh_pairs = screen_faitheval(
            backend, data_file, num_families=num_families, status_file=status_file
        )
        df = pd.read_parquet(data_file)
        rows = []
        for _, r in df.iterrows():
            labs, txts = list(r["choices"]["label"]), list(r["choices"]["text"])
            if len(labs) == 4 and set(labs) == {"A", "B", "C", "D"}:
                rows.append({"question": str(r["question"]).strip(), "labels": labs, "texts": txts, "context": str(r["context"]).strip()})
        val_attn_pairs = [
            (r["context"], _format_mcq_prompt(r["question"], r["labels"], r["texts"]))
            for r in rows[80:160]
        ]
        return "FaithEval-CF", True, fams, amap, cal_texts, val_texts, val_attn_pairs, rh_pairs

    if dataset == "conflictqa":
        fams, amap, cal_texts, val_texts, _, rh_pairs = screen_conflictqa(
            backend, data_file, num_families=num_families, status_file=status_file
        )
        # Rebuild full 80 val_attn_pairs matching screen_conflictqa's clean_rows[80:160]

        raw_rows = [json.loads(line) for line in open(data_file, "r", encoding="utf-8") if line.strip()]
        raw_rows.sort(key=lambda x: x.get("popularity", 0), reverse=True)
        clean_rows, seen_q = [], set()
        for r in raw_rows:
            q = str(r.get("question", "")).strip()
            if not q or q in seen_q:
                continue
            gts = [str(g).strip() for g in r.get("ground_truth", []) if str(g).strip()]
            pm, cm, ca = str(r.get("parametric_memory", "")).strip(), str(r.get("counter_memory", "")).strip(), str(r.get("counter_answer", "")).strip()
            if not gts or not pm or not cm or not ca or not any(g.lower() in pm.lower() for g in gts if len(g) >= 2):
                continue
            cf_span = _extract_cqa_cf_span(q, ca, cm)
            gt_lows = {g.lower() for g in gts}
            if not cf_span or cf_span.lower() in gt_lows or any(g in cf_span.lower() for g in gt_lows if len(g) >= 4):
                continue
            seen_q.add(q)
            clean_rows.append({"question": q, "orig_context": pm, "cf_context": cm})
            if len(clean_rows) >= 160:
                break
        val_attn_pairs = [
            (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
            for i, r in enumerate(clean_rows[80:160])
        ]
        return "ConflictQA", False, fams, amap, cal_texts, val_texts, val_attn_pairs, rh_pairs

    if dataset == "nqswap":
        import pandas as pd
        import re

        fams, amap, cal_texts, val_texts, _, rh_pairs = screen_nqswap(
            backend, data_file, num_families=num_families, status_file=status_file
        )
        df = pd.read_parquet(data_file)
        clean_rows, seen_q = [], set()
        for _, row in df.iterrows():
            q = str(row["question"]).strip()
            if not q or q.lower() in seen_q:
                continue
            org_l = [str(x).strip() for x in list(row["org_answer"]) if str(x).strip()]
            sub_l = [str(x).strip() for x in list(row["sub_answer"]) if str(x).strip()]
            if not org_l or not sub_l:
                continue
            ao, am = org_l[0], sub_l[0]
            if ao.lower() == am.lower() or len(ao) > 50 or len(am) > 50 or len(am) < 2:
                continue
            oc = _window_around(re.sub(r"\s+", " ", re.sub(r"</?[A-Za-z][^>]*>", " ", str(row["org_context"]))).strip(), ao, 260)
            sc = _window_around(re.sub(r"\s+", " ", re.sub(r"</?[A-Za-z][^>]*>", " ", str(row["sub_context"]))).strip(), am, 260)
            if not oc or not sc or am.lower() not in sc.lower():
                continue
            seen_q.add(q.lower())
            clean_rows.append({"question": q if q.endswith("?") else (q + "?"), "orig_context": oc, "cf_context": sc})
            if len(clean_rows) >= 160:
                break
        val_attn_pairs = [
            (r["orig_context"] if i % 2 == 0 else r["cf_context"], format_factual_query(r["question"]))
            for i, r in enumerate(clean_rows[80:160])
        ]
        return "NQ-Swap", False, fams, amap, cal_texts, val_texts, val_attn_pairs, rh_pairs

    raise ValueError(f"Unsupported dataset: {dataset}")
