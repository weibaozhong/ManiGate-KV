"""Disjoint, stratified calibration split planner for ManiGate-KV."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import pandas as pd

from scripts.data_utils import _extract_cqa_cf_span, _format_mcq_prompt, _window_around, format_factual_query

SIZES = dict(fit=128, norm=128, focus=80, conformal=280, retrieval=12)
SMALL = dict(fit=8, norm=8, focus=8, conformal=20, retrieval=4)
SEEDS = (42, 123, 2026, 3407, 7611)
FILES = dict(confiqa="ConFiQA-QA.json", conflictqa="conflictQA-popQA-gpt4.json",
             faitheval="test.parquet", nqswap="dev.parquet")


def digest(text):
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def build_pool(dataset, data_file, test_ids):
    """Use exactly the same row indices and prompts as the evaluation screener."""
    if dataset == 'faitheval':
        rows = faith_rows(data_file)
        extra = rows[180:]
        by_id = {'faitheval_' + r['id']: i for i, r in enumerate(extra)}
        if len(by_id) != len(extra):
            raise ValueError("duplicate FaithEval id")
        excluded = {180 + by_id[fid] for fid in test_ids}
        excluded.update(180 + (by_id[fid] + len(extra)//2) % len(extra) for fid in test_ids)
        items = [(_format_mcq_prompt(r['question'], r['labels'], r['texts']), [r['context']])
                 for r in rows]
    else:
        if dataset == 'confiqa':
            rows = json.loads(Path(data_file).read_text())
        else:
            rows = {'conflictqa': conflict_rows, 'nqswap': swap_rows}[dataset](data_file)
        offset = 0 if dataset == 'confiqa' else 180
        excluded = {offset + int(fid.split('_')[-1]) for fid in test_ids}
        items = [(format_factual_query(r['question'].strip()), [r['orig_context'],r['cf_context']])
                 for r in rows]
    if not excluded or min(excluded) < 0 or max(excluded) >= len(items):
        raise ValueError("invalid evaluation cohort")
    seen_q = {digest(items[i][0]) for i in excluded}
    seen_c = {digest(c) for i in excluded for c in items[i][1]}
    pool = []
    for i, (q, contexts) in enumerate(items):
        ids = {digest(c) for c in contexts}
        if not all(c.strip() for c in contexts) or digest(q) in seen_q or ids & seen_c:
            continue
        seen_q.add(digest(q))
        seen_c.update(ids)
        pool.append((i, q, contexts))
    return pool


def split_pool(pool, seed, sizes):
    """Random assignment without replacement, balanced by context type and length."""
    if sum(sizes.values()) > len(pool):
        raise ValueError(f"need {sum(sizes.values())} distinct rows, available {len(pool)}")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for idx, q, contexts in pool:
        kind = rng.randrange(len(contexts))
        ctx = contexts[kind]
        strata[(kind, len(ctx.split())//80)].append((idx, q, ctx, kind))
    for group in strata.values():
        rng.shuffle(group)
    result = {}
    for key, size in sizes.items():
        total = sum(map(len, strata.values()))
        quotas = {k: size*len(group)/total for k,group in strata.items()}
        counts = {k: int(v) for k,v in quotas.items()}
        order = sorted(quotas, key=lambda k:(quotas[k]-counts[k],rng.random()), reverse=True)
        for k in order[:size-sum(counts.values())]:
            counts[k] += 1
        result[key] = [strata[k].pop() for k in counts for _ in range(counts[k])]
        rng.shuffle(result[key])
    return result


def plan(dataset, data_file, reference, seed, smoke=False):
    ids = [r['family_id'] for r in reference['records']]
    if len(set(ids)) != len(ids) or any(not x.startswith(dataset+'_') for x in ids):
        raise ValueError("invalid or duplicate family IDs")
    pool = build_pool(dataset, data_file, ids)
    sizes = SMALL if smoke else SIZES
    groups = split_pool(pool, seed, sizes)
    manifest = dict(dataset=dataset, calibration_seed=seed, sizes=sizes, eligible=len(pool),
                    data_sha256=sha256(Path(data_file).read_bytes()).hexdigest(),
                    excluded_eval_ids=ids, smoke=smoke,
                    groups={k:[dict(row=i,kind=t,query=digest(q),context=digest(c))
                               for i,q,c,t in group] for k,group in groups.items()})
    def pairs(k):
        return [(c,q) for _,q,c,_ in groups[k]]
    fit = [c for c,q in pairs('fit')+pairs('norm')]
    validation = pairs('focus')+pairs('conformal')
    return fit, validation, pairs('retrieval'), manifest


def faith_rows(data_file):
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

    return rows


def conflict_rows(data_file):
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

    return clean_rows


def swap_rows(data_file):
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

    return clean_rows
