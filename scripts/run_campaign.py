"""Run paired calibration seeds without changing the evaluation seed."""
import argparse
import json
from pathlib import Path
import statistics as stats
import subprocess
import sys
from datetime import datetime

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from scripts.calibration import FILES, SEEDS, plan
from scripts.audit_run import audit


def aggregate(runs):
    summary = {}
    for dataset, reports in runs.items():
        metrics = {}
        for name in reports[0]["behavior_master"]:
            metrics[name] = {}
            for key in ("balanced_contract_acc", "cf_override", "clean_retention", "tamper_asr",
                        "mixed_joint_success", "tamper_retention"):
                values = [x["behavior_master"][name][key] for x in reports]
                metrics[name][key] = dict(mean=stats.mean(values),
                                          sd=stats.stdev(values) if len(values)>1 else None,
                                          per_seed=values)
        summary[dataset] = dict(seeds=[r["meta"]["calibration_seed"] for r in reports],
                                metrics=metrics)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=list(FILES), default=list(FILES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--mode", choices=["full", "baseline", "fixed-head", "single-view", "plain-focus"], default="full")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        ap.error("duplicate dataset or seed")
    root = HERE
    jobs = []
    for dataset in args.datasets:
        file = root/"data"/"raw"/dataset/FILES[dataset]
        previous = root/"outputs"/f"baselines_{dataset}"/"eval_full_records.json"
        ref = json.loads(previous.read_text())
        for seed in args.seeds:
            manifest = plan(dataset, file, ref, seed)[-1]
            for field in ("query", "context", "row"):
                items = [row[field] for group in manifest["groups"].values() for row in group]
                if len(set(items)) != len(items):
                    raise ValueError("duplicate " + field)
            print(dataset, seed, manifest["eligible"], manifest["sizes"], flush=True)
            jobs.append((dataset, seed, file, previous))
    if args.check_only:
        return
    out = (args.out or HERE/"outputs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    runs = {}
    for dataset, seed, file, previous in jobs:
        key = f"{dataset}-s{seed}"
        target = out/key
        cmd = [sys.executable, "-Bu", str(HERE/"scripts"/"evaluate.py"),
               "--model-path", args.model, "--dataset", dataset, "--data-file", str(file),
               "--existing-full-records", str(previous), "--output-dir", str(target),
               "--mode", args.mode, "--seed", "42", "--calibration-seed", str(seed),
               "--target-fpr", "0.02", "--kappa", "1", "--focus-gamma", "2.5",
               "--head-max-weight", "1", "--concise-ablations"]
        print("Running", key, target, flush=True)
        with (out/(key+".log")).open("x") as log:
            subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)
        (target/"audit.json").write_text(json.dumps(audit(target),indent=2))
        report = json.loads((target/"eval_summary.json").read_text())
        if report["meta"]["smoke"] or report["meta"]["calibration_seed"] != seed:
            raise ValueError("invalid result metadata")
        runs.setdefault(dataset, []).append(report)
        temp = out/"summary.tmp"
        temp.write_text(json.dumps(aggregate(runs), indent=2, allow_nan=False))
        temp.replace(out/"summary.json")
    (out/"COMPLETE").write_text(f"{len(jobs)} completed runs\n")


if __name__ == "__main__":
    main()
