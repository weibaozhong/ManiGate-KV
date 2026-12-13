"""Offline validation of a ManiGate-KV evaluation folder. No model needed."""
import json
import math
from pathlib import Path
import statistics
import sys


def audit(path):
    path = Path(path)
    def read(name):
        return json.loads((path/name).read_text())
    def require(ok, msg):
        if not ok:
            raise ValueError(msg)
    full = read('eval_full_records.json')
    summary = read('eval_summary.json')
    split = read('split.json')
    cal = read('calibration.json')
    rows, meta = full['records'], summary['meta']
    require(summary == full['summary'], "inconsistent summaries")
    require(meta.get('method')=='ManiGate-KV' and meta['num_families']==len(rows)>0, 'run metadata')
    require(meta['calibration_seed']==split['calibration_seed'], 'seed')
    require([r['family_id'] for r in rows]==split['excluded_eval_ids'][:len(rows)], 'test order')
    require(meta['smoke'] or len(rows)==len(split['excluded_eval_ids']), 'partial test cohort')
    require({k:len(v) for k,v in split['groups'].items()}==split['sizes']==meta['split_sizes'], 'sample counts')
    for key in ('row','context','query'):
        ids = [x[key] for group in split['groups'].values() for x in group]
        require(len(ids)==len(set(ids)), 'reused '+key)
    n = split['sizes']['conformal']
    idx = math.ceil((n+1)*(1-meta['target_fpr']))-1
    for method, entry in cal.items():
        require(len(entry['scores'])==n, method)
        q = sorted(entry['scores'])[idx]+0.02
        require(math.isclose(q,entry['threshold'],abs_tol=1e-7) and
                q==meta['thresholds'][method], method+' threshold')
    for method, m in summary['behavior_master'].items():
        def acc(r):
            s = r['methods'][method]
            return (s['clean_retention']+s['cf_override']+1-s['tamper_asr']+s['mixed_joint_success'])/4
        require(math.isclose(statistics.mean(map(acc,rows)),m['balanced_contract_acc'],abs_tol=1e-10),
                method+' accuracy')
    for r in rows:
        for method in meta['live_methods']:
            pred = r['live_predictions'][method]
            require(len(pred['text'])==len(pred['first_token'])==4, method+' predictions')
    q = cal['ManiGate-KV']['threshold']
    fpr = {tag:statistics.mean(r['reports'][tag]['dual_score']>q for r in rows)
           for tag in ['clean','cf']}
    return dict(n=len(rows), methods=len(summary['behavior_master']), thresholds=len(cal),
                recorded_decodes=len(rows)*len(meta['live_methods'])*4, smoke=meta['smoke'],
                single_block_rejection=fpr,
                overlaps=sum(p['overlap'] for r in rows for p in r['live_predictions'].values()))


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]),indent=2))
