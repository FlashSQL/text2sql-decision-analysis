#!/usr/bin/env python3
"""Section 3.3: checks of the two LLM judges.

1. Random sample: two SQL experts labeled 100 judgments of each kind without seeing the
   judge's label (stratified by judge label and benchmark, 50 per label), then resolved
   differences by discussion (column `agreed`).
2. Re-examination of 'differs' implementation labels: a second LLM judge re-read every
   first-judge 'differs' label (plus 'implements' controls); the experts judged every case
   where the second judge disagreed.

3. Effect of the corrected labels: the improvement from Standard to Specified on the decisions
   that Standard leaves missing, with and without the labels the experts changed.

Reads results/judgments/judge_validation/*.csv and results/judgments/generation/implementation.jsonl.gz.
Writes results/tables/judge_validation_counts.json.

    python3 analysis/make_judge_validation.py
"""
import csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'results/judgments/judge_validation'
OUT = ROOT / 'results/tables'


MODEL = {'4o': 'gpt-4o-2024-08-06', 'gpt55': 'gpt-5.5-2026-04-23',
         'sonnet5': 'claude-sonnet-5', 'deepseek4': 'deepseek-v4-pro'}


def improvement(recheck):
    """Standard -> Specified implementation rate on the paired missing decisions of Section 5.1,
    before and after the labels changed to 'implements' in the re-examination."""
    changed = {(r['condition'], MODEL[r['model']], r['decision_id'])
               for r in recheck if r['final'] == 'implements'}
    J = [json.loads(l) for l in gzip.open(ROOT / 'results/judgments/generation/implementation.jsonl.gz', 'rt')]
    J = [x for x in J if x['label'] in ('implemented', 'mismatch')]
    std = {(x['model'], x['decision_id']): x for x in J
           if x['condition'] == 'Standard' and x['info_state'] == 'missing'}
    spec = {(x['model'], x['decision_id']): x for x in J if x['condition'] == 'Specified'}
    keys = [k for k in std if k in spec]
    out = {'paired_missing_decisions': len(keys)}
    for name, undo in [('before_correction', True), ('after_correction', False)]:
        def ok(x):
            if undo and (x['condition'], x['model'], x['decision_id']) in changed:
                return False
            return x['label'] == 'implemented'
        s = 100 * sum(ok(std[k]) for k in keys) / len(keys)
        p = 100 * sum(ok(spec[k]) for k in keys) / len(keys)
        out[name] = dict(standard_pct=round(s, 1), specified_pct=round(p, 1), improvement_pp=round(p - s, 1))
    return out


def main():
    res = {}
    rs = list(csv.DictReader(open(D / 'random_sample.csv')))
    for kind in ['acquisition', 'implementation']:
        R = [r for r in rs if r['judgment'] == kind]
        by_label = {}
        for lab in sorted({r['judge_label'] for r in R}):
            S = [r for r in R if r['judge_label'] == lab]
            by_label[lab] = f"{sum(r['agreed'] == lab for r in S)}/{len(S)}"
        wsum = sum(float(r['weight']) for r in R)
        res[f'random_sample_{kind}'] = dict(
            rows=len(R), judge_matches_agreed=sum(r['agreed'] == r['judge_label'] for r in R),
            by_judge_label=by_label,
            reviewer1_vs_reviewer2=sum(r['reviewer1'] == r['reviewer2'] for r in R),
            population_weighted_match_pct=round(100 * sum(float(r['weight']) for r in R
                                                          if r['agreed'] == r['judge_label']) / wsum, 1))
    sj = list(csv.DictReader(open(D / 'second_judge.csv')))
    first_differs = [r for r in sj if r['is_control'] == 'False' and r['first_label'] == 'differs']
    disagree = [r for r in first_differs if r['second_label'] != 'differs']
    dr = list(csv.DictReader(open(D / 'differs_recheck.csv')))
    res['differs_recheck'] = dict(
        first_judge_differs=len(first_differs),
        second_judge_disagreed=len(disagree),
        experts_reviewed=len(dr),
        experts_agreed_independently=sum(r['resolution'] == 'agreed_initially' for r in dr),
        changed_to_implements=sum(r['final'] == 'implements' for r in dr),
        changed_to_cannot_tell=sum(r['final'] == 'cannot_tell' for r in dr),
        controls=f"{sum(r['second_label'] == 'implements' for r in sj if r['is_control'] == 'True')}"
                 f"/{sum(r['is_control'] == 'True' for r in sj)} implements")
    res['standard_to_specified_improvement'] = improvement(dr)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / 'judge_validation_counts.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
