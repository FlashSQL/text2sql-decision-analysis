#!/usr/bin/env python3
"""Table 6: tool use and acquisition before Q0 (budget 10), and the Self-check numbers of Section 4.3.

Reads sec4_acquisition/judgments/acquisition.jsonl.gz (is the decision acquired before Q0?) and
sec4_acquisition/judgments/related_calls.jsonl.gz (which calls before Q0 relate to the decision; for
Self-check, whether the system's own list identifies it). Both files have one row per
(model, condition, decision_id) and join on these three fields. Writes
sec4_acquisition/tables/table6.csv and sec4_acquisition/tables/selfcheck_numbers.json.

    python sec4_acquisition/scripts/make_table6.py
    python sec4_acquisition/scripts/make_table6.py --exclude-rerun   # main rows without the 16 rerun runs

Population. The decisions left undetermined by Standard in the 1,328 analysed questions, pooled over the four
models: 484 lookup decisions (source db or document) and 1,653 clarification decisions (source user) per model,
so 1,936 and 6,612 rows per condition. Percentages are over all decisions of the group.

Related call. A call made before Q0 relates to a decision when
  * it is a PROBE or DESCRIBE call and the related-call judge links it to the decision in both of its two
    passes (prompts/judges/related_call_judge.txt), or
  * it is an ASK request that the simulated user's matcher maps to the decision.
related_lookup = some related PROBE or DESCRIBE call; related_ask = some related ASK request.

Columns. Each decision gets one outcome, assigned in this order: acquired; else no related call; else a related
call of the other kind only (lookup decisions: ASK only; clarification decisions: lookup only); else a related
call of the matching kind that did not acquire the information.
  Lookup decisions
    Lookup (related lookup or acquired)   acquired, or not acquired with a related PROBE/DESCRIBE call
    Ask only                              not acquired, related calls are ASK requests only
    Acquired                              acquired
    Related lookup (strict)               share with a related PROBE/DESCRIBE call, acquired or not (not printed
                                          in the paper; Target list: 93.4 against 94.7 in the Lookup column,
                                          because 24 acquired decisions have no related lookup)
  Clarification decisions
    Lookup only                           not acquired, related calls are PROBE/DESCRIBE calls only
    Ask (related request or acquired)     acquired, or not acquired with a related ASK request
    Acquired                              acquired
    Related request (strict)              share with a related ASK request, acquired or not (not printed)

Rerun runs. For two BEAVER questions (beaver:9 and beaver:120), the Ask-first and Target list runs of all four
models were re-run after an English-wording fix (8 runs per condition). acquisition.jsonl.gz holds the labels
judged on the reruns (its run_id names the rerun). The related-call judge was not re-run, so for these runs
related_calls.jsonl.gz holds the labels judged on the original runs (its run_id names the original run). This
affects 32 clarification decisions per condition and no lookup decision. By default the main rows use all rows,
so these 32 decisions combine the rerun's acquisition label with the original run's related-call labels; two
extra rows (variant "excluding rerun runs") drop them, which gives 6,580 clarification decisions.

Self-check numbers (Section 4.3 (1)), clarification decisions under Self-check, pooled over the four models:
identified = the system's own list identifies the decision (listed: both passes of
prompts/judges/selfcheck_list_match.txt say a list item raises it); of the identified decisions, asked = some
related ASK request; lookup only = related PROBE/DESCRIBE call and no related ASK request; no related call.
Self-check has no rerun runs.
"""
import argparse, collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec4_acquisition/judgments'
CONDS = ['Default', 'Tool-first', 'Target list', 'Ask-first']
MODELS = ['gpt-4o-2024-08-06', 'gpt-5.5-2026-04-23', 'claude-sonnet-5', 'deepseek-v4-pro']
KEY = ('model', 'condition', 'decision_id')


def load():
    acq = {tuple(r[k] for k in KEY): r for r in map(json.loads, gzip.open(J / 'acquisition.jsonl.gz', 'rt'))}
    rel = {tuple(r[k] for k in KEY): r for r in map(json.loads, gzip.open(J / 'related_calls.jsonl.gz', 'rt'))}
    assert set(acq) == set(rel), 'acquisition and related-call files do not have the same keys'
    rows = []
    for k, a in acq.items():
        r = rel[k]
        rows.append(dict(condition=a['condition'], model=a['model'], benchmark=a['benchmark'],
                         group='lookup' if a['source'] in ('db', 'document') else 'clarification',
                         acquired=bool(a['acquired']), related_lookup=r['related_lookup'],
                         related_ask=r['related_ask'], listed=r.get('listed'),
                         rerun=r['run_id'] != a['run_id']))
    return rows


def outcome(r):
    """Acquired first, then no related call, then the other kind only, then the matching kind not acquired."""
    if r['acquired']:
        return 'acquired'
    if not (r['related_lookup'] or r['related_ask']):
        return 'none'
    match = r['related_lookup'] if r['group'] == 'lookup' else r['related_ask']
    return 'matching' if match else 'other'


def pct(n, d):
    return round(100 * n / d, 1)


def cells(rows, group):
    x = [r for r in rows if r['group'] == group]
    o = collections.Counter(outcome(r) for r in x)
    strict = sum(r['related_lookup'] if group == 'lookup' else r['related_ask'] for r in x)
    # (main column: matching kind or acquired), (other kind only), (acquired), (strict share)
    return len(x), [o['matching'] + o['acquired'], o['other'], o['acquired'], strict]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exclude-rerun', action='store_true',
                    help='main rows without the decisions of the 16 rerun runs (see the docstring)')
    args = ap.parse_args()
    rows = load()
    header = ['condition', 'variant',
              'lookup decisions', 'Lookup (related lookup or acquired)', 'Ask only', 'Acquired',
              'Related lookup (strict)',
              'clarification decisions', 'Lookup only', 'Ask (related request or acquired)', 'Acquired',
              'Related request (strict)',
              'count: Lookup (related lookup or acquired)', 'count: Ask only', 'count: Acquired (lookup)',
              'count: Related lookup (strict)',
              'count: Lookup only', 'count: Ask (related request or acquired)', 'count: Acquired (clarification)',
              'count: Related request (strict)']
    out = []
    variants = [('excluding rerun runs' if args.exclude_rerun else 'all rows', args.exclude_rerun)]
    for c in CONDS:
        for name, excl in variants:
            x = [r for r in rows if r['condition'] == c and not (excl and r['rerun'])]
            out.append((c, name, x))
    if not args.exclude_rerun:
        for c in CONDS:
            if any(r['rerun'] for r in rows if r['condition'] == c):
                out.append((c, 'excluding rerun runs', [r for r in rows if r['condition'] == c and not r['rerun']]))
    tables = ROOT / 'sec4_acquisition/tables'
    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / 'table6.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for c, name, x in out:
            nl, cl = cells(x, 'lookup')
            nc, cc = cells(x, 'clarification')
            # clarification column order in the paper: Lookup only (other kind), Ask (matching or acquired), Acquired
            cc = [cc[1], cc[0], cc[2], cc[3]]
            w.writerow([c, name, nl] + [pct(v, nl) for v in cl] + [nc] + [pct(v, nc) for v in cc] + cl + cc)

    # Self-check (Section 4.3 (1))
    def selfcheck(x):
        ident = [r for r in x if r['listed']]
        asked = sum(r['related_ask'] for r in ident)
        lookup_only = sum(r['related_lookup'] and not r['related_ask'] for r in ident)
        none = sum(not (r['related_lookup'] or r['related_ask']) for r in ident)
        n = len(ident)
        return {'clarification decisions': len(x), 'identified': n, 'identified %': pct(n, len(x)),
                'of identified: asked': asked, 'of identified: asked %': pct(asked, n),
                'of identified: lookup only': lookup_only, 'of identified: lookup only %': pct(lookup_only, n),
                'of identified: no related call': none, 'of identified: no related call %': pct(none, n),
                'of identified: acquired': sum(r['acquired'] for r in ident)}
    sc = [r for r in rows if r['condition'] == 'Self-check' and r['group'] == 'clarification']
    assert not any(r['rerun'] for r in sc)
    res = {'pooled': selfcheck(sc)}
    for m in MODELS:
        res[m] = selfcheck([r for r in sc if r['model'] == m])
    json.dump(res, open(tables / 'selfcheck_numbers.json', 'w'), indent=1)
    print(open(tables / 'table6.csv').read())
    print(json.dumps(res['pooled'], indent=1))


if __name__ == '__main__':
    main()
