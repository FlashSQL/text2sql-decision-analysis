#!/usr/bin/env python3
"""Section 5: Figure 4 data, Table 10, and the Section 5.1-5.3 text numbers that need no case readings.

Implementation rate = implemented / (implemented + mismatch); unresolved judgments are left out.
Information state of a decision is fixed by the Standard run of the same model and item:
  available = given by the input or acquired before Q0; missing = still undetermined at Q0.
Missing (Standard) and Stated (Specified) use the same decisions: the (model, item, decision)
pairs that are missing under Standard and resolved in both conditions.

Table 10 groups the eligible queries of each condition by the labels of their evaluated decisions.

Section 5.3 (2) pairs the Standard and Specified queries of the same model and question. Of the 5,312
(question, model) keys (1,328 questions x 4 models), 16 have no Specified query and 76 have a query that is not eligible
in at least one condition, which leaves 5,220 pairs. For each pair the common decisions are those listed
in both queries and judged implemented or mismatch in both; the change in correctly implemented
decisions is (mismatch -> implemented) minus (implemented -> mismatch) over the common decisions.
Standard and Specified are separate generations, so each pair compares two different SQL queries.

Reads  sec5_generation/judgments/implementation.jsonl.gz, sec5_generation/judgments/queries.csv
Writes sec5_generation/tables/figure4_data.csv, text_numbers.csv, table10.csv

    python sec5_generation/scripts/make_sec5.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec5_generation/judgments'
OUT = ROOT / 'sec5_generation/tables'
TYPES = ['Column', 'Value', 'Format', 'Linkage', 'Entity', 'Scope', 'Calculation', 'Output']
MODELS = ['gpt-4o-2024-08-06', 'gpt-5.5-2026-04-23', 'claude-sonnet-5', 'deepseek-v4-pro']
RESOLVED = ('implemented', 'mismatch')


def pct(a, b):
    return round(100 * a / b, 1)


def rate(labels):
    c = collections.Counter(labels)
    n = c['implemented'] + c['mismatch']
    return pct(c['implemented'], n), c['implemented'], n


def main():
    lab = {}                                   # (condition, model, item, decision_id) -> row
    for line in gzip.open(J / 'implementation.jsonl.gz', 'rt'):
        r = json.loads(line)
        lab[(r['condition'], r['model'], r['item'], r['decision_id'])] = r
    std = {k[1:]: r for k, r in lab.items() if k[0] == 'Standard'}
    spec = {k[1:]: r for k, r in lab.items() if k[0] == 'Specified'}
    both = [(std[k], spec[k]) for k in std if k in spec]

    avail = [r['label'] for r in std.values() if r['info_state'] in ('given', 'acquired')]
    paired = [(s, p) for s, p in both if s['info_state'] == 'missing'
              and s['label'] in RESOLVED and p['label'] in RESOLVED]
    OUT.mkdir(parents=True, exist_ok=True)

    # Figure 4
    fig = [dict(group='All', series='Available (Standard)', **dict(zip(('rate', 'implemented', 'judged'), rate(avail))))]
    for t in ['All'] + TYPES:
        sel = [(s, p) for s, p in paired if t == 'All' or s['type'] == t]
        for name, k in (('Missing (Standard)', 0), ('Stated (Specified)', 1)):
            fig.append(dict(group=t, series=name, **dict(zip(('rate', 'implemented', 'judged'),
                                                             rate([x[k]['label'] for x in sel])))))
    with open(OUT / 'figure4_data.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fig[0])); w.writeheader(); w.writerows(fig)

    # text numbers
    T = []
    add = lambda key, val, note: T.append(dict(key=key, value=val, note=note))  # noqa: E731
    r, a, n = rate(avail)
    add('available_standard_rate', r, f'{a}/{n} available choices implemented under Standard (5.1, "about 96%")')
    r, a, n = rate([s['label'] for s, p in paired])
    add('missing_standard_rate', r, f'{a}/{n} paired missing choices, Standard (5.1, Finding 4)')
    r, a, n = rate([p['label'] for s, p in paired])
    add('missing_specified_rate', r, f'{a}/{n} same choices, Specified (5.1, Finding 4)')
    add('specified_residual_mismatch', round(100 - 100 * a / n, 1), f'{n - a}/{n} paired choices still mismatched under Specified (5.2)')
    for t in TYPES:
        r, a, n = rate([p['label'] for s, p in paired if s['type'] == t])
        add(f'specified_rate_{t}', r, f'{a}/{n} paired missing choices of type {t}, Specified')
    for m in MODELS:
        r, a, n = rate([p['label'] for s, p in paired if s['model'] == m])
        add(f'specified_rate_{m}', r, f'{a}/{n} paired missing choices of {m}, Specified')
    g = [(s, p) for s, p in both if s['info_state'] == 'given' and s['label'] == 'mismatch' and p['label'] in RESOLVED]
    k = sum(p['label'] == 'implemented' for s, p in g)
    add('given_std_mismatch_fixed_by_specified', pct(k, len(g)), f'{k}/{len(g)} choices given by the Standard input, '
        'mismatched under Standard, implemented under Specified (5.1)')

    # Table 10: eligible queries, grouped by the labels of their evaluated choices in that condition
    tab = collections.Counter()
    Q = {}
    with open(J / 'queries.csv') as f:
        for q in csv.DictReader(f):
            Q[(q['condition'], q['model'], q['item'])] = q
            if q['eligible'] != 'True':
                continue
            labels = [lab[(q['condition'], q['model'], q['item'], d)]['label'] for d in q['decision_ids'].split(';')]
            st = 'At least one mismatch' if 'mismatch' in labels else (
                'Some unresolved' if 'unresolved' in labels else 'All implemented')
            tab[(q['condition'], st, q['ex'] == 'True', q['executed'] == 'True')] += 1
    rows = []
    for st in ('All implemented', 'At least one mismatch', 'Some unresolved'):
        row = dict(evaluated_choices=st)
        for c in ('Standard', 'Specified'):
            p = sum(v for (cc, s, ex, _), v in tab.items() if cc == c and s == st and ex)
            n = sum(v for (cc, s, _, _), v in tab.items() if cc == c and s == st)
            row[f'{c} queries'], row[f'{c} EX (%)'] = n, pct(p, n)
        rows.append(row)
    with open(OUT / 'table10.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fail = sum(v for (c, s, ex, _), v in tab.items() if c == 'Specified' and s == 'All implemented' and not ex)
    noexec = sum(v for (c, s, ex, e), v in tab.items() if c == 'Specified' and s == 'All implemented' and not ex and not e)
    add('specified_all_implemented_ex_fail', fail, 'Specified queries with all evaluated choices implemented that fail EX (5.3)')
    add('specified_all_implemented_not_executed', noexec, 'of those, queries that fail to execute (5.3)')

    # Section 5.3 (2): Standard-Specified query pairs
    keys = {(m, it) for (c, m, it) in Q}
    no_spec = sum(1 for k in keys if ('Specified',) + k not in Q)
    inel = up = up_same_ex = 0
    pairs = 0
    for m, it in keys:
        s, p = Q.get(('Standard', m, it)), Q.get(('Specified', m, it))
        if s is None or p is None:
            continue
        if s['eligible'] != 'True' or p['eligible'] != 'True':
            inel += 1
            continue
        pairs += 1
        common = set(s['decision_ids'].split(';')) & set(p['decision_ids'].split(';'))
        net = 0
        for d in common:
            a, z = lab[('Standard', m, it, d)]['label'], lab[('Specified', m, it, d)]['label']
            net += (a, z) == ('mismatch', 'implemented')
            net -= (a, z) == ('implemented', 'mismatch')
        if net > 0:
            up += 1
            up_same_ex += s['ex'] == p['ex']
    add('pair_keys', len(keys), '(question, model) keys with a Standard or Specified query: 1,328 questions x 4 models (5.3)')
    add('pair_keys_without_specified', no_spec, 'keys with no Specified query')
    add('pair_keys_not_eligible', inel, 'keys whose query is not eligible in at least one condition')
    add('query_pairs', pairs, 'Standard-Specified query pairs, same model and question, both eligible (5.3)')
    add('pairs_more_decisions_implemented', up, 'pairs where Specified implements more common decisions correctly (5.3)')
    add('pairs_more_implemented_same_ex', pct(up_same_ex, up), f'{up_same_ex}/{up} of those pairs: both pass EX or both fail EX (5.3)')
    with open(OUT / 'text_numbers.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'value', 'note']); w.writeheader(); w.writerows(T)
    for fn in ('figure4_data.csv', 'text_numbers.csv', 'table10.csv'):
        print(f'== {fn}'); print(open(OUT / fn).read())


if __name__ == '__main__':
    main()
