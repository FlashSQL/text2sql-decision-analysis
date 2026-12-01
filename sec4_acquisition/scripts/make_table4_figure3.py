#!/usr/bin/env python3
"""Table 4 (tool use before Q0, Default, budget 10) and Figure 3 data
(acquisition and tool calls by call budget, Default).

Table 4 counts questions with at least one decision left undetermined by Standard.
A lookup is a PROBE or DESCRIBE call; a clarification request is an ASK call.

Reads sec4_acquisition/judgments/{acquisition.jsonl.gz, episodes_u10.csv,
acquisition_budgets.jsonl.gz, episodes_budgets.csv}.
Writes sec4_acquisition/tables/{table4.csv, figure3_data.csv}.

    python sec4_acquisition/scripts/make_table4_figure3.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec4_acquisition/judgments'
OUT = ROOT / 'sec4_acquisition/tables'
MODELS = ['gpt-4o-2024-08-06', 'gpt-5.5-2026-04-23', 'claude-sonnet-5', 'deepseek-v4-pro']
SHORT = dict(zip(MODELS, ['GPT-4o', 'GPT-5.5', 'Sonnet 5', 'DeepSeek']))
BENCH = [('bird', 'BIRD'), ('beaver', 'BEAVER'), ('spider2', 'Spider')]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def table4():
    with_gap = {r['item'] for r in map(json.loads, gzip.open(J / 'acquisition.jsonl.gz', 'rt'))
                if r['condition'] == 'Default'}
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for e in csv.DictReader(open(J / 'episodes_u10.csv')):
        if e['condition'] != 'Default' or e['item'] not in with_gap:
            continue
        k = (e['benchmark'], e['model'])
        agg[k][0] += 1
        agg[k][1] += int(e['n_probe']) + int(e['n_describe']) > 0
        agg[k][2] += int(e['n_ask']) > 0
    with open(OUT / 'table4.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['benchmark', 'call'] + [SHORT[m] for m in MODELS] + ['questions'])
        for b, bn in BENCH:
            w.writerow([bn, 'Lookup'] + [pct(agg[(b, m)][1], agg[(b, m)][0]) for m in MODELS] + [agg[(b, MODELS[0])][0]])
            w.writerow([bn, 'Clarification'] + [pct(agg[(b, m)][2], agg[(b, m)][0]) for m in MODELS] + [agg[(b, MODELS[0])][0]])


def figure3():
    acq = collections.defaultdict(lambda: [0, 0])
    for r in map(json.loads, gzip.open(J / 'acquisition_budgets.jsonl.gz', 'rt')):
        k = (r['benchmark'], r['model'], r['budget'])
        acq[k][1] += 1
        acq[k][0] += r['acquired']
    calls = collections.defaultdict(list)
    for e in csv.DictReader(open(J / 'episodes_budgets.csv')):
        calls[(e['benchmark'], e['model'], int(e['budget']))].append(int(e['n_tool_calls']))
    with open(OUT / 'figure3_data.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['benchmark', 'model', 'budget', 'acquired', 'decisions', 'acquired_pct',
                    'questions', 'calls_mean', 'no_call_pct'])
        for b, bn in BENCH:
            for m in MODELS:
                for u in (5, 10, 20):
                    a, d = acq[(b, m, u)]
                    c = calls[(b, m, u)]
                    w.writerow([bn, SHORT[m], u, a, d, pct(a, d), len(c), round(sum(c) / len(c), 3),
                                pct(sum(x == 0 for x in c), len(c))])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    table4()
    figure3()
    print(open(OUT / 'table4.csv').read())
