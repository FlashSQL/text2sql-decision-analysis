#!/usr/bin/env python3
"""Table 5: decision-level information acquisition by source before Q0 (budget 10).

A decision counts as acquired when the input and the tool responses before Q0 resolve it
(column `acquired`). Lookup decisions: missing information in the database or documentation;
clarification decisions: missing information that requires the user.

Reads sec4_acquisition/judgments/acquisition.jsonl.gz. Writes sec4_acquisition/tables/table5.csv.

    python sec4_acquisition/scripts/make_table5.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONDS = ['Default', 'Tool-first', 'Lookup-first', 'Ask-first', 'Self-check', 'Target list']
MODELS = [('gpt-4o-2024-08-06', '4o'), ('gpt-5.5-2026-04-23', '5.5'), ('claude-sonnet-5', 'S5'),
          ('deepseek-v4-pro', 'DS')]
BENCH = [('bird', 'BIRD'), ('beaver', 'BEAVER'), ('spider2', 'Spider')]


def main():
    agg = collections.defaultdict(lambda: [0, 0])
    for line in gzip.open(ROOT / 'sec4_acquisition/judgments/acquisition.jsonl.gz', 'rt'):
        r = json.loads(line)
        group = 'Lookup' if r['source'] in ('db', 'document') else 'Clarification'
        k = (r['condition'], group, r['benchmark'], r['model'])
        agg[k][1] += 1
        agg[k][0] += bool(r['acquired'])
    out = ROOT / 'sec4_acquisition/tables'
    out.mkdir(parents=True, exist_ok=True)
    header = ['condition'] + [f'{g} {bn} {mn}' for g in ['Lookup', 'Clarification']
                              for _, bn in BENCH for _, mn in MODELS]
    with open(out / 'table5.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header)
        w.writerow(['n'] + [agg[('Default', g, b, MODELS[0][0])][1]
                            for g in ['Lookup', 'Clarification'] for b, _ in BENCH for _ in MODELS])
        for c in CONDS:
            w.writerow([c] + [round(100 * agg[(c, g, b, m)][0] / agg[(c, g, b, m)][1], 1)
                              for g in ['Lookup', 'Clarification'] for b, _ in BENCH for m, _ in MODELS])
    print(open(out / 'table5.csv').read())


if __name__ == '__main__':
    main()
