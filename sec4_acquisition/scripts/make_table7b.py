#!/usr/bin/env python3
"""Table 7(b): outcomes of clarification requests before Q0 under Ask-first, and the request
counts quoted in Section 4.4.

Population of Table 7(b): requests from runs whose question has at least one clarification
decision left undetermined by Standard (n_user_open > 0).

Reads sec4_acquisition/judgments/ask_requests.csv. Writes sec4_acquisition/tables/table7b.csv.

    python sec4_acquisition/scripts/make_table7b.py
"""
import collections, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = [('gpt-4o-2024-08-06', 'GPT-4o'), ('gpt-5.5-2026-04-23', 'GPT-5.5'),
          ('claude-sonnet-5', 'Sonnet 5'), ('deepseek-v4-pro', 'DeepSeek')]
OUTCOMES = [('acquired_new_user', 'New information obtained'),
            ('out_of_scope_storage', 'Redirected to the database'),
            ('no_match', 'No matching decision'),
            ('answered:input_sufficient', 'Already determined by Standard'),
            ('too_broad', 'Too broad'),
            ('answered:user_already_got', 'Repeated decision'),
            ('other', 'Other')]
OTHER = {'no_text_available', 'mapper_error', 'answered:open_dbdoc'}


def lab(label):
    label = 'no_match' if label.startswith('no_match') else label
    return 'other' if label in OTHER else label


def main():
    rows = list(csv.DictReader(open(ROOT / 'sec4_acquisition/judgments/ask_requests.csv')))
    S = [r for r in rows if int(r['n_user_open']) > 0]
    out = ROOT / 'sec4_acquisition/tables'
    out.mkdir(parents=True, exist_ok=True)
    cols = [m for m, _ in MODELS] + [None]
    data = {}
    for m in cols:
        T = [r for r in S if m is None or r['model'] == m]
        data[m] = (collections.Counter(lab(r['outcome_label']) for r in T), len(T),
                   len({(r['model'], r['item']) for r in T}))
    with open(out / 'table7b.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['outcome'] + [n for _, n in MODELS] + ['Pooled'])
        w.writerow(['Requests'] + [data[m][1] for m in cols])
        w.writerow(['Runs'] + [data[m][2] for m in cols])
        for key, name in OUTCOMES:
            w.writerow([name] + [round(100 * data[m][0][key] / data[m][1], 1) for m in cols])
    print(open(out / 'table7b.csv').read())
    print('all requests before Q0 (any question):', len(rows))


if __name__ == '__main__':
    main()
