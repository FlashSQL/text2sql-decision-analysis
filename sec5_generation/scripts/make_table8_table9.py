#!/usr/bin/env python3
"""Section 5.1 (2) and (3): Table 8, Table 9 and their text numbers.

Decision set. A decision enters when all four models have a Standard record for it, every record has
info_state = missing (no sufficient information before Q0), and every record is judged implemented or
mismatch. This gives 1,779 decisions. Each one has a choice category (choice_category.csv):
  direct_reading            the wording of the question suggests the annotated choice
  extra_processing          the gold SQL performs an operation the question does not mention
  multiple_interpretations  the question allows several similarly plausible choices

Table 8 pools the four models over (decision, model) pairs judged implemented or mismatch under both
Standard and Specified. Of the 7,116 pairs of the 1,779 decisions, 146 have no such Specified label
(the Specified judgment is unresolved, the decision is not evaluated in that Specified query, or the
Specified query has no row), which leaves 6,970 pairs. 18 decisions lose all four of their pairs this
way, so Table 8 covers 1,761 decisions; the 'decisions' column counts those.

Table 9 uses all 1,779 decisions and the Standard labels only. It groups each decision by whether the
four models make the same choice for it (cross_model_choice.csv). The grouping rule, applied to the
released fields and checked against the stored column:
  1-3 models implement the annotated choice     -> different choices (the judged labels already differ)
  4 models implement it, no accepted alternative -> same choice
  4 models implement it and accepted alternatives exist, or 0 models implement it
                                                -> an LLM reader compared the four SQL queries:
      reader disagrees with the judge for some model (4 implemented) -> same if the reader saw one shared choice
      a model's choice cannot be read from its SQL                    -> not identified (excluded)
      otherwise                                                       -> same if one shared choice, else different
Rate = implemented (model, decision) pairs / (4 x decisions), with the original judge labels.

Reads  sec5_generation/judgments/implementation.jsonl.gz, choice_category.csv, cross_model_choice.csv
Writes sec5_generation/tables/table8.csv, table9.csv, table8_table9_numbers.json

    python sec5_generation/scripts/make_table8_table9.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec5_generation/judgments'
OUT = ROOT / 'sec5_generation/tables'
RES = ('implemented', 'mismatch')
CATS = [('direct_reading', 'Direct reading'), ('extra_processing', 'Extra processing'),
        ('multiple_interpretations', 'Multiple interpretations')]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def main():
    lab = collections.defaultdict(dict)          # decision_id -> {(condition, model): record}
    for line in gzip.open(J / 'implementation.jsonl.gz', 'rt'):
        r = json.loads(line)
        lab[r['decision_id']][(r['condition'], r['model'])] = r
    cat = {r['decision_id']: r for r in csv.DictReader(open(J / 'choice_category.csv'))}
    cmc = {r['decision_id']: r for r in csv.DictReader(open(J / 'cross_model_choice.csv'))}
    N = {}

    # decision set
    def std_recs(d):
        return [v for (c, _), v in lab[d].items() if c == 'Standard']
    all_missing = [d for d in lab if len(std_recs(d)) == 4 and all(v['info_state'] == 'missing' for v in std_recs(d))]
    dec = sorted(d for d in all_missing if all(v['label'] in RES for v in std_recs(d)))
    assert set(dec) == set(cat) == set(cmc), 'label files do not match the decision set'
    N['decisions_all_four_models_missing'] = len(all_missing)
    N['decisions_all_four_missing_and_judged'] = len(dec)
    two = [d for d in dec if cat[d]['second_reading_category']]
    N['choice_category_second_reading'] = {
        'decisions': len(two), 'same_category': sum(cat[d]['second_reading_category'] == cat[d]['category'] for d in two)}

    # ---- Table 8
    pairs, dropped = [], collections.Counter()
    for d in dec:
        for (c, m), s in lab[d].items():
            if c != 'Standard':
                continue
            p = lab[d].get(('Specified', m))
            if p and p['label'] in RES:
                pairs.append((d, m, s['label'], p['label']))
            else:
                dropped['Specified label unresolved' if p else 'no Specified label'] += 1
    kept = {d for d, *_ in pairs}
    N['decision_model_pairs'] = 4 * len(dec)
    N['pairs_judged_in_both_conditions'] = len(pairs)
    N['pairs_dropped'] = dict(dropped)
    N['decisions_with_pairs'] = len(kept)
    N['decisions_without_any_pair'] = len(dec) - len(kept)
    rows = []
    tot_mis = sum(s == 'mismatch' for *_, s, _ in pairs)
    groups = [({k}, name) for k, name in CATS] + [
        ({'extra_processing', 'multiple_interpretations'}, 'Extra processing + Multiple interpretations'),
        ({k for k, _ in CATS}, 'All')]
    for keys, name in groups:
        g = [x for x in pairs if cat[x[0]]['category'] in keys]
        n = len(g)
        si = sum(s == 'implemented' for _, _, s, _ in g)
        pi = sum(p == 'implemented' for *_, p in g)
        mis = n - si
        rows.append({'choice_category': name, 'decisions': len({x[0] for x in g}), 'pairs': n,
                     'share_of_pairs (%)': pct(n, len(pairs)), 'standard_implemented': si, 'Standard (%)': pct(si, n),
                     'specified_implemented': pi, 'Specified (%)': pct(pi, n), 'standard_mismatches': mis,
                     'share_of_standard_mismatches (%)': pct(mis, tot_mis)})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'table8.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    em = rows[3]
    N['extra_plus_multiple_share_of_standard_mismatches_pct'] = em['share_of_standard_mismatches (%)']
    N['extra_plus_multiple_share_of_pairs_pct'] = em['share_of_pairs (%)']
    N['standard_mismatches_in_pairs'] = tot_mis

    # ---- Table 9
    def group(r):
        k = int(r['models_implemented'])
        if 1 <= k <= 3:
            return 'different_choices'
        if r['read_by_llm'] != 'yes':
            return 'same_choice'
        agr, unclear, dis = r['reader_agreement'], int(r['reader_models_unclear']), int(r['reader_models_disagree_with_judge'])
        if k == 4 and dis:
            return 'same_choice' if agr == 'all4_same' else 'different_choices'
        if k == 4:
            return 'not_identified' if unclear else ('same_choice' if agr == 'all4_same' else 'different_choices')
        if agr == 'all4_same':
            return 'same_choice'
        return 'not_identified' if unclear else 'different_choices'

    kk = {}
    for d in dec:
        k = sum(v['label'] == 'implemented' for v in std_recs(d))
        r = cmc[d]
        assert int(r['models_implemented']) == k and group(r) == r['cross_model_choice'] and r['category'] == cat[d]['category']
        kk[d] = k
    rows = []
    for key, name in CATS + [('all', 'Overall')]:
        row = {'choice_category': name}
        for g in ('same_choice', 'different_choices', 'not_identified'):
            ds = [d for d in dec if cmc[d]['cross_model_choice'] == g and (key == 'all' or cat[d]['category'] == key)]
            row[f'{g} decisions'] = len(ds)
            row[f'{g} (%)'] = pct(sum(kk[d] for d in ds), 4 * len(ds))
        rows.append(row)
    with open(OUT / 'table9.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    N['table9_excluded_not_identified'] = rows[-1]['not_identified decisions']
    N['decisions_read_by_llm'] = sum(cmc[d]['read_by_llm'] == 'yes' for d in dec)
    ex_same_wrong = [d for d in dec if cat[d]['category'] == 'extra_processing'
                     and cmc[d]['cross_model_choice'] == 'same_choice' and kk[d] == 0]
    N['extra_processing_same_incorrect_choice'] = len(ex_same_wrong)
    N['extra_processing_same_incorrect_kind'] = dict(collections.Counter(cmc[d]['shared_incorrect_kind'] for d in ex_same_wrong))
    # sensitivity: rates after replacing a judge label wherever the reader disagrees with it
    kc = {d: kk[d] + (0 if cmc[d]['read_by_llm'] != 'yes' else
                      (-1 if kk[d] == 4 else 1) * int(cmc[d]['reader_models_disagree_with_judge'])) for d in dec}
    sens = {}
    for g in ('same_choice', 'different_choices'):
        ds = [d for d in dec if cmc[d]['cross_model_choice'] == g]
        sens[g] = pct(sum(kc[d] for d in ds), 4 * len(ds))
    N['sensitivity_rates_with_reader_labels'] = sens
    N['sensitivity_changed'] = {'decisions': sum(kc[d] != kk[d] for d in dec), 'pairs': sum(abs(kc[d] - kk[d]) for d in dec)}
    with open(OUT / 'table8_table9_numbers.json', 'w') as f:
        json.dump(N, f, indent=1)
    for fn in ('table8.csv', 'table9.csv', 'table8_table9_numbers.json'):
        print(f'== {fn}'); print(open(OUT / fn).read())


if __name__ == '__main__':
    main()
