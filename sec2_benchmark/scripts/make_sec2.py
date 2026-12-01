#!/usr/bin/env python3
"""Section 2: Table 1 (input coverage), Table 2 (analysis sets), Table 3 (sources of missing information),
Figure 2 data (decisions per question), and the counts quoted in the text.

Reads data/analysis_set.json and annotations/decisions.jsonl.gz, plus
sec2_benchmark/source_check/checked_candidates.csv and
sec2_benchmark/annotation_check/expert_review.csv for the Section 2.2 and 2.5 counts.
Writes sec2_benchmark/tables/. No API keys, databases or network needed.

    python sec2_benchmark/scripts/make_sec2.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'sec2_benchmark/tables'
BENCH = ['bird', 'beaver', 'spider2']
NAME = {'bird': 'BIRD', 'beaver': 'BEAVER', 'spider2': 'Spider'}
DG = ['Column', 'Value', 'Format', 'Linkage']
AS = ['Entity', 'Scope', 'Calculation', 'Output']
SOURCES = [('db', 'Database'), ('document', 'Documentation'), ('user', 'User clarification')]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def load():
    items = json.load(open(ROOT / 'data/analysis_set.json'))['items']
    valid = {b: set(v) for b, v in items.items()}
    recs = []
    for line in gzip.open(ROOT / 'annotations/decisions.jsonl.gz', 'rt'):
        r = json.loads(line)
        if r['item_id'] not in valid[r['benchmark']]:
            continue
        for d in r['decisions']:
            recs.append(dict(bench=r['benchmark'], did=d['decision_id'], type=d['type'],
                             settled=d['standard_input'] == 'sufficient',
                             source=d['missing_information_source']))
    return valid, recs


def main():
    valid, recs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    by = {b: [x for x in recs if x['bench'] == b] for b in BENCH}

    # Table 1: input coverage (% of decisions the Standard input settles)
    def cov(R, types):
        S = [x for x in R if x['type'] in types]
        return pct(sum(x['settled'] for x in S), len(S))
    with open(OUT / 'table1_input_coverage.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['row'] + [NAME[b] for b in BENCH])
        w.writerow(['Data Grounding'] + [cov(by[b], DG) for b in BENCH])
        for t in DG:
            w.writerow([t] + [cov(by[b], [t]) for b in BENCH])
        w.writerow(['Answer Specification'] + [cov(by[b], AS) for b in BENCH])
        for t in AS:
            w.writerow([t] + [cov(by[b], [t]) for b in BENCH])
        w.writerow(['Overall'] + [cov(by[b], DG + AS) for b in BENCH])

    # Table 2: analysis sets and annotated decisions
    considered = collections.Counter(r['benchmark'] for r in csv.DictReader(open(ROOT / 'annotations/gold_validation.csv')))
    def per(a, b):
        return f'{a / b:.1f}'
    nq = {b: len(valid[b]) for b in BENCH}
    nd = {b: len(by[b]) for b in BENCH}
    nu = {b: sum(not x['settled'] for x in by[b]) for b in BENCH}
    tot = lambda d: sum(d.values())
    with open(OUT / 'table2_analysis_sets.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['row'] + [NAME[b] for b in BENCH] + ['Total'])
        w.writerow(['Questions considered'] + [considered[b] for b in BENCH] + [sum(considered[b] for b in BENCH)])
        w.writerow(['Questions in analysis set'] + [nq[b] for b in BENCH] + [tot(nq)])
        w.writerow(['Annotated decisions'] + [nd[b] for b in BENCH] + [tot(nd)])
        w.writerow(['Annotated decisions per question'] + [per(nd[b], nq[b]) for b in BENCH] + [per(tot(nd), tot(nq))])
        w.writerow(['Undetermined decisions'] + [nu[b] for b in BENCH] + [tot(nu)])
        w.writerow(['Undetermined decisions per question'] + [per(nu[b], nq[b]) for b in BENCH] + [per(tot(nu), tot(nq))])

    # Table 3: sources of decisions left undetermined by Standard
    with open(OUT / 'table3_missing_sources.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['group', 'source'] + [NAME[b] for b in BENCH])
        for group, types in [('Overall', DG + AS), ('Data Grounding', DG), ('Answer Specification', AS)]:
            U = {b: [x for x in by[b] if x['type'] in types and not x['settled']] for b in BENCH}
            w.writerow([group, 'n'] + [len(U[b]) for b in BENCH])
            for key, label in SOURCES:
                w.writerow([group, label] + [pct(sum(x['source'] == key for x in U[b]), len(U[b])) for b in BENCH])

    # Figure 2: average number of decisions per question, by type
    fig = {'benchmarks': [NAME[b] for b in BENCH], 'types': DG + AS,
           'values': [[sum(x['type'] == t for x in by[b]) / len(valid[b]) for b in BENCH] for t in DG + AS]}
    json.dump(fig, open(OUT / 'figure2_data.json', 'w'), indent=1)

    # Counts quoted in Section 2
    text = {NAME[b]: dict(questions=len(valid[b]), decisions=len(by[b]),
                          undetermined=sum(not x['settled'] for x in by[b]),
                          undetermined_per_question=round(sum(not x['settled'] for x in by[b]) / len(valid[b]), 1),
                          answer_spec_share_of_undetermined=pct(
                              sum(x['type'] in AS and not x['settled'] for x in by[b]),
                              sum(not x['settled'] for x in by[b])))
            for b in BENCH}
    # Section 2.5: re-examination of the decisions assigned to user clarification.
    # source_check/checked_candidates.csv lists the candidates checked against the data;
    # rows with reassigned=True change their source. The annotation file keeps the original label.
    flips = {r['decision_id']: r['label_after'] for r in
             csv.DictReader(open(ROOT / 'sec2_benchmark/source_check/checked_candidates.csv'))
             if r['reassigned'] == 'True'}
    user_all = [x for x in recs if not x['settled'] and x['source'] == 'user']
    after = {}
    for b in BENCH:
        U = [x for x in by[b] if x['type'] in AS and not x['settled']]
        n_user = sum(flips.get(x['did'], x['source']) == 'user' for x in U)
        after[NAME[b]] = pct(n_user, len(U))
    text['_user_clarification_recheck'] = dict(
        decisions_assigned_to_user=len(user_all), reassigned=len(flips),
        reassigned_pct=pct(len(flips), len(user_all)),
        answer_spec_user_pct_after_reassignment=after)
    # Section 2.2: two SQL experts reviewed 96 sampled decisions (agreed_* = after discussion).
    ev = list(csv.DictReader(open(ROOT / 'sec2_benchmark/annotation_check/expert_review.csv')))
    dec = [r for r in ev if r['agreed_is_decision'] == 'yes']
    both_open = [r for r in dec if r['agreed_settled_by_standard'] == 'no'
                 and r['annotation_settled_by_standard'] == 'no']
    text['_expert_review'] = dict(
        sampled=len(ev), confirmed_decisions=len(dec),
        choice_matches_gold=sum(r['agreed_choice_matches_gold'] == 'yes' for r in dec),
        type_agrees=sum(r['agreed_type'] == r['annotation_type'] for r in dec),
        coverage_agrees=sum(r['agreed_settled_by_standard'] == r['annotation_settled_by_standard'] for r in dec),
        source_agrees=f"{sum(r['agreed_missing_source'] == r['annotation_missing_source'] for r in both_open)}"
                      f"/{len(both_open)}")
    json.dump(text, open(OUT / 'section2_counts.json', 'w'), indent=1)
    print(json.dumps(text, indent=1))


if __name__ == '__main__':
    main()
