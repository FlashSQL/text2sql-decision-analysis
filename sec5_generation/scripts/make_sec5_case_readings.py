#!/usr/bin/env python3
"""Sections 5.2, 5.3 (1) and 5.3 (3): counts from the readings of individual cases.

5.2  specified_mismatch_sample.csv: 119 of the 492 (model, decision) pairs that are missing under Standard
     (judged in both conditions, as in Figure 4) and still mismatched under Specified. Sampled in
     proportion to model x benchmark: n = max(1, round(120 * stratum size / 492)) per stratum, which
     gives 119. The script rebuilds the population and checks membership and stratum sizes.
     error_class is the authors' class after reviewing each case; llm_error_class is the LLM reader's.
5.3 (1) ex_pass_with_mismatch_sample.csv: a sample of 181 queries (stratified by benchmark x model) drawn
     from the queries that had at least one mismatch and passed EX under an earlier version of the labels.
     The count uses the sampled queries that, with the released labels, are eligible, still have at
     least one mismatch and pass EX, minus those the reader found to be judge errors. Sampled queries
     of questions outside the analysis set (in_analysis_set = false) have no row in queries.csv and
     are reported separately.
5.3 (3) ex_fail_all_implemented.csv: the reader saw every Specified query that had all evaluated decisions
     implemented and failed EX under an earlier version of the labels. The count uses those that, with
     the released labels, are eligible, have all evaluated decisions implemented, execute, and fail EX.

Reads  sec5_generation/judgments/implementation.jsonl.gz, queries.csv and the three sample files
Writes sec5_generation/tables/case_reading_numbers.json

    python sec5_generation/scripts/make_sec5_case_readings.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec5_generation/judgments'
OUT = ROOT / 'sec5_generation/tables'
RES = ('implemented', 'mismatch')
Cn = collections.Counter


def main():
    csv.field_size_limit(10**9)
    lab = {}
    for line in gzip.open(J / 'implementation.jsonl.gz', 'rt'):
        r = json.loads(line)
        lab[(r['condition'], r['model'], r['item'], r['decision_id'])] = r
    Q = {(q['condition'], q['model'], q['item']): q for q in csv.DictReader(open(J / 'queries.csv'))}

    def status(c, m, it):
        q = Q.get((c, m, it))
        if q is None or q['eligible'] != 'True':
            return None if q is None else 'not eligible'
        ls = [lab[(c, m, it, d)]['label'] for d in q['decision_ids'].split(';')]
        s = 'mismatch' if 'mismatch' in ls else ('unresolved' if 'unresolved' in ls else 'all implemented')
        return (s, q['ex'] == 'True', q['executed'] == 'True')

    N = {}
    # ---- 5.2
    pop = [(m, d, s['benchmark']) for (c, m, it, d), s in lab.items() if c == 'Standard' and s['info_state'] == 'missing'
           and s['label'] in RES and lab.get(('Specified', m, it, d), {}).get('label') == 'mismatch']
    rows = list(csv.DictReader(open(J / 'specified_mismatch_sample.csv')))
    pset = {(m, d) for m, d, _ in pop}
    assert all((r['model'], r['decision_id']) in pset for r in rows)
    strata = Cn((m, b) for m, _, b in pop)
    alloc = {k: max(1, round(120 * v / len(pop))) for k, v in strata.items()}
    assert Cn((r['model'], r['benchmark']) for r in rows) == Cn(alloc)
    N['5.2'] = {'population': len(pop), 'sample': len(rows),
                'error_class': dict(Cn(r['error_class'] for r in rows).most_common()),
                'llm_error_class': dict(Cn(r['llm_error_class'] for r in rows).most_common()),
                'llm_and_author_agree': sum(r['error_class'] == r['llm_error_class'] for r in rows),
                'flagged_for_second_reading': sum(r['flagged_for_second_reading'] == 'true' for r in rows),
                'confidence': dict(Cn(r['confidence'] for r in rows))}

    # ---- 5.3 (1)
    rows = list(csv.DictReader(open(J / 'ex_pass_with_mismatch_sample.csv')))
    st = {i: status(r['condition'], r['model'], r['item']) for i, r in enumerate(rows)}
    outside = [i for i, r in enumerate(rows) if r['in_analysis_set'] != 'true']
    assert all(st[i] is None for i in outside) and all(st[i] is not None for i in range(len(rows)) if i not in outside)
    cur = [i for i in st if st[i] and st[i][0] == 'mismatch' and st[i][1]]
    kept = [i for i in cur if rows[i]['reason'] != 'judge_error']
    out_nonerr = [i for i in outside if rows[i]['reason'] != 'judge_error']
    pop_now = Cn(c for (c, m, it) in Q if (s := status(c, m, it)) not in (None, 'not eligible') and s[0] == 'mismatch' and s[1])
    N['5.3(1)'] = {
        'sampled_queries': len(rows),
        'sampled_queries_still_mismatch_and_ex_pass': len(cur),
        'of_which_judge_error': len(cur) - len(kept),
        'cases_counted': len(kept),
        'reason': dict(Cn(rows[i]['reason'] for i in kept).most_common()),
        'reason_by_condition': {c: dict(Cn(rows[i]['reason'] for i in kept if rows[i]['condition'] == c)) for c in ('Standard', 'Specified')},
        'sampled_queries_outside_analysis_set': len(outside),
        'outside_analysis_set_reason_excluding_judge_error': dict(Cn(rows[i]['reason'] for i in out_nonerr)),
        'sampled_queries_no_longer_mismatch_and_ex_pass': len(rows) - len(outside) - len(cur),
        'current_population_mismatch_and_ex_pass': dict(pop_now)}

    # ---- 5.3 (3)
    rows = list(csv.DictReader(open(J / 'ex_fail_all_implemented.csv')))
    cur = [r for r in rows if status('Specified', r['model'], r['item']) == ('all implemented', False, True)]
    allq = [k for k in Q if k[0] == 'Specified' and status(*k) == ('all implemented', False, True)]
    allq_fail = [k for k in Q if k[0] == 'Specified' and status(*k) not in (None, 'not eligible')
                 and status(*k)[0] == 'all implemented' and not status(*k)[1]]
    pres = [r for r in cur if r['reason'] == 'output_presentation']
    N['5.3(3)'] = {
        'specified_all_implemented_ex_fail': len(allq_fail),
        'of_which_executed': len(allq),
        'executed_and_read': len(cur),
        'readings_no_longer_in_this_group': len(rows) - len(cur),
        'reason': dict(Cn(r['reason'] for r in cur).most_common()),
        'output_presentation': len(pres),
        'output_presentation_format_stated_in_input': dict(Cn(r['format_stated_in_input'] for r in pres)),
        'output_presentation_by_benchmark': dict(Cn(r['benchmark'] for r in pres)),
        'output_presentation_kind': dict(Cn(r['output_difference'] for r in pres).most_common())}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'case_reading_numbers.json', 'w') as f:
        json.dump(N, f, indent=1)
    print(open(OUT / 'case_reading_numbers.json').read())


if __name__ == '__main__':
    main()
