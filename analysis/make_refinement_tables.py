#!/usr/bin/env python3
"""Section 6 (query refinement): Tables 11, 12 and 13, the data of Figure 5, and the numbers quoted in the text.

Every number is counted from the label files in results/judgments/refinement/:
  refinement_runs.csv              one row per initial query Q0 x condition (1,297 Q0s x 5 conditions)
  refinement_decisions.jsonl.gz    one row per listed decision x condition, the common set of 3,248 decisions
                                   (executable final query and resolved judgment in every condition).
                                   Listed = information missing before Q0.
  available_as_decisions.jsonl.gz  Table 13 only: one row per Answer Specification decision whose information was
                                   available before Q0 (given in the Standard input or obtained by a tool call
                                   before Q0) x condition, same Q0s and same rule for the common set (2,259 decisions).
                                   Joins to refinement_runs.csv on (model, condition, item). q0_label is the Section 5
                                   label of the same Q0; final_label is the implementation judge's label of the final
                                   query (prompts/judges/implementation_judge_v2_3.txt). These labels were produced by
                                   the judge alone and have not been manually checked, unlike the listed decisions,
                                   whose labels include the authors' corrections.
  clarification_delivery.csv       judge labels for the Clarification runs: was the decision asked about, and do the
                                   responses fully specify its annotated choice (delivered / partial / absent)
  clarification_judge_check.csv    the same judge against a second LLM on 184 sampled decisions
  break_inspection.csv             Answer Specification breaks under Basic, Type-guided, Targeted (edited runs) and
                                   the authors' inspection: category A = replaced by another reading, B = damaged
                                   while editing; edit_target direct / side / unclear
  text_submission_*.{csv,jsonl.gz} Section 6.3: GPT-4o Informed rerun that must return full SQL text
                                   (select_* = main run that may select Q0 by its identifier)
  annotations/decisions.jsonl.gz   missing_information_source of each decision (Section 6.1 (3), user source)
A correction turns an initially incorrect choice into a correct one; a break turns a correct one incorrect.
A revised query is a final query whose SQL differs from Q0 (final_sql_changed).

Writes results/tables/table11.csv (correction rates by decision type), table12.csv (Answer Specification
corrections, breaks, net change and implementation rate), table13.csv (break rates by information availability
before Q0), figure5_data.csv, refinement_counts.json.

    python3 analysis/make_refinement_tables.py
"""
import csv, gzip, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / 'results/judgments/refinement'
OUT = ROOT / 'results/tables'
CONDS = ['Basic', 'Type-guided', 'Targeted', 'Informed', 'Clarification']
TYPES = ['Column', 'Value', 'Format', 'Linkage', 'Entity', 'Scope', 'Calculation', 'Output']
VF = ('Value', 'Format')
GPT4O = 'gpt-4o-2024-08-06'
BINS = [('1', 1, 1), ('2', 2, 2), ('3', 3, 3), ('4–5', 4, 5), ('6+', 6, 10 ** 6)]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def rd(name):
    p = J / name
    if name.endswith('.gz'):
        return [json.loads(l) for l in gzip.open(p, 'rt')]
    return list(csv.DictReader(open(p)))


def tf(v):
    return v is True or v == 'True'


def main():
    runs, dec = rd('refinement_runs.csv'), rd('refinement_decisions.jsonl.gz')
    deliv = {(r['model'], r['decision_id']): r for r in rd('clarification_delivery.csv')}
    D = {(r['model'], r['decision_id'], r['condition']): r for r in dec}
    keys = sorted({(r['model'], r['decision_id']) for r in dec})
    assert len(D) == len(keys) * len(CONDS)
    first = {k: D[k + ('Basic',)] for k in keys}
    fixed = lambda k, c: D[k + (c,)]['final_label'] == 'correct'
    wrong = [k for k in keys if first[k]['q0_label'] == 'incorrect']
    right = [k for k in keys if first[k]['q0_label'] == 'correct']
    n = {}

    # ---------------------------------------------------------------- setup
    q0s = {(r['model'], r['item']) for r in runs}
    n['default_q0s'] = len(q0s)
    n['default_q0s_by_model'] = dict(sorted(Counter(m for m, _ in q0s).items()))
    n['listed_decisions'] = len(keys)
    n['listed_initially_correct'] = len(right)
    n['listed_initially_incorrect'] = len(wrong)
    n['listed_initially_correct_pct'] = pct(len(right), len(keys))

    # query-level correction (EX-incorrect Q0 whose final query executes and passes EX)
    qc = defaultdict(Counter)
    for r in runs:
        if r['q0_ex'] == 'incorrect':
            qc[(r['model'], r['condition'])]['n'] += 1
            qc[(r['model'], r['condition'])]['fix'] += r['final_status'] == 'ok' and r['final_ex'] == 'correct'
    qrate = {f'{m} | {c}': pct(v['fix'], v['n']) for (m, c), v in sorted(qc.items())}
    n['query_correction_pct'] = qrate
    models = sorted({m for m, _ in qc})
    n['query_correction_max_abs_diff_vs_basic_pp'] = {
        c: round(max(abs(qrate[f'{m} | {c}'] - qrate[f'{m} | Basic']) for m in models), 1) for c in ('Type-guided', 'Targeted')}

    # ---------------------------------------------------------------- Table 11: correction rates by decision type
    t10 = [['Condition'] + TYPES, ['Initial errors (n)'] + [sum(first[k]['type'] == t for k in wrong) for t in TYPES]]
    for c in CONDS:
        t10.append([c] + [pct(sum(fixed(k, c) for k in wrong if first[k]['type'] == t),
                              sum(first[k]['type'] == t for k in wrong)) for t in TYPES])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'table11.csv', 'w', newline='') as f:
        csv.writer(f).writerows(t10)
    vf_wrong = [k for k in wrong if first[k]['type'] in VF]
    n['vf_share_of_initial_errors_pct'] = pct(len(vf_wrong), len(wrong))
    n['vf_share_of_corrections_pct'] = {c: pct(sum(fixed(k, c) for k in vf_wrong), sum(fixed(k, c) for k in wrong))
                                        for c in CONDS[:3]}
    eco = ('Entity', 'Calculation', 'Output')
    rate = {(c, t): t10[2 + CONDS.index(c)][1 + TYPES.index(t)] for c in CONDS for t in TYPES}
    n['entity_calc_output_max_correction_basic_tg_targeted_pct'] = max(rate[(c, t)] for c in CONDS[:3] for t in eco)
    n['entity_calc_output_informed_range_pct'] = [min(rate[('Informed', t)] for t in eco),
                                                  max(rate[('Informed', t)] for t in eco)]

    # ---------------------------------------------------------------- Table 12: Answer Specification
    # Corrected / Broken / Net over the Answer Specification decisions of the listed set; Impl. (%) = share of these
    # decisions implemented correctly (Q0 row: in Q0; condition rows: in the final query).
    AS = [k for k in keys if first[k]['family'] == 'Answer Specification']
    as_q0_correct = sum(first[k]['q0_label'] == 'correct' for k in AS)
    t11 = {}
    for c in CONDS:
        fx = sum(first[k]['q0_label'] == 'incorrect' and fixed(k, c) for k in AS)
        br = sum(first[k]['q0_label'] == 'correct' and not fixed(k, c) for k in AS)
        t11[c] = (fx, br, fx - br, sum(fixed(k, c) for k in AS))
    with open(OUT / 'table12.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Condition', 'Corrected', 'Broken', 'Net', 'Impl. (%)'])
        w.writerow(['Q0', '', '', '', pct(as_q0_correct, len(AS))])
        for c in ('Basic', 'Targeted', 'Informed', 'Clarification'):     # the paper's rows
            w.writerow([c] + list(t11[c][:3]) + [pct(t11[c][3], len(AS))])
    n['table12_all_conditions'] = {c: {'corrected': v[0], 'broken': v[1], 'net': v[2],
                                       'implemented': v[3], 'implemented_pct': pct(v[3], len(AS))}
                                   for c, v in t11.items()}            # includes Type-guided (not a row in the paper)
    n['table12_all_conditions']['Q0'] = {'implemented': as_q0_correct, 'implemented_pct': pct(as_q0_correct, len(AS))}
    n['as_listed_decisions'] = len(AS)
    n['as_initially_incorrect'] = sum(first[k]['q0_label'] == 'incorrect' for k in AS)
    n['as_initially_correct'] = sum(first[k]['q0_label'] == 'correct' for k in AS)
    n['targeted_minus_basic_as'] = {'corrections': t11['Targeted'][0] - t11['Basic'][0],
                                    'breaks': t11['Targeted'][1] - t11['Basic'][1],
                                    'net': t11['Targeted'][2] - t11['Basic'][2]}

    # edited runs (final SQL differs from Q0), Basic + Type-guided + Targeted, each listed decision once per run
    for fam, sel in (('as', lambda r: r['family'] == 'Answer Specification'), ('vf', lambda r: r['type'] in VF)):
        rows = [r for r in dec if r['condition'] in CONDS[:3] and r['final_sql_changed'] and sel(r)]
        n[f'edited_runs_{fam}'] = {'n': len(rows),
                                   'correct_before_pct': pct(sum(r['q0_label'] == 'correct' for r in rows), len(rows)),
                                   'correct_after_pct': pct(sum(r['final_label'] == 'correct' for r in rows), len(rows))}

    # inspected Answer Specification breaks
    bi = rd('break_inspection.csv')
    insp = [r for r in bi if tf(r['inspected'])]
    n['as_breaks_edited_basic_tg_targeted'] = len(bi)
    n['as_breaks_inspected'] = len(insp)
    n['as_breaks_inspected_by_category'] = dict(Counter(r['category'] for r in insp))
    n['as_breaks_inspected_by_edit_target'] = dict(Counter(f"{r['category']} {r['edit_target']}" for r in insp))
    n['as_breaks_inspected_replaced_by_another_reading'] = n['as_breaks_inspected_by_category'].get('A', 0)
    # source of the missing information of the broken decisions ("requiring user clarification" = source user)
    src = {}
    for line in gzip.open(ROOT / 'annotations/decisions.jsonl.gz', 'rt'):
        for d in json.loads(line)['decisions']:
            src[d['decision_id']] = d['missing_information_source']
    n['as_breaks_edited_basic_tg_targeted_by_missing_source'] = dict(Counter(src[r['decision_id']] for r in bi))

    # ---------------------------------------------------------------- Table 13: break rate by information state
    # Revised queries (final SQL differs from Q0) of a condition that contain at least one initially correct listed
    # Answer Specification decision (information missing before Q0) and at least one initially correct Answer
    # Specification decision whose information was available before Q0. Break = correct in Q0, incorrect after.
    avail = rd('available_as_decisions.jsonl.gz')
    t12, n['table13'] = [], {}
    for c in CONDS:
        by = defaultdict(lambda: {'missing': [], 'available': []})
        for state, rows in (('missing', [r for r in dec if r['family'] == 'Answer Specification']), ('available', avail)):
            for r in rows:
                if r['condition'] == c and r['final_sql_changed'] and r['q0_label'] == 'correct':
                    by[(r['model'], r['item'])][state].append(r['final_label'] == 'incorrect')
        both = [v for v in by.values() if v['missing'] and v['available']]
        mb, mn = sum(sum(v['missing']) for v in both), sum(len(v['missing']) for v in both)
        ab, an = sum(sum(v['available']) for v in both), sum(len(v['available']) for v in both)
        row = {'condition': c, 'queries': len(both), 'missing_broken': mb, 'missing_n': mn,
               'missing_break_pct': pct(mb, mn), 'available_broken': ab, 'available_n': an,
               'available_break_pct': pct(ab, an), 'gap_pp': round(100 * mb / mn - 100 * ab / an, 1)}
        n['table13'][c] = row
        if c in CONDS[:3]:                                                  # the paper's rows
            t12.append(row)
    with open(OUT / 'table13.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(t12[0])); w.writeheader(); w.writerows(t12)
    n['table13_ranges_basic_tg_targeted'] = {
        'missing_break_pct': [min(r['missing_break_pct'] for r in t12), max(r['missing_break_pct'] for r in t12)],
        'available_break_pct': [min(r['available_break_pct'] for r in t12), max(r['available_break_pct'] for r in t12)],
        'queries': [min(r['queries'] for r in t12), max(r['queries'] for r in t12)]}
    # Informed: initially correct listed Answer Specification choices in revised queries that become incorrect
    x = [r for r in dec if r['condition'] == 'Informed' and r['family'] == 'Answer Specification'
         and r['final_sql_changed'] and r['q0_label'] == 'correct']
    b = sum(r['final_label'] == 'incorrect' for r in x)
    n['informed_listed_as_break_in_revised_queries'] = {'broken': b, 'n': len(x), 'pct': pct(b, len(x))}

    # ---------------------------------------------------------------- 6.1/6.2: per-model correction
    n['decision_correction_pct'] = {f'{m} | {c}': pct(sum(fixed(k, c) for k in wrong if k[0] == m),
                                                      sum(k[0] == m for k in wrong))
                                    for m in models for c in CONDS}

    # ---------------------------------------------------------------- 6.2 Clarification delivery (three models)
    three = [k for k in wrong if k[0] != GPT4O]
    dl = lambda k: deliv[k]['delivery'] == 'delivered'
    got = [k for k in three if dl(k)]
    miss = [k for k in three if not dl(k)]
    n['clar_three_models'] = {
        'initial_errors': len(three),
        'delivered': len(got),
        'delivered_clarification_correction_pct': pct(sum(fixed(k, 'Clarification') for k in got), len(got)),
        'delivered_informed_correction_pct': pct(sum(fixed(k, 'Informed') for k in got), len(got)),
        'not_delivered': len(miss),
        'not_delivered_informed_correction_pct': pct(sum(fixed(k, 'Informed') for k in miss), len(miss)),
        'not_delivered_clarification_correction_pct': pct(sum(fixed(k, 'Clarification') for k in miss), len(miss)),
        'not_delivered_not_asked': sum(not tf(deliv[k]['asked']) for k in miss)}
    gap = [k for k in three if fixed(k, 'Informed') and not fixed(k, 'Clarification')]
    n['clar_three_models']['informed_not_clarification'] = len(gap)
    n['clar_three_models']['informed_not_clarification_not_fully_specified'] = sum(not dl(k) for k in gap)
    n['clar_three_models']['informed_not_clarification_not_fully_specified_pct'] = pct(sum(not dl(k) for k in gap), len(gap))
    n['clar_three_models']['not_delivered_not_asked_pct'] = pct(n['clar_three_models']['not_delivered_not_asked'], len(miss))
    g4 = [k for k in wrong if k[0] == GPT4O and dl(k)]
    n['gpt4o_delivered'] = {'n': len(g4), 'clarification_corrected': sum(fixed(k, 'Clarification') for k in g4),
                            'informed_corrected': sum(fixed(k, 'Informed') for k in g4)}

    ck = rd('clarification_judge_check.csv')
    n['judge_check'] = {'decisions': len(ck), 'runs': len({(r['model'], r['q0_run_id'], r['item']) for r in ck}),
                        'agreement_pct': pct(sum((r['judge_delivery'] == 'delivered') ==
                                                 (r['second_llm_requirement_in_answer'] == 'yes') for r in ck), len(ck))}

    # ---------------------------------------------------------------- Figure 5 (three models, by list length)
    def binof(x):
        return next(b for b, lo, hi in BINS if lo <= int(x) <= hi)
    nl = {(r['model'], r['q0_run_id'], r['item']): int(r['listed_decisions']) for r in runs}
    clar_runs = [r for r in runs if r['condition'] == 'Clarification' and r['model'] != GPT4O]
    fig = []
    for b, _, _ in BINS:
        ks = [k for k in three if binof(nl[(k[0], first[k]['q0_run_id'], first[k]['item'])]) == b]
        kd = [k for k in ks if dl(k)]
        rr = [r for r in clar_runs if binof(r['listed_decisions']) == b]
        fig.append({'listed_decisions': b, 'initial_errors': len(ks), 'delivered': len(kd),
                    'corrected_after_delivery': sum(fixed(k, 'Clarification') for k in kd),
                    'corrected_all': sum(fixed(k, 'Clarification') for k in ks),
                    'informed_corrected_all': sum(fixed(k, 'Informed') for k in ks),
                    'runs': len(rr), 'mean_requests_per_run': round(sum(int(r['clarification_requests']) for r in rr) / len(rr), 2),
                    'correction_after_delivery_pct': pct(sum(fixed(k, 'Clarification') for k in kd), len(kd)),
                    'requirement_delivered_pct': pct(len(kd), len(ks)),
                    'correction_all_errors_pct': pct(sum(fixed(k, 'Clarification') for k in ks), len(ks)),
                    'informed_correction_pct': pct(sum(fixed(k, 'Informed') for k in ks), len(ks))})
    with open(OUT / 'figure5_data.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fig[0])); w.writeheader(); w.writerows(fig)
    n['figure5'] = {'initial_errors_by_list_length': {x['listed_decisions']: x['initial_errors'] for x in fig},
                    'mean_requests_1_to_6plus': [fig[0]['mean_requests_per_run'], fig[-1]['mean_requests_per_run']],
                    'delivered_pct_1_to_6plus': [fig[0]['requirement_delivered_pct'], fig[-1]['requirement_delivered_pct']],
                    'correction_after_delivery_range_pct': [min(x['correction_after_delivery_pct'] for x in fig),
                                                            max(x['correction_after_delivery_pct'] for x in fig)],
                    'informed_range_pct': [min(x['informed_correction_pct'] for x in fig),
                                           max(x['informed_correction_pct'] for x in fig)]}

    # ---------------------------------------------------------------- 6.3 text submission (GPT-4o Informed)
    tr, td = rd('text_submission_runs.csv'), rd('text_submission_decisions.jsonl.gz')
    w_ = [r for r in td if r['q0_label'] == 'incorrect']
    c_ = [r for r in td if r['q0_label'] == 'correct']
    fx = lambda rows, f: sum(r[f] == 'correct' for r in rows)
    bk = lambda rows, f: sum(r[f] == 'incorrect' for r in rows)
    sub = [r for r in w_ if dl((r['model'], r['decision_id']))]
    n['text_submission'] = {
        'queries': len(tr),
        'unchanged_pct': [pct(sum(tf(r['select_unchanged']) for r in tr), len(tr)),
                          pct(sum(tf(r['text_unchanged']) for r in tr), len(tr))],
        'mean_model_calls': [round(sum(int(r['select_model_calls']) for r in tr) / len(tr), 2),
                             round(sum(int(r['text_model_calls']) for r in tr) / len(tr), 2)],
        'initial_errors': len(w_),
        'correction_pct': [pct(fx(w_, 'select_final_label'), len(w_)), pct(fx(w_, 'text_final_label'), len(w_))],
        'initially_correct': len(c_),
        'break_pct': [pct(bk(c_, 'select_final_label'), len(c_)), pct(bk(c_, 'text_final_label'), len(c_))],
        'text_preserved_pct': pct(len(c_) - bk(c_, 'text_final_label'), len(c_)),
        'net_gain_vs_select': (fx(w_, 'text_final_label') - bk(c_, 'text_final_label'))
                              - (fx(w_, 'select_final_label') - bk(c_, 'select_final_label')),
        'delivered_subset': {'n': len(sub), 'informed_select': fx(sub, 'select_final_label'),
                             'informed_text': fx(sub, 'text_final_label'),
                             'clarification': sum(fixed((r['model'], r['decision_id']), 'Clarification') for r in sub)}}

    (OUT / 'refinement_counts.json').write_text(json.dumps(n, indent=1, ensure_ascii=False) + '\n')
    for name in ('table11.csv', 'table12.csv', 'table13.csv', 'figure5_data.csv'):
        print(f'== {name}\n' + (OUT / name).read_text())
    print(json.dumps(n, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
