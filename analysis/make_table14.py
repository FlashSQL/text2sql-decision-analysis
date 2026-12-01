#!/usr/bin/env python3
"""Table 14 and the Section 7.1 text numbers: Spider-Agent and ReFoRCE (GPT-5.5) on the 115 Spider questions.

Reads only files of this repository:
  data/analysis_set.json                                      the 115 Spider questions
  results/judgments/acquisition/acquisition.jsonl.gz          Ours: Default, GPT-5.5, acquisition before Q0 (budget 10)
  results/judgments/generation/implementation.jsonl.gz        Ours: GPT-5.5, Section 5 implementation labels
  results/judgments/existing_systems/acquisition.jsonl.gz     external systems, acquisition before Q0
  results/judgments/existing_systems/implementation.jsonl.gz  external systems, implementation labels on the final SQL
  results/judgments/existing_systems/requests.csv             Spider-Agent clarification action, per run
  results/judgments/existing_systems/refinement_runs.csv      Spider-Agent refinement runs and listed decisions
Writes results/tables/table14.csv and table14_numbers.json (every cell with its numerator and denominator).

Definitions
  Acquired: the input and the tool responses before Q0 resolve the decision (both judge passes agree; rule rows
    count for both). Lookup = missing information in the database or documentation; clarification = the user.
  Missing choices implemented: decisions not acquired before Q0 under Standard, judged implements/differs under
    both Standard and Specified (pairs). Rate = implements / pairs. ReFoRCE counts its prompt schema and sample rows
    as information before Q0 (measure main_with_prompt); pending judgments are left out.
  Requests: a question has a request when the run sends at least one clarification request.
    Resolved = clarification decisions whose answer is returned before Q0.
  Refinement: Q0 = Spider-Agent's Standard final SQL. Unchanged Q0 = the run ends with Q0. Corrections and breaks
    count the listed decisions of the questions run under all three conditions whose four labels (Q0 and each
    condition) are implements or differs. Correction = Q0 differs -> implements; break = Q0 implements -> differs.

    python3 analysis/make_table14.py
"""
import collections, csv, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / 'results/judgments/existing_systems'
GPT55 = 'gpt-5.5-2026-04-23'


def jl(p):
    return [json.loads(l) for l in gzip.open(p, 'rt')]


def pct(n, d):
    return round(100 * n / d, 1)


def frac(n, d):
    return {'n': n, 'of': d, 'pct': pct(n, d) if d else None}


def main():
    items = set(json.load(open(ROOT / 'data/analysis_set.json'))['items']['spider2'])
    acq = jl(J / 'acquisition.jsonl.gz')
    imp = jl(J / 'implementation.jsonl.gz')
    ours_imp = jl(ROOT / 'results/judgments/generation/implementation.jsonl.gz')
    N = {}

    # ------------------------------------------------------------ (a) acquisition
    ours_acq = [r for r in jl(ROOT / 'results/judgments/acquisition/acquisition.jsonl.gz')
                if r['model'] == GPT55 and r['condition'] == 'Default' and r['benchmark'] == 'spider2'
                and r['item'] in items]
    grp = lambda s: 'lookup' if s in ('db', 'document') else 'clarification'  # noqa: E731
    for g in ('lookup', 'clarification'):
        o = [r for r in ours_acq if grp(r['source']) == g]
        N[f'ours_{g}_acquired'] = frac(sum(bool(r['acquired']) for r in o), len(o))
        s = [r for r in acq if r['system'] == 'spider_agent' and r['condition'] == 'standard'
             and r['measure'] == 'main' and r['source_group'] == g and not r['pending']]
        N[f'spider_agent_{g}_acquired'] = frac(sum(bool(r['acquired']) for r in s), len(s))

    # ------------------------------------------------------------ (a) implementation of missing choices
    lab = {(r['system'], r['condition'], r['decision_id']): r['label'] for r in imp}
    MD = ('implements', 'differs')

    def pairs_rate(std_labels, spec_labels):
        pr = [(s, p) for s, p in zip(std_labels, spec_labels) if s in MD and p in MD]
        n = len(pr)
        return {'pairs': n, 'standard': frac(sum(s == 'implements' for s, _ in pr), n),
                'specified': frac(sum(p == 'implements' for _, p in pr), n)}

    for system, measure in (('spider_agent', 'main'), ('reforce', 'main_with_prompt')):
        miss = [r['decision_id'] for r in acq if r['system'] == system and r['condition'] == 'standard'
                and r['measure'] == measure and not r['pending'] and not r['acquired']]
        N[f'{system}_missing_implemented'] = pairs_rate([lab.get((system, 'standard', d)) for d in miss],
                                                        [lab.get((system, 'specified', d)) for d in miss])
        N[f'{system}_missing_implemented']['pending_acquisition'] = sum(
            1 for r in acq if r['system'] == system and r['condition'] == 'standard' and r['measure'] == measure
            and r['pending'])
    # Ours: the Section 5 labels (author-corrected), GPT-5.5, Spider; decisions missing before Q0 under Standard.
    L5 = {'implemented': 'implements', 'mismatch': 'differs'}
    o = collections.defaultdict(dict)
    for r in ours_imp:
        if r['model'] == GPT55 and r['benchmark'] == 'spider2' and r['item'] in items:
            o[r['decision_id']][r['condition']] = r
    ds = sorted(d for d, v in o.items() if 'Standard' in v and 'Specified' in v
                and v['Standard']['info_state'] == 'missing')
    N['ours_missing_implemented'] = pairs_rate([L5.get(o[d]['Standard']['label']) for d in ds],
                                               [L5.get(o[d]['Specified']['label']) for d in ds])

    # ------------------------------------------------------------ (b) requests
    req = list(csv.DictReader(open(J / 'requests.csv')))
    for c in ('ask_available', 'target_list', 'ask_first'):
        R = [r for r in req if r['condition'] == c]
        N[f'{c}_questions_with_request'] = frac(sum(int(r['requests_total']) > 0 for r in R), len(R))
        N[f'{c}_questions_with_request_before_q0'] = frac(sum(int(r['requests_before_q0']) > 0 for r in R), len(R))
        ans = {r['item']: set(r['answered_decisions_before_q0'].split()) for r in R}
        user = [r for r in acq if r['system'] == 'spider_agent' and r['condition'] == c and r['measure'] == 'main'
                and r['source_group'] == 'clarification']
        N[f'{c}_clarification_resolved'] = frac(sum(r['decision_id'] in ans.get(r['item'], ()) for r in user),
                                                len(user))
        N[f'{c}_requests_per_run'] = dict(sorted(collections.Counter(int(r['requests_total']) for r in R).items()))
    N['ask_first_runs_with_exactly_two_requests'] = frac(
        sum(int(r['requests_total']) == 2 for r in req if r['condition'] == 'ask_first'),
        sum(r['condition'] == 'ask_first' for r in req))

    # ------------------------------------------------------------ (c) refinement
    runs = list(csv.DictReader(open(J / 'refinement_runs.csv')))
    C = ('basic', 'targeted', 'informed')
    listed = {c: {r['item']: r['listed_decisions'].split() for r in runs if r['condition'] == c} for c in C}
    final = {(r['condition'], r['item']): r['has_final_sql'] == 'True' for r in runs}
    common = {i for i in listed['basic']
              if all(i in listed[c] and final[(c, i)] and listed[c][i] for c in C)}
    dset = [(i, d) for i in sorted(common) for d in listed['basic'][i]
            if all(lab.get(('spider_agent', k, d)) in MD
                   for k in ['standard'] + [f'refine_{c}' for c in C])]
    N['refinement_common_questions'] = len(common)
    N['refinement_listed_decisions_common'] = sum(len(listed['basic'][i]) for i in common)
    N['refinement_decisions_all_judged'] = len(dset)
    wrong = [d for _, d in dset if lab[('spider_agent', 'standard', d)] == 'differs']
    right = [d for _, d in dset if lab[('spider_agent', 'standard', d)] == 'implements']
    N['q0_wrong_listed'] = frac(len(wrong), len(dset))
    for c in C:
        ok = [r for r in runs if r['condition'] == c and r['has_meta'] == 'True' and r['has_final_sql'] == 'True']
        N[f'{c}_unchanged_q0'] = frac(sum(r['kept_q0'] == 'True' for r in ok), len(ok))
        N[f'{c}_corrections'] = frac(sum(lab[('spider_agent', f'refine_{c}', d)] == 'implements' for d in wrong),
                                     len(wrong))
        N[f'{c}_breaks'] = frac(sum(lab[('spider_agent', f'refine_{c}', d)] == 'differs' for d in right), len(right))

    # ------------------------------------------------------------ table cells as printed in the paper
    p = lambda x: f"{x['pct']:.1f}"  # noqa: E731
    f = lambda x: f"{x['n']}/{x['of']}"  # noqa: E731
    mi = lambda k, s: p(N[f'{k}_missing_implemented'][s])  # noqa: E731
    rows = [
        ['panel', 'row', 'col1', 'col2', 'col3'],
        ['(a) Systems', '', 'Ours', 'Spider-Agent', 'ReFoRCE'],
        ['(a)', 'Lookup decisions acquired (%)', p(N['ours_lookup_acquired']), p(N['spider_agent_lookup_acquired']), '--'],
        ['(a)', 'Clarification decisions acquired (%)', p(N['ours_clarification_acquired']),
         p(N['spider_agent_clarification_acquired']), '--'],
        ['(a)', 'Missing choices implemented, Standard (%)', mi('ours', 'standard'), mi('spider_agent', 'standard'),
         mi('reforce', 'standard')],
        ['(a)', 'Missing choices implemented, Specified (%)', mi('ours', 'specified'), mi('spider_agent', 'specified'),
         mi('reforce', 'specified')],
        ['(b) Spider-Agent, requests', '', 'Available', 'Target list', 'Ask-first'],
        ['(b)', 'Questions with a request'] + [f(N[f'{c}_questions_with_request']) for c in
                                               ('ask_available', 'target_list', 'ask_first')],
        ['(b)', 'Clarification decisions resolved'] + [f(N[f'{c}_clarification_resolved']) for c in
                                                       ('ask_available', 'target_list', 'ask_first')],
        ['(c) Spider-Agent, refinement', '', 'Basic', 'Targeted', 'Informed'],
        ['(c)', 'Unchanged Q0'] + [f(N[f'{c}_unchanged_q0']) for c in C],
        ['(c)', 'Corrections'] + [f(N[f'{c}_corrections']) for c in C],
        ['(c)', 'Breaks'] + [f(N[f'{c}_breaks']) for c in C],
    ]
    foot = {
        'lookup_decisions_ours_spider_agent': [N['ours_lookup_acquired']['of'], N['spider_agent_lookup_acquired']['of']],
        'clarification_decisions_ours_spider_agent': [N['ours_clarification_acquired']['of'],
                                                      N['spider_agent_clarification_acquired']['of']],
        'implementation_pairs_ours_spider_agent_reforce': [N[f'{k}_missing_implemented']['pairs']
                                                           for k in ('ours', 'spider_agent', 'reforce')],
        'refinement_listed_decisions_and_questions': [N['refinement_decisions_all_judged'],
                                                      N['refinement_common_questions']],
    }
    text = {
        'spider_agent_lookup_acquired_pct': N['spider_agent_lookup_acquired']['pct'],
        'ours_default_lookup_acquired_pct': N['ours_lookup_acquired']['pct'],
        'ask_first_runs_with_exactly_two_requests': f(N['ask_first_runs_with_exactly_two_requests']),
        'ask_first_clarification_resolved': f(N['ask_first_clarification_resolved']),
        'q0_wrong_of_listed': f(N['q0_wrong_listed']),
        'corrections_basic_targeted_informed': [N[f'{c}_corrections']['n'] for c in C],
        'breaks_basic_targeted_informed': [N[f'{c}_breaks']['n'] for c in C],
        'spider_agent_missing_standard_to_specified': [mi('spider_agent', 'standard'), mi('spider_agent', 'specified')],
        'reforce_missing_standard_to_specified': [mi('reforce', 'standard'), mi('reforce', 'specified')],
    }
    out = ROOT / 'results/tables'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'table14.csv', 'w', newline='') as fh:
        csv.writer(fh).writerows(rows)
    json.dump({'cells': N, 'footnote': foot, 'text': text}, open(out / 'table14_numbers.json', 'w'), indent=1)
    for r in rows:
        print(' | '.join(r))
    print('footnote', json.dumps(foot))
    print('text', json.dumps(text))


if __name__ == '__main__':
    main()
