#!/usr/bin/env python3
"""Table 7(a): what systems ask about under Ask-first, and the audit numbers quoted in Section 4.4.

The audit is a weighted, stratified sample of 600 of the 9,356 clarification requests made
before Q0 (150 per model). Strata are model x simulator outcome class; each sampled request
carries weight N/n. GPT-5.5 labeled every sampled request twice (pass 1, pass 2). A label is
used only when both passes agree; otherwise it counts as 'disagree' (never re-assigned).

Target labels (see prompts/judges/ask_audit_prompt.txt):
  T1/T2 = an unresolved clarification decision (one / several)
  T3    = information already stated in Standard
  T4 = already answered earlier, T5 = a database or documentation fact,
  T6 = a requirement outside the annotation, T7 = mixed, T8 = other.
Adequacy: R2 = the simulated user refuses or redirects a fair request about an unresolved
clarification decision.

Table 7(a) population: requests made while at least one clarification decision is still
unresolved (n_user_unacquired_before > 0).

Reads sec4_acquisition/judgments/ask_audit.csv, ask_audit_plan.json and ask_requests.csv
(the population, used to recompute N per stratum and to check each sampled request).
Writes sec4_acquisition/tables/table7a.csv and audit_numbers.json.

    python sec4_acquisition/scripts/make_table7a.py
"""
import collections, csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / 'sec4_acquisition/judgments'
MODELS = [('gpt-4o-2024-08-06', 'GPT-4o'), ('gpt-5.5-2026-04-23', 'GPT-5.5'),
          ('claude-sonnet-5', 'Sonnet 5'), ('deepseek-v4-pro', 'DeepSeek')]


def stratum(outcome_label, reply_kind):
    """Simulator outcome class of a request (the sampling stratum within a model)."""
    if outcome_label == 'acquired_new_user':
        return 'acq_new_user'
    return {'out_of_scope_storage': 'storage', 'too_broad': 'too_broad', 'no_match': 'no_match',
            'no_text_available': 'no_text', 'mapper_error': 'mapper_error'}.get(reply_kind) or {
        'answered:input_sufficient': 'input_settled', 'answered:user_already_got': 'user_repeat',
        'answered:open_dbdoc': 'open_dbdoc'}[outcome_label]


def west(R, NH, pred, cond=lambda x: True):
    """Weighted share (%) of pred among requests satisfying cond, with a stratified 95% CI
    (ratio estimator, linearised variance within strata, finite-population correction)."""
    strata = collections.defaultdict(list)
    for x in R:
        strata[(x['model'], x['stratum_class'])].append(x)
    den = sum(x['w'] for x in R if cond(x))
    num = sum(x['w'] for x in R if cond(x) and pred(x))
    p = num / den
    var = 0.0
    for h, xs in strata.items():
        n, N = len(xs), NH[h]
        if n < 2:
            continue
        z = [(1.0 if cond(x) else 0.0) * ((1.0 if pred(x) else 0.0) - p) for x in xs]
        mz = sum(z) / n
        var += N ** 2 * (1 - n / N) * (sum((v - mz) ** 2 for v in z) / (n - 1)) / n
    se = math.sqrt(var) / den
    return [round(100 * p, 1), round(max(0.0, 100 * (p - 1.96 * se)), 1),
            round(min(100.0, 100 * (p + 1.96 * se)), 1)]


def main():
    pop = list(csv.DictReader(open(J / 'ask_requests.csv')))
    plan = json.load(open(J / 'ask_audit_plan.json'))
    R = list(csv.DictReader(open(J / 'ask_audit.csv')))

    # population per stratum, recomputed from the request list, must match the sampling plan
    NH = collections.Counter((r['model'], stratum(r['outcome_label'], r['reply_kind'])) for r in pop)
    nh = collections.Counter((x['model'], x['stratum_class']) for x in R)
    for m, cells in plan['strata'].items():
        for c, v in cells.items():
            assert NH[(m, c)] == v['N'] and nh[(m, c)] == v['n'], (m, c)
    assert sum(NH.values()) == plan['population_total'] == len(pop)
    assert set(nh) == {(m, c) for m, cells in plan['strata'].items() for c in cells}

    # every sampled request is in the population, with the same stratum and open-decision count
    idx = {(r['run_id'], r['item'], r['k']): r for r in pop}
    for x in R:
        r = idx[(x['run_id'], x['item'], x['k'])]
        assert stratum(r['outcome_label'], r['reply_kind']) == x['stratum_class']
        assert r['n_user_unacquired_before'] == x['n_user_unacquired_before']
        x['w'] = NH[(x['model'], x['stratum_class'])] / nh[(x['model'], x['stratum_class'])]
        assert abs(x['w'] - float(x['weight'])) < 1e-9
        x['open'] = int(x['n_user_unacquired_before']) > 0
        assert x['target'] == (x['target_pass1'] if x['target_pass1'] == x['target_pass2'] else 'disagree')
        assert x['adequacy'] == (x['adequacy_pass1'] if x['adequacy_pass1'] == x['adequacy_pass2'] else 'disagree')

    is_open = lambda x: x['open']
    unresolved = lambda x: x['target'] in ('T1', 'T2')
    stated = lambda x: x['target'] == 'T3'

    out = ROOT / 'sec4_acquisition/tables'
    out.mkdir(parents=True, exist_ok=True)
    groups = [(m, n) for m, n in MODELS] + [(None, 'Pooled')]
    sub = lambda m: [x for x in R if m is None or x['model'] == m]
    with open(out / 'table7a.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['requested_information'] + [n for _, n in groups] + ['Pooled 95% CI'])
        w.writerow(['Sampled requests (unresolved decisions remain)']
                   + [sum(x['open'] for x in sub(m)) for m, _ in groups] + [''])
        for name, pred in (('An unresolved clarification decision', unresolved),
                           ('Information already stated in Standard', stated)):
            est = [west(sub(m), NH, pred, is_open) for m, _ in groups]
            w.writerow([name] + [e[0] for e in est] + [f'{est[-1][1]}-{est[-1][2]}'])
    print(open(out / 'table7a.csv').read())

    agree = sum(x['target'] != 'disagree' for x in R)
    T12 = [x for x in R if unresolved(x)]
    nums = {
        'population_requests': len(pop),
        'audited_requests': len(R),
        'pass_agreement_target': dict(agree=agree, n=len(R), pct=round(100 * agree / len(R), 1)),
        'pass_agreement_target_by_model': {
            n: [sum(x['target'] != 'disagree' for x in sub(m)), len(sub(m))] for m, n in MODELS},
        'table7a_pooled_open': {
            'unresolved_clarification_decision_T1_T2': west(R, NH, unresolved, is_open),
            'already_stated_in_standard_T3': west(R, NH, stated, is_open),
            'sampled_requests': sum(x['open'] for x in R)},
        'all_requests_pooled': {
            'unresolved_clarification_decision_T1_T2': west(R, NH, unresolved),
            'already_stated_in_standard_T3': west(R, NH, stated),
            'database_or_documentation_fact_T5': west(R, NH, lambda x: x['target'] == 'T5'),
            'share_with_unresolved_decisions_remaining': west(R, NH, is_open)},
        'refused_or_redirected_among_T1_T2': {
            'weighted_pct': west(R, NH, lambda x: x['adequacy'] == 'R2', unresolved),
            'raw': [sum(x['adequacy'] == 'R2' for x in T12), len(T12)]},
        'note': 'Weighted estimates are [estimate, 95% CI low, 95% CI high] in %. '
                'Labels count only when both judge passes agree.',
    }
    (out / 'audit_numbers.json').write_text(json.dumps(nums, indent=1) + '\n')
    print(json.dumps(nums, indent=1))


if __name__ == '__main__':
    main()
