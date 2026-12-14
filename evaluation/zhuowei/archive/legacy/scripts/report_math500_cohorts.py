"""Compare the original ten MATH-500 questions, the next forty, and all fifty.

Each row in per_question.csv represents one method on one question. Accuracy
and deployment costs are averaged over the two paired outcomes for the chosen
action. Fixed-budget CoT has one observed outcome per question. The combined
table gives every question equal weight.
"""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.audit_compare_study import audit_collection
from scripts.report_math500 import baseline_rows, check_protocol, policy_rows, read_json
from voc_controller.pipeline import read_jsonl
from voc_controller.tradeoff import _fixed, _replay


METRICS = ('accuracy', 'mean_generated_tokens', 'mean_solver_seconds')


def cohort_tables(baseline_dir, comparison_dir, pilot_dir, ordered_ids):
    baseline = read_json(baseline_dir, 'manifest.json')
    pilot = read_json(pilot_dir, 'manifest.json')
    comparison, states, rollouts, _ = audit_collection(comparison_dir, 'compare')
    ids = check_protocol(baseline, comparison)
    if (len(ordered_ids) != 50 or set(ordered_ids) != ids or baseline['dataset']['ids'] != ordered_ids
            or comparison['dataset']['ids'] != ordered_ids or pilot['dataset']['ids'] != ordered_ids[:10]):
        raise ValueError('Expected the seed-ordered pilot ten followed by the forty additional questions')
    if (baseline['config']['seeds'] != [42] or baseline['dataset']['selection_seed'] != 42
            or comparison['dataset']['selection_seed'] != 42 or pilot['dataset']['selection_seed'] != 42
            or comparison['settings']['repeats'] != 2):
        raise ValueError('Expected seed 42 and two paired action repeats')
    expected = baseline_rows(baseline_dir, baseline, ids) + policy_rows(comparison_dir, comparison, ids)
    expected_pilot = baseline_rows(pilot_dir, pilot, set(ordered_ids[:10]))

    # All outcome and deployment-cost fields below use the same replay as the
    # native comparison. A control call runs once per problem, not per repeat.
    outcomes = defaultdict(list)
    for r in rollouts:
        outcomes[r['state_id'], r['action']].append(r)
    policies = _fixed(states, outcomes)
    for name in comparison['frozen_models']:
        def saved_choice(item, policy=name):
            choice = item['policies'][policy]
            return choice['action'], choice['controller_s'], choice.get('overhead', {})
        policies[name] = _replay(states, outcomes, saved_choice)

    by_method = defaultdict(dict)
    for name, rows in policies.items():
        for item, row in zip(states, rows):
            seconds = row['full_solver_s'] + item['eligibility_s'] + row['controller_s_cpu']
            by_method[name][item['state']['problem_id']] = dict(
                action=row['action'], outcomes=2, accuracy=row['accuracy'],
                mean_generated_tokens=row['full_generated_tokens'], mean_solver_seconds=seconds)
    for r in read_jsonl(baseline_dir / 'records.jsonl'):
        by_method[f"CoT {r['reasoning_budget']}"][r['problem_id']] = dict(
            action='', outcomes=1, accuracy=int(r['correct']),
            mean_generated_tokens=r['cost']['generated_tokens'], mean_solver_seconds=r['cost']['solver_s'])

    question_rows = []
    for i, problem_id in enumerate(ordered_ids, start=1):
        for method in expected:
            name = method['method']
            values = by_method[name][problem_id]
            question_rows.append(dict(position=i, cohort='pilot10' if i <= 10 else 'additional40',
                                      problem_id=problem_id, method=name, **values))
    summary = []
    for cohort in ('pilot10', 'additional40', 'pooled50'):
        for method in expected:
            name = method['method']
            rows = [r for r in question_rows if r['method'] == name and
                    (r['cohort'] == cohort or cohort == 'pooled50')]
            means = {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
            summary.append(dict(cohort=cohort, method=name, questions=len(rows),
                                scored_outcomes=sum(r['outcomes'] for r in rows),
                                correct_outcomes=sum(round(r['accuracy'] * r['outcomes']) for r in rows),
                                **means))
    reconcile(summary, expected_pilot, 'pilot10')
    reconcile(summary, expected, 'pooled50')
    return question_rows, summary


def reconcile(summary, reference, cohort):
    mapping = {r['method']: r for r in summary if r['cohort'] == cohort}
    names = [r['method'] for r in reference]
    if len(names) != len(set(names)) or (cohort == 'pooled50' and set(mapping) != set(names)):
        raise ValueError(f'Methods do not match the {cohort} reference')
    for row in reference:
        result = mapping[row['method']]
        if result['questions'] != int(row['questions']) or not all(
                math.isclose(result[m], float(row[m]), rel_tol=1e-11, abs_tol=1e-11) for m in METRICS):
            raise ValueError(f"Question-level results disagree with {cohort} reference for {row['method']}")


def report(baseline, comparison, pilot_baseline, ordered_ids, methods, output):
    tables = cohort_tables(baseline, comparison, pilot_baseline, ordered_ids.read_text().splitlines())
    with methods.open(newline='') as f:
        reconcile(tables[1], list(csv.DictReader(f)), 'pooled50')
    if output.exists():
        raise FileExistsError(f'Choose a new report directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / 'cohorts'
        result.mkdir()
        for name, rows in zip(('per_question.csv', 'cohorts.csv'), tables):
            with (result / name).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        result.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'comparison', 'pilot-baseline', 'ordered-ids', 'methods', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    report(**vars(parser.parse_args()))
