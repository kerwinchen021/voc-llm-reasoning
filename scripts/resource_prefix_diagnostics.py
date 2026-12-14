"""Compare exact causal token prefixes within each resource-study backbone."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json

from scripts.audit_compare_study import require


def summarize_prefixes(records):
    """Use saved states only; never inspect answers or correctness."""
    grouped = defaultdict(lambda: defaultdict(dict))
    for record in records:
        configuration = record['configuration_id']
        model, _ = configuration.split('::', 1)
        state = record['state']
        tokens = [state['prompt'], state['reasoning']]
        prefix_hash = hashlib.sha256(
            json.dumps(tokens, separators=(',', ':')).encode()
        ).hexdigest()
        key = (state['problem_id'], record['repeat'])
        existing = grouped[model][key]
        require(configuration not in existing,
                'Duplicate resource configuration/question prefix record')
        existing[configuration] = prefix_hash

    reports = {}
    for model, questions in sorted(grouped.items()):
        configurations = sorted(set.union(*(set(q) for q in questions.values())))
        require(all(set(q) == set(configurations) for q in questions.values()),
                'Incomplete cross-configuration prefix coverage')
        histogram = Counter(len(set(q.values())) for q in questions.values())
        pairs = []
        for first, second in combinations(configurations, 2):
            same = sum(q[first] == q[second] for q in questions.values())
            pairs.append({'first': first, 'second': second,
                          'same_exact_prefix_questions': same,
                          'question_repeat_count': len(questions)})
        reports[model] = {
            'question_repeat_count': len(questions),
            'configuration_count': len(configurations),
            'identical_across_all_configurations': histogram.get(1, 0),
            'differing_across_configurations': len(questions) - histogram.get(1, 0),
            'unique_prefix_count_histogram': dict(sorted(histogram.items())),
            'pairwise_agreement': pairs,
        }
    require(bool(reports), 'No resource prefixes supplied')
    return {
        'models': reports,
        'comparison_basis': 'Exact saved prompt and reasoning token IDs within each backbone.',
        'outcomes_used': False,
        'differences_filtered_out': False,
        'scope': 'Descriptive prefix reproducibility; no configuration is removed or regraded.',
    }
