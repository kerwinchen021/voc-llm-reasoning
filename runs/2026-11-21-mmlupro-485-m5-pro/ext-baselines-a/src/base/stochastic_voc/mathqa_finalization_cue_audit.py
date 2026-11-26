"""Report paired uncertainty and accounting for the frozen STOP cue screen."""

import argparse
from pathlib import Path

import numpy as np

from stochastic_voc import mathqa_finalization_cue_development as cue
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs


REG = cue.REG.with_name('PAIRED_AUDIT_ADDENDUM.json')
OUT = cue.OUT / 'PAIRED_AUDIT.json'


def register():
    if REG.exists():
        raise FileExistsError(REG)
    assert not (cue.OUT / 'AUDIT.json').exists()
    files = (Path(__file__), cue.REG, cue.source.REG, cue.source.OUTPUT / 'AUDIT.json')
    write(REG, dict(created=utc(), grades_opened=False,
        scope='Resample whole questions with their recorded paired inference seeds. Compare the '
              'equation cue with its independently regenerated same-prefix control. Check both '
              'for agreement against the original full schedule. Replace only the selected '
              'paths to describe the token and accuracy contribution to the earlier 896-question workload.',
        sha256={str(p): digest(p) for p in files}))


def audit():
    verify_inputs(REG, digest(REG))
    plan, baseline = cue.records()
    config = verify_inputs(cue.REG, digest(cue.REG))
    measured = cue.read(cue.OUT / 'AUDIT.json')
    assert measured['registration_sha256'] == digest(cue.REG)
    order = {q: i for i, q in enumerate(plan['ids'])}
    shape = (len(order), len(plan['seeds']))
    selected = np.zeros(shape, dtype=bool)
    delta = np.zeros((*shape, 2))
    paid = np.zeros((*shape, 2, 2))
    base = np.zeros((*shape, 2))
    extra_input = np.zeros(shape)
    hashes = {}
    matches = dict(grade=0, tokens=0)
    for (q, seed), r in baseline.items():
        base[order[q], plan['seeds'].index(seed)] = r['correct'], r['output_tokens']
    for offset in range(0, len(config['cases']), 8):
        path = cue.OUT / f'{offset // 8:03d}.json'
        hashes[str(path)] = digest(path)
        b = cue.read(path)
        assert b['cases'] == config['cases'][offset:offset + 8]
        assert b['registration_sha256'] == digest(cue.REG)
        for i, (q, seed) in enumerate(b['cases']):
            idx = order[q], plan['seeds'].index(seed)
            assert not selected[idx]
            selected[idx] = True
            old, new = [b['arms'][x]['terminal'][i] for x in cue.SUFFIXES]
            paid[idx] = [[m['grade'], m['tokens']] for m in (old, new)]
            delta[idx] = paid[idx][1] - base[idx]
            extra_input[idx] = b['arms']['equation_cue']['first_input'][i] - b['arms']['standard']['first_input'][i]
            matches['grade'] += int(paid[idx][0, 0] == base[idx][0])
            matches['tokens'] += int(paid[idx][0, 1] == base[idx][1])
    assert int(selected.sum()) == measured['paired_states']
    physical = paid[selected].mean(axis=0)
    assert np.allclose(physical, np.asarray(measured['paired_means'])[:, :2])
    count = selected.sum(axis=1)
    present = count > 0
    observed = (paid[:, :, 1] - paid[:, :, 0]).sum(axis=1)[present]
    rng = np.random.default_rng(102277)
    indexes = rng.integers(present.sum(), size=(16000, present.sum()))
    accuracy = observed[indexes, 0].sum(axis=1) / count[present][indexes].sum(axis=1)
    actual_time = measured['measured_component_seconds']
    report = dict(created=utc(), registration_sha256=digest(REG), source_sha256=digest(cue.OUT / 'AUDIT.json'),
        physical_accuracy_difference=float(physical[1, 0] - physical[0, 0]),
        physical_accuracy_ci95=np.quantile(accuracy, [.025, .975]).tolist(),
        physical_token_saving=float(1 - physical[1, 1] / physical[0, 1]),
        component_time_saving=float(1 - actual_time[1] / actual_time[0]),
        whole_development_baseline=base.mean(axis=(0, 1)).tolist(),
        whole_development_reconstruction=(base + delta).mean(axis=(0, 1)).tolist(),
        seed_deltas_reconstructed=delta.mean(axis=0).tolist(),
        count=measured['paired_states'], standard_matches_original=matches,
        added_submitted_tokens_at_first_finalization=float(extra_input[selected].mean()), batch_hashes=hashes)
    write(OUT, report)
    print({k: v for k, v in report.items() if k != 'batch_hashes'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'audit'))
    {'register': register, 'audit': audit}[parser.parse_args().mode]()
