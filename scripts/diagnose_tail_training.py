"""OOF action-value diagnostics only; no new deployment money/time result."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, available
from scripts.train_joint_actions_v2 import scores
from voc_controller.state import State


def diagnose(root):
    root = Path(root); items = json.loads((root/'training/new-training-items.json').read_text())
    predictions = json.loads((root/'model/OOF_PREDICTIONS.json').read_text())
    require(len(predictions) == len(items) and len(items) in (64, 96, 128), 'Incomplete held-training predictions')
    pairs = []; decisions = []; counts = {a: 0 for a in ACTION_IDS}
    for r in items:
        s = State.from_dict(r['state']); p = predictions[s.problem_id]
        eligible = [a for a in available(s) if a in r['observed']]
        chosen = min(eligible, key=lambda a: (-p[a]['probability'], p[a]['action_tokens'], ACTION_IDS.index(a)))
        ref = REFERENCE if REFERENCE in eligible else 'STOP'; counts[chosen] += 1
        decisions.append([r['observed'][chosen][0], r['observed'][ref][0], max(r['observed'][a][0] for a in eligible)])
        for a in eligible: pairs.append([p[a]['probability'], r['observed'][a][0]])
    pairs = np.array(pairs); decisions = np.array(decisions); bins = []
    bin_ids = np.minimum((pairs[:, 0]*10).astype(int), 9)
    for j in range(10):
        selected = bin_ids == j
        if selected.any(): bins.append({'probability_lower': j/10, 'count': int(selected.sum()),
            'mean_predicted_success': float(pairs[selected, 0].mean()), 'mean_uniform_rollout_success': float(pairs[selected, 1].mean())})
    result = {'scope': 'Training-only question-OOF action diagnostics. No model is selected or modified; no new mixed-plan GPU measurement.',
        'questions': len(items), 'prediction_scores': scores(items, predictions, list(range(len(items)))),
        'accuracy_only_mc_success': float(decisions[:, 0].mean()), 'fixed512_mc_success': float(decisions[:, 1].mean()),
        'accuracy_only_action_counts': counts, 'calibration_bins': bins,
        'finite_rollout_hindsight_best_mc_success': float(decisions[:, 2].mean()),
        'accuracy_only_gap_to_finite_rollout_hindsight_pp': float(100*(decisions[:, 2]-decisions[:, 0]).mean()),
        'hindsight_warning': 'Maximum over noisy two-repeat action means is optimistically biased. This is not true oracle accuracy, a physical-cost oracle or held-smoke evidence.',
        'input_sha256': {str(p): digest(p) for p in (root/'training/new-training-items.json', root/'model/OOF_PREDICTIONS.json')},
        'source_sha256': digest(__file__)}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--output', required=True); a = p.parse_args()
    r = diagnose(a.root); Path(a.output).write_text(json.dumps(r, indent=2)+'\n'); print(json.dumps(r['prediction_scores']))
