"""Descriptive fitting/held-out gap on the same256 questions; no policy selection."""
import json
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.stop_gain_lora import ART, INPUT
from scripts.validate_transition_gain import value_metrics


def diagnose():
    require(json.loads((ART/'TRAINING_AUDIT.json').read_text())['status'] == 'passed', 'Audit serialized predictions first')
    new = json.loads(INPUT.read_text())
    oof = json.loads((ART/'run/model/OOF_PREDICTIONS.json').read_text())
    final = json.loads((ART/'run/model/FINAL_FITTING_PREDICTIONS.json').read_text())
    metrics = {}
    for name, predictions in (('question_held_out', oof), ('final_in_sample_only', final)):
        values = [predictions[row['state']['problem_id']] for row in new]
        result = value_metrics(new, values)
        result['stop_probability_mc_mse'] = float(np.mean([(value['STOP']['probability']-row['observed']['STOP'][0])**2
            for row, value in zip(new, values)]))
        metrics[name] = result
    return dict(status='descriptive_complete', source_sha256=digest(__file__), same_questions=256,
        labels='Existing two-repeat training MC outcomes',
        models_compared='Four832-question OOF models versus one896-question final fitting model; model/training sample counts differ.',
        metrics=metrics, independent_test_result=False, used_to_select_policy_or_gate=False, new_gpu_started=False,
        source_model_sha256={name: digest(ART/'run/model'/name) for name in ('OOF_PREDICTIONS.json', 'FINAL_FITTING_PREDICTIONS.json')},
        scope='Compare predictions on the same256training questions. Final fitting predictions see those labels and cannot establish performance; descriptive generalization-gap diagnostic, not proof that label noise is the only cause.')


if __name__ == '__main__':
    result = diagnose(); (ART/'GENERALIZATION_DIAGNOSTICS.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['metrics']))
