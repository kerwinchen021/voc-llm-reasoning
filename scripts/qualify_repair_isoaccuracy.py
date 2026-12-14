"""Training-only qualification for the user's matched-quality token objective."""
from pathlib import Path
import argparse,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.train_dense_stop import observed

REG=Path('artifacts/isoaccuracy-qualification-20261113/REGISTRATION.json')


def qualify(public,output):
    public,output=Path(public),Path(output);reg=json.loads(REG.read_text())
    require(reg['source_sha256']==digest(__file__) and not output.exists(),'Frozen qualification source or unused output required')
    if (public/'IMPORT_FULL.json').exists():require(not json.loads((public/'IMPORT_FULL.json').read_text())['test_measurement_present'],'Qualify before new test unblinding')
    require(json.loads((public/'TRAINING_AUDIT.json').read_text())['status']=='passed'
        and json.loads((public/'LONG_LABEL_AUDIT.json').read_text())['collection_complete'],'Require audited full training bank/models')
    root=public/'run';path=root/'round-long/PRIMARY_LOCK.json';long=json.loads(path.read_text());short=json.loads((root/'round-short/PRIMARY_LOCK.json').read_text())
    require(not long['test_outcomes_read'] and long['allowed_actions']==['STOP','CONTINUE128','CONTINUE512','CONTINUE1536'],'Changed four-action parent')
    items=json.loads((root/'training-long/new-training-items.json').read_text());require(len(items)==128,'Changed new fitting questions')
    # Keep both complete control banks and the earlier short-model prices.
    # Positive long prices are the candidate family, never its own controls.
    controls=long['controls']+short['controls']+short['operating_points']
    for r in controls+long['operating_points']:
        actual=observed(items,r['actions'])
        require(abs(actual['mc_accuracy']-r['mc_accuracy'])<1e-10 and abs(actual['mc_full_generated_tokens']-r['mc_full_generated_tokens'])<1e-8,'Qualification scores do not reproduce')
    target=long['reference']['mc_accuracy']
    base=minimum_cost_at_quality(np.array([r['mc_full_generated_tokens'] for r in controls])[:,None],
        np.array([r['mc_accuracy'] for r in controls])[:,None],target)[0]
    eligible=[r for r in long['operating_points'][1:] if r['mc_accuracy']>=target-1e-12]
    chosen=min(eligible,key=lambda r:(r['mc_full_generated_tokens'],r['price'])) if eligible else None
    if chosen:require(chosen['price']==long['primary_price'],'Matched-quality primary differs from existing training rule')
    saving=100*(1-chosen['mc_full_generated_tokens']/base) if chosen and np.isfinite(base) else None
    passed=bool(saving is not None and saving>=15.)
    result=dict(status='complete',qualification_passed=passed,rule='At least15% fewer full generated tokens at Fixed512 training-MC quality versus complete available control envelope.',
        target_mc_accuracy=target,baseline_minimum_tokens=float(base) if np.isfinite(base) else None,
        selected_price=chosen['price'] if chosen else None,selected_mc_accuracy=chosen['mc_accuracy'] if chosen else None,
        selected_tokens=chosen['mc_full_generated_tokens'] if chosen else None,token_saving_percent=saving,
        original_same_token_advantage_pp=long['same_token_advantage_pp'],original_engineering_gate_passed=long['engineering_gate_passed'],
        new_gpu_training=False,new_test_outcomes_used=False,source_sha256=digest(__file__),registration_sha256=digest(REG),
        input_sha256={str(p):digest(p) for p in [path,root/'round-short/PRIMARY_LOCK.json',root/'training-long/new-training-items.json',public/'TRAINING_AUDIT.json',public/'LONG_LABEL_AUDIT.json']},
        controls=controls,positive_operating_points=long['operating_points'][1:],
        scope='Additional development-only qualification for a different resource objective; does not replace the original+2pp gate or turn a failed registered study into success. A passing sample-MC quality match is not population equivalence. Requires separately frozen fresh physical measurement withinUSD80 before any new efficiency claim.')
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=qualify(a.public,a.output)
    print(json.dumps({k:r[k] for k in ('status','qualification_passed','selected_price','token_saving_percent')}))
