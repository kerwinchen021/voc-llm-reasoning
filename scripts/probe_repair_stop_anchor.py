"""One training-only STOP-anchor probe; never changes or launches a paid run."""
from pathlib import Path
import argparse,copy,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_head import budget_accuracy
from scripts.dense_stop_design import PRICES
from scripts.paired_repair_plan import plan
from scripts.train_dense_stop import observed
from voc_controller.state import State

FIRST=Path('artifacts/dense-stop-20261113/run')
REGISTER=Path('artifacts/repair-stop-anchor-20261113/REGISTRATION.json')


def anchor(values,stop_probability,actions):
    """Use a separately frozen STOP forecast with the same conditional rates."""
    p=float(stop_probability);require(0<=p<=1,'Invalid STOP forecast');out=copy.deepcopy(values)
    out['STOP'].update(probability=p,gain_over_stop=0.)
    for a in actions[1:]:
        r=out[a]['conditional_repair_probability'];h=out[a]['conditional_harm_probability']
        q=(1-p)*r+p*(1-h);require(0<=q<=1,'Invalid anchored probability')
        out[a].update(probability=q,gain_over_stop=q-p)
    return out


def probe(public,output):
    public,output=Path(public),Path(output);registration=json.loads(REGISTER.read_text())
    require(registration['probe_source_sha256']==digest(__file__),'Probe differs from preregistered fixed transform')
    require(not output.exists(),'Never replace a completed probe')
    if (public/'IMPORT_FULL.json').exists():
        require(not json.loads((public/'IMPORT_FULL.json').read_text())['test_measurement_present'],'Run probe before new test unblinding')
    audit=json.loads((public/'TRAINING_AUDIT.json').read_text());require(audit['status']=='passed','Require independently audited complete models')
    head=json.loads((FIRST/'model/PRIMARY_LOCK.json').read_text())['head_kind'];prior=FIRST/'model'/head
    anchor_values=json.loads((prior/'OOF_PREDICTIONS.json').read_text());folds=json.loads((prior/'FOLDS.json').read_text())
    require(digest(prior/'OOF_PREDICTIONS.json')==registration['stop_oof_sha256'],'STOP anchor source changed')
    packages=[];reports=[];sources={str(prior/'OOF_PREDICTIONS.json'):digest(prior/'OOF_PREDICTIONS.json')}
    for name in ('round-short','round-long'):
        folder=public/'run'/name
        if not (folder/'PRIMARY_LOCK.json').exists():continue
        require(name in audit['rounds'],'Unaudited parent round')
        report=json.loads((folder/'PRIMARY_LOCK.json').read_text());require(report['status']=='complete' and not report['test_outcomes_read'],'Not a completed fitting-only parent')
        require(json.loads((folder/'FOLDS.json').read_text())==folds,'Anchor and conditional folds differ')
        package=FIRST/'training' if name=='round-short' else public/'run/training-long'
        items=json.loads((package/'new-training-items.json').read_text());require(len(items)==128,'Changed new-question bank')
        packages.append(items);reports.append((name,report,folder))
    require(bool(reports),'No complete parent');items=packages[-1];ids=[r['state']['problem_id'] for r in items];states=[State.from_dict(r['state']) for r in items]
    require(set(ids)==set(anchor_values),'STOP anchor bank changed');controls=[]
    for name,report,folder in reports:
        for row in report['controls']+report['operating_points']:
            o=observed(items,row['actions'])
            require(abs(o['mc_accuracy']-row['mc_accuracy'])<1e-10 and abs(o['mc_full_generated_tokens']-row['mc_full_generated_tokens'])<1e-8,'Parent bank/score changed')
            controls.append(dict(name=name+':'+row.get('name',str(row.get('price'))),actions=row['actions'],**o))
    cap=next(r for r in reports[-1][1]['controls'] if r['name']=='Fixed_CONTINUE512')['mc_full_generated_tokens']
    baseline=budget_accuracy([r['mc_full_generated_tokens'] for r in controls],[r['mc_accuracy'] for r in controls],cap)
    output.mkdir(parents=True);results=[]
    for name,report,folder in reports:
        paths=[folder/'OOF_PREDICTIONS.json',folder/'resource-model.json',folder/'PRIMARY_LOCK.json',folder/'FOLDS.json']
        sources.update({str(p):digest(p) for p in paths});raw=json.loads(paths[0].read_text());require(set(raw)==set(ids),'Changed parent OOF bank')
        menu=tuple(report['allowed_actions']);values={pid:anchor(raw[pid],anchor_values[pid]['STOP']['probability'],menu) for pid in ids}
        vs=[values[pid] for pid in ids];cost=json.loads(paths[1].read_text());rows=[]
        for price in (0.,*PRICES):
            aa=sum((plan(vs[b:b+8],states[b:b+8],cost,price,actions=menu)[0] for b in range(0,128,8)),[])
            rows.append(dict(price=price,actions=aa,**observed(items,aa)))
        positive=rows[1:];score=budget_accuracy([r['mc_full_generated_tokens'] for r in positive],[r['mc_accuracy'] for r in positive],cap)
        gap=100*(score-baseline) if np.isfinite([score,baseline]).all() else None
        ref_accuracy=report['reference']['mc_accuracy'];eligible=[r for r in positive if r['mc_accuracy']>=ref_accuracy-1e-12]
        primary=min(eligible or positive,key=lambda r:(0 if eligible else -r['mc_accuracy'],r['mc_full_generated_tokens'],r['price']))
        results.append(dict(parent=name,allowed_actions=list(menu),operating_points=rows,same_token_advantage_pp=gap,
            engineering_gate_passed=bool(gap is not None and gap>=2.),primary_price=primary['price']))
        (output/(name+'-OOF_PREDICTIONS.json')).write_text(json.dumps(values,allow_nan=False)+'\n')
    passing=[r for r in results if r['engineering_gate_passed']]
    chosen=max(passing,key=lambda r:(r['same_token_advantage_pp'],r['parent'])) if passing else None
    result=dict(status='complete',rounds=results,controls=controls,reference_token_cap=cap,baseline_frontier_accuracy=float(baseline),
        engineering_gate_passed=bool(passing),chosen_parent=chosen['parent'] if chosen else None,
        source_sha256=digest(__file__),registration_sha256=digest(REGISTER),input_sha256=sources,
        new_gpu_training=False,new_outcomes_generated=False,new_test_outcomes_used=False,
        scope='Development-only fixed replacement of STOP forecast; conditional repair/harm and lengths remain unchanged. All completed parent controls and raw parent prices remain in the comparator. Shared upstream training/selection is not a nested or independent performance estimate. No paid inference is launched by this probe.')
    (output/'PROBE.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=probe(a.public,a.output)
    print(json.dumps(dict(status=r['status'],gate_passed=r['engineering_gate_passed'],chosen_parent=r['chosen_parent'])))
