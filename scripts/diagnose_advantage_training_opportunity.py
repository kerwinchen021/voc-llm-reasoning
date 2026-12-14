"""Training-only action opportunity/ranking diagnostic; no new deployable policy."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl


def diagnose(root):
    root=Path(root)
    require(json.loads((root.parent/'AUDIT.json').read_text())['status']=='passed','Use audited fitting data')
    items=json.loads((root/'training/new-training-items.json').read_text())
    lock=json.loads((root/'model/PRIMARY_LOCK.json').read_text())
    oof_path=root/'model'/lock['primary_kind']/'OOF_PREDICTIONS.json'
    oof=json.loads(oof_path.read_text())
    ids=[r['state']['problem_id'] for r in items]
    require(len(ids)==len(set(ids))==256,'Changed new training bank')
    outcomes={pid:{} for pid in ids}
    for batch in read_jsonl(root/'training/resource-batches.jsonl'):
        if batch['kind']!='uniform':continue
        action=batch['target_action_id'];repeat=batch['repeat']
        for q in batch['queries']:
            pid=q['state']['problem_id'];item=items[ids.index(pid)]
            if action not in item['observed']:continue
            require(q['decision']['action_id']==action and repeat in (0,1),'Changed paired action')
            bucket=outcomes[pid].setdefault(action,{})
            require(repeat not in bucket,'Duplicate paired action')
            bucket[repeat]=(int(q['correct']),q['action_record']['cost']['generated_tokens'])
    oracle=[];oracle_tokens=[];leave_repeat=[];leave_tokens=[];gap_true=[];gap_pred=[]
    stop=[];reference=[];correct_pair_ranks=[];action_rows={};disagreement=0
    for item in items:
        pid=item['state']['problem_id'];observed=item['observed'];actions=list(observed)
        for action in actions:
            pair=outcomes[pid][action];require(set(pair)=={0,1},'Lost repeat')
            require(abs(np.mean([x[0] for x in pair.values()])-observed[action][0])<1e-12
                and abs(np.mean([x[1] for x in pair.values()])/1024-observed[action][1])<1e-12,'Reconstructed paired label differs')
        key=lambda a:(-observed[a][0],observed[a][1],actions.index(a))
        best=min(actions,key=key);oracle.append(observed[best][0]);oracle_tokens.append(len(item['state']['reasoning'])+1024*observed[best][1])
        stop.append(observed['STOP'][0]);reference.append(observed.get('CONTINUE512',observed['STOP'])[0])
        selected=[]
        for held in (0,1):
            fit=1-held
            chosen=min(actions,key=lambda a:(-outcomes[pid][a][fit][0],outcomes[pid][a][fit][1],actions.index(a)))
            selected.append(chosen);leave_repeat.append(outcomes[pid][chosen][held][0]);leave_tokens.append(len(item['state']['reasoning'])+outcomes[pid][chosen][held][1])
        disagreement+=selected[0]!=selected[1]
        for a in actions:
            if a=='STOP':continue
            truth=observed[a][0]-observed['STOP'][0];pred=oof[pid][a]['gain_over_stop']
            gap_true.append(truth);gap_pred.append(pred)
            action_rows.setdefault(a,[]).append((truth,pred))
        for i,a in enumerate(actions):
            for b in actions[i+1:]:
                delta=observed[a][0]-observed[b][0]
                if abs(delta)<1e-12:continue
                predicted=oof[pid][a]['gain_over_stop']-oof[pid][b]['gain_over_stop']
                correct_pair_ranks.append(.5 if abs(predicted)<1e-12 else float(delta*predicted>0))
    operating=next(m for m in lock['all_models'] if m['kind']==lock['primary_kind'])['operating_points']
    checked=[]
    for point in operating:
        aa=point['actions'];require(len(aa)==len(items),'Incomplete OOF plan')
        accuracy=float(np.mean([r['observed'][a][0] for r,a in zip(items,aa)]))
        tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(items,aa)]))
        require(abs(accuracy-point['mc_accuracy'])<1e-12 and abs(tokens-point['mc_full_generated_tokens'])<1e-9,'Saved OOF operating point differs')
        checked.append(dict(price=point['price'],training_mc_accuracy=accuracy,training_mc_full_tokens=tokens,
            optimistic_two_repeat_oracle_gap_pp=100*(float(np.mean(oracle))-accuracy)))
    primary=next(p for p in checked if p['price']==lock['primary_price'])
    truth,pred=np.asarray(gap_true),np.asarray(gap_pred)
    return dict(status='complete_training_only_diagnostic',source_sha256=digest(__file__),
        questions=256,model_kind=lock['primary_kind'],primary_price=lock['primary_price'],new_test_outcomes_used=False,
        any_model_refitted=False,any_policy_deployed=False,physical_gpu_savings_estimated=False,
        source_files_sha256={str(p):digest(p) for p in (root/'training/new-training-items.json',root/'training/resource-batches.jsonl',root/'model/PRIMARY_LOCK.json',oof_path)},
        training_stop_accuracy=float(np.mean(stop)),training_fixed512_accuracy=float(np.mean(reference)),
        optimistic_same_sample_action_oracle_accuracy=float(np.mean(oracle)),
        optimistic_same_sample_action_oracle_full_tokens=float(np.mean(oracle_tokens)),
        leave_one_repeat_out_action_selection_accuracy=float(np.mean(leave_repeat)),
        leave_one_repeat_out_action_selection_full_tokens=float(np.mean(leave_tokens)),
        opposite_repeat_action_disagreement_fraction=disagreement/len(items),
        non_stop_gain_rmse=float(np.sqrt(np.mean((truth-pred)**2))),
        non_stop_gain_spearman=float(spearmanr(truth,pred).statistic),
        unequal_observed_outcome_action_pair_ranking_accuracy=float(np.mean(correct_pair_ranks)),
        unequal_observed_outcome_action_pairs=len(correct_pair_ranks),
        per_action={a:dict(rows=len(v),observed_mean_gain=float(np.mean(np.asarray(v)[:,0])),
            predicted_mean_gain=float(np.mean(np.asarray(v)[:,1])),gain_rmse=float(np.sqrt(np.mean((np.asarray(v)[:,0]-np.asarray(v)[:,1])**2)))) for a,v in action_rows.items()},
        primary=primary,all_registered_training_operating_points=checked,
        scope='Training diagnostics only. The same-sample best-action oracle is optimistically biased by two-repeat maximization and is not an achievable bound. Leave-one-repeat-out chooses using paid outcomes of all eligible actions on one repeat and scores the other; it is not a deployable controller or an independent question test. OOF residual heads exclude new questions; physical calibration is fitting-side, not wholly nested. No physical serving claim follows.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='artifacts/advantage-voc-20261112/run');p.add_argument('--output',default='artifacts/advantage-development-opportunity-20261112/REPORT.json');a=p.parse_args()
    r=diagnose(a.root);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:r[k] for k in ('status','training_fixed512_accuracy','optimistic_same_sample_action_oracle_accuracy','leave_one_repeat_out_action_selection_accuracy','unequal_observed_outcome_action_pair_ranking_accuracy')}))
