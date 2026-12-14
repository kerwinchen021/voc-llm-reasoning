"""Question-block nested predictions for shrinkage, without reading test outcomes."""
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_models import fit,predict
from scripts.mean_gain_data import historical_controls as earlier_controls
from scripts.train_restart_risk import cached


def historical_controls(new):
    rows,hashes=earlier_controls(new);path=Path('artifacts/mean-gain-control-20261112/run/REPORT.json');report=json.loads(path.read_text())
    require(len(report['trials'])==1,'Changed single mean ablation')
    for point in report['trials'][0]['operating_points']:
        aa=point['actions'];q=float(np.mean([r['observed'][a][0] for r,a in zip(new,aa)]));t=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(new,aa)]))
        require(len(aa)==256 and abs(q-point['mc_accuracy'])<1e-12 and abs(t-point['mc_full_generated_tokens'])<1e-9,'Mean ablation changed')
        rows.append(dict(name=f'mean-control:price{point["price"]}',mc_accuracy=q,mc_full_generated_tokens=t))
    require(len(rows)==270,'Retain all30 previous settings at9 prices');hashes[str(path)]=digest(path)
    return rows,hashes


def prepare(root,new,output):
    root,output=Path(root),Path(output);output.mkdir(exist_ok=False)
    old=cached();items=old+new;priors=json.loads((root/'model/PRIOR_VALUES.json').read_text())
    hidden=np.r_[np.load(root/'model/old-features.npy',allow_pickle=False),np.load(root/'training/features.npy',allow_pickle=False)]
    require(len(old)==640 and len(new)==256 and len(priors)==896,'Changed nested fitting bank')
    result={};proof=[]
    for outer in range(4):
        train_blocks=[b for b in range(32) if b%4!=outer];inner_membership={b:j%3 for j,b in enumerate(train_blocks)}
        predictions={};outer_folder=output/f'outer-{outer}';outer_folder.mkdir()
        for inner in range(3):
            held=[i for i in range(256) if i//8 in inner_membership and inner_membership[i//8]==inner]
            new_fit=[i for i in range(256) if i//8 in inner_membership and inner_membership[i//8]!=inner]
            ids=list(range(640))+[640+i for i in new_fit];test=[640+i for i in held]
            require(len(new_fit)==128 and len(test)==64 and all((i//8)%4!=outer for i in new_fit+held),'Nested fold includes outer held questions')
            model=fit([items[i] for i in ids],[priors[i] for i in ids],'full_ridge1000',hidden=hidden[ids])
            values=predict(model,[items[i]['state'] for i in test],[priors[i] for i in test],hidden=hidden[test])
            predictions.update({items[i]['state']['problem_id']:v for i,v in zip(test,values)})
            path=outer_folder/f'inner-{inner}.json';path.write_text(json.dumps(model,allow_nan=False)+'\n')
            proof.append(dict(outer_fold=outer,inner_fold=inner,model_path=path.relative_to(output).as_posix(),model_sha256=digest(path),
                old_fitting_questions=640,new_fit_ids=[new[i]['state']['problem_id'] for i in new_fit],
                inner_held_ids=[new[i]['state']['problem_id'] for i in held],
                outer_held_ids=[new[i]['state']['problem_id'] for i in range(256) if (i//8)%4==outer]))
        require(len(predictions)==192,'Incomplete inner OOF bank')
        (outer_folder/'OOF_PREDICTIONS.json').write_text(json.dumps(predictions,allow_nan=False)+'\n');result[outer]=predictions
        print(json.dumps(dict(nested_outer_complete=outer,new_training_questions=192)),flush=True)
    (output/'FOLDS.json').write_text(json.dumps(proof,indent=2)+'\n')
    return result
