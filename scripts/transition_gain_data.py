"""Reconstruct actual paired joint labels and replay earlier training controls."""
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from voc_controller.state import State

HISTORICAL_REPORTS = (
    Path('artifacts/advantage-reweight-development-20261112/run/REPORT.json'),
    Path('artifacts/stage-cost-development-20261112/run/REPORT.json'),
    Path('artifacts/nonlinear-gain-development-20261112/run-2/REPORT.json'),
)


def paired_items(new, batches):
    by_id={r['state']['problem_id']:r for r in new};samples={pid:{} for pid in by_id}
    for batch in batches:
        if batch['kind']!='uniform':continue
        action,repeat=batch['target_action_id'],batch['repeat']
        require(repeat in (0,1),'Unexpected paired repeat')
        for query in batch['queries']:
            pid=query['state']['problem_id'];item=by_id[pid]
            if action not in item['observed']:continue
            require(State.from_dict(query['state']).id==State.from_dict(item['state']).id
                and query['decision']['action_id']==action
                and query['action_record']['correct']==query['correct'],'Paired intervention differs')
            target=samples[pid].setdefault(action,{})
            require(repeat not in target,'Duplicate paired action observation')
            target[repeat]=(int(query['correct']),query['action_record']['cost']['generated_tokens'])
    result=[]
    for item in new:
        pairs={}
        for action,observed in item['observed'].items():
            records=samples[item['state']['problem_id']][action]
            require(set(records)=={0,1} and abs(np.mean([v[0] for v in records.values()])-observed[0])<1e-12
                and abs(np.mean([v[1] for v in records.values()])/1024-observed[1])<1e-12,
                'Actual paired labels do not match audited MC targets')
            pairs[action]=[records[r][0] for r in (0,1)]
        result.append(dict(item,paired_outcomes=pairs))
    return result


def historical_controls(new):
    controls=[]
    for path in HISTORICAL_REPORTS:
        report=json.loads(path.read_text());trials=report.get('trials',report.get('candidates'))
        require(len(trials) in (5,8),'Changed earlier development bank')
        for trial in trials:
            for point in trial['operating_points']:
                actions=point['actions'];require(len(actions)==len(new)==256,'Changed legacy training cohort')
                accuracy=float(np.mean([r['observed'][a][0] for r,a in zip(new,actions)]))
                tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(new,actions)]))
                require(abs(accuracy-point['mc_accuracy'])<1e-12
                    and abs(tokens-point['mc_full_generated_tokens'])<1e-9,'Legacy training score differs')
                controls.append(dict(name=f'{path.parent.parent.name}:candidate{trial["index"]}:price{point["price"]}',
                    mc_accuracy=accuracy,mc_full_generated_tokens=tokens))
    require(len(controls)==189,'Retain all21 earlier candidates at all9 prices')
    return controls,{str(p):digest(p) for p in HISTORICAL_REPORTS}
