"""Rebuild six-action targets from previously published TRAINING rollouts."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def audit():
    path=Path('artifacts/joint-voc-20261111/previous-action-training-items.json');cache=json.loads(path.read_text())
    groups=defaultdict(list)
    for filename,sha in cache['source_rollout_sha256'].items():
        require(digest(filename)==sha,'Published training source changed')
        for row in read_jsonl(filename):
            if 'queries' in row:
                if row['kind']!='uniform':continue
                target=int(row['target_budget'])
                for q in row['queries']:
                    if int(q['decision']['budget'])!=target:continue
                    action='CONTINUE'+str(target) if target else 'STOP'
                    groups[q['action_record']['state_id'],action].append({**q['action_record'],'repeat':q['repeat']})
            else:
                action=row['action']
                if action=='CONTINUE':action+=''+str(row.get('budget',512))
                elif action in ('VERIFY','RESTART'):action+='512'
                groups[row['state_id'],action].append(row)
    counts=defaultdict(int);repeats=defaultdict(int);labels=0
    for item in cache['items']:
        sid=State.from_dict(item['state']).id
        for a,label in item['observed'].items():
            rows=groups[sid,a];require(len(rows) in (2,4),'Require the previously recorded two/four paired repetitions')
            require(sorted(r['repeat'] for r in rows)==list(range(len(rows))),'Missing or duplicate previous repeats')
            require(all(r['cost']['complete'] and r['error'] is None and not r['fixture_only'] for r in rows),'Invalid old training rollout')
            expected=[np.mean([r['correct'] for r in rows]),np.mean([r['cost']['generated_tokens'] for r in rows])/1024,
                np.mean([r['cost']['input_tokens_submitted'] for r in rows])/1024]
            require(np.max(np.abs(np.array(label)-expected))<1e-12,'Cached success/generated/submitted targets differ')
            counts[a]+=1;repeats[str(len(rows))]+=1;labels+=1
    require(len(cache['items'])==384,'Changed fitting-only cohort')
    return {'status':'passed','questions':384,'action_targets':labels,'action_target_counts':dict(counts),'target_repeat_counts':dict(repeats),
        'cache_sha256':digest(path),'source_rollout_sha256':cache['source_rollout_sha256'],
        'evaluation_labels_used':False,'new_gpu_forwards':0,'source_sha256':digest(__file__)}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    r=audit();Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
