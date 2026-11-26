from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from voc_controller.pipeline import read_jsonl
from voc_controller.state import State, eligible


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def load_cache(path,adapter,*,role):
    directory=Path(path)
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['fixture_only'] or manifest['status']!='complete':
        raise ValueError('Research replay requires a complete real collection')
    if role=='validation' and (manifest['purpose']!='collect' or manifest['run_config']['data']['split']=='test'):
        raise ValueError('Policy selection requires original training-side validation data')
    if manifest.get('verification_protocol')!=adapter.artifact['collection_manifest']['verification_protocol']:
        raise ValueError('Verification semantics mismatch')
    for key in ['model_id','resolved_revision','chat_template_sha256','dtype']:
        if manifest['model'].get(key)!=adapter.artifact['collection_manifest']['model'].get(key):
            raise ValueError('Frozen model mismatch: '+key)
    for key in ['sampling','answer_budget']:
        if manifest['run_config'][key]!=adapter.artifact['collection_manifest']['run_config'][key]:
            raise ValueError('Frozen inference mismatch: '+key)
    for key in ['checkpoints','step_tokens','remaining_tokens','actions']:
        if manifest['settings'][key]!=adapter.artifact['collection_manifest']['settings'][key]:
            raise ValueError('Action protocol mismatch: '+key)
    items=read_jsonl(directory/'states.jsonl')
    if len({r['state_id'] for r in items})!=len(items):raise ValueError('Duplicate state')
    if len({r['state']['problem_id'] for r in items})!=len(items):
        raise ValueError('This single-prefix runner requires one state per problem')
    groups=defaultdict(list)
    for row in read_jsonl(directory/'rollouts.jsonl'):
        if not row['cost']['complete'] or row['status'] not in ['ok','invalid_answer','premature_eos']:
            raise ValueError('Incomplete or ungraded cached outcome')
        groups[(row['state_id'],row['action'])].append(row)
    for item in items:
        state=State.from_dict(item['state'])
        if state.id!=item['state_id']:raise ValueError('Saved state changed')
        allowed=eligible(state,manifest['settings']['step_tokens'],manifest['run_config']['answer_budget'],manifest['settings']['actions'])
        if allowed!=item['eligible']:raise ValueError('Action mask changed')
        for action in allowed:
            samples=groups[(state.id,action)]
            if len(samples)!=manifest['settings']['repeats'] or len({r['repeat'] for r in samples})!=len(samples):
                raise ValueError('Missing or duplicate action repetitions')
            samples.sort(key=lambda r:r['repeat'])
            if [r['seed'] for r in samples]!=[r['seed'] for r in sorted(groups[(state.id,'STOP')],key=lambda r:r['repeat'])]:
                raise ValueError('Counterfactual action seeds are not paired')
    fitting=set(adapter.artifact['training_questions']);validation=set(adapter.artifact['validation_questions'])
    if fitting&validation:raise ValueError('Contaminated controller checkpoint')
    if role=='validation':
        for item in items:
            question=' '.join(item['state']['question'].split())
            expected='train' if question in fitting else 'validation' if question in validation else None
            if expected!=item.get('partition'):raise ValueError('Original partition changed')
        if sum(r['partition']=='validation' for r in items)!=len(validation):
            raise ValueError('Incomplete original validation cohort')
        for name in ['manifest.json','states.jsonl','rollouts.jsonl']:
            expected=adapter.artifact.get('input_sha256',{}).get('source0:'+name)
            if expected and digest(directory/name)!=expected:raise ValueError('Checkpoint training source hash mismatch')
    else:
        if any(' '.join(r['state']['question'].split()) in fitting|validation for r in items):
            raise ValueError('Evaluation overlaps controller train/validation')
    provenance={'path':str(path),'role':role,'hashes':{n:digest(directory/n) for n in ['manifest.json','states.jsonl','rollouts.jsonl']},
                'problems':len(items),'repeats':manifest['settings']['repeats'],'model':manifest['model'],
                'status':'cached outcome replay; not fresh deployment'}
    return items,groups,manifest,provenance
