"""Re-grade persisted long-action contexts, including a timed-out prefix."""
from collections import Counter
from pathlib import Path
import argparse,json
from scripts.audit_compare_study import digest,require
from scripts.audit_dense_stop import official
from scripts.audit_gain_study import check_grades
from scripts.audit_joint_v2 import source_check,ledger
from scripts.audit_batch_study import trace_check
from scripts.extend_paired_repair_labels import aggregate
from scripts.joint_actions_v2 import available
from scripts.paired_repair_design import REGISTRY,PREVIOUS
from scripts.paired_repair_lora import LONG_ACTIONS
from scripts.resume_long_repair_labels import keys
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def audit(root,output,reader_python=None,reader_path=None):
    root,output=Path(root),Path(output);folder=root/'training-long';manifest=json.loads((folder/'manifest.json').read_text())
    is_recovery='parent_batches_sha256' in manifest
    source_check(root,manifest,'resume_long_repair_labels.py' if is_recovery else 'augment_long_repair_labels.py')
    reg=json.loads(REGISTRY.read_text())
    for split,sha in reg['dataset_sha256'].items():require(digest(f'outputs/pinned-gsm8k/{split}.parquet')==sha,'Pinned official snapshot changed')
    require(manifest['dataset']['sha256']==reg['cohort_sha256']['train128.jsonl'] and manifest['uniform_label_repeats']==4
        and not manifest['prefix_regenerated'] and not manifest['features_forwarded_again'],'Changed bank, repeats or prefix/feature execution')
    data=(folder/'additional-batches.jsonl').read_bytes();require(data.endswith(b'\n'),'Preserve and reconcile torn raw tail')
    rows=[json.loads(s) for s in data.splitlines()];actual=[(b['block_index'],b['kind'],b['repeat']) for b in rows]
    require(len(rows)<=96 and len(actual)==len(set(actual)) and actual==keys()[:len(rows)],'Repeated, omitted or reordered persisted context')
    original=json.loads((PREVIOUS/'run/training/new-training-items.json').read_text());queries=[];delay=0.
    for b in rows:
        block,kind,repeat=b['block_index'],b['kind'],b['repeat'];states=[State.from_dict(r['state']) for r in original[block*8:block*8+8]]
        wanted=['CONTINUE1536' if kind=='uniform' or (i+block)%2 else 'STOP' if kind=='half_stop_long1536' else 'CONTINUE128' for i in range(8)]
        require(len(b['queries'])==8 and b['prefix_wall_seconds']==0 and b['feature_stage']['wall_seconds']==0
            and b['feature_stage']['gpu_forward_calls']==0,'Incomplete context or invented repeated overhead')
        expected=[]
        for q,s,w in zip(b['queries'],states,wanted):
            require(State.from_dict(q['state']).id==s.id and q['repeat']==repeat and q['decision']['requested_action_id']==w
                and q['decision']['action_id']==(w if w in available(s) else 'STOP'),'Saved prefix, seed index or eligible intervention changed')
            require(q['action_record']['correct']==q['correct'],'Query/outcome score differs')
            expected+=ledger(q,repeat=repeat,deployment=False);queries.append(q)
        delay=max(delay,trace_check(b,expected))
    gold=official(reader_python,reader_path);graded=check_grades([dict(state=q['state']) for q in queries],[q['action_record'] for q in queries],gold,'numeric_v2')
    contexts_complete=len(rows)==96;complete=contexts_complete and manifest['status']=='complete'
    if complete:
        require(manifest['status']=='complete' and manifest['combined_counts']==dict(queries=2560,batches=320),'Complete long bank metadata differs')
        combined=read_jsonl(folder/'resource-batches.jsonl');old=read_jsonl(PREVIOUS/'run/training/resource-batches.jsonl')
        require(combined==old+rows,'Combined bank rewrote or omitted a retained context')
        saved=json.loads((folder/'new-training-items.json').read_text());rebuilt=aggregate(original,combined,4,actions=LONG_ACTIONS)
        require(saved==rebuilt and digest(folder/'features.npy')==digest(PREVIOUS/'run/training/features.npy'),'Aggregates/features differ from raw data')
    else:
        require((root/'augment-long-phase.json').exists() and json.loads((root/'augment-long-phase.json').read_text())['exit_code']==124
            and not (root/'test').exists(),'Only a documented collection timeout is a valid partial bank')
    result=dict(status='passed',collection_complete=complete,all_contexts_collected=contexts_complete,persisted_contexts=len(rows),persisted_requests=graded,
        target_contexts=96,target_requests=768,new_independent_questions=0,paired_repeats=4,
        action_counts=dict(Counter(q['decision']['action_id'] for q in queries)),maximum_trace_delay=delay,
        original_training_audit_sha256=digest(PREVIOUS/'AUDIT.json'),source_manifest_sha256=digest(folder/'manifest.json'),
        raw_batches_sha256=digest(folder/'additional-batches.jsonl'),source_sha256=digest(__file__),raw_files_rewritten=False,
        gpu_encoder_rerun=False,scope='Every persisted long-action outcome is re-graded from pinned official parquet; exact interventions, token ledgers and engine traces reproduce. Partial banks are explicitly incomplete and are not scored as a complete training round. No outcome-based deletion or resampling.')
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','collection_complete','persisted_contexts','persisted_requests')}));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--reader-python');p.add_argument('--reader-path');a=p.parse_args()
    audit(a.root,a.output,a.reader_python,a.reader_path)
