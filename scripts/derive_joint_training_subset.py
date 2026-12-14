"""Reproduce a development-only prefix of complete training question blocks."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from scripts.audit_compare_study import require
from voc_controller.pipeline import read_jsonl


def derive(source,output,questions=64,source_manifest=None):
    source,output=Path(source),Path(output)
    require(questions>=64 and questions%8==0,'Use complete groups of eight training questions')
    require(not output.exists(),'Preserve previous development artifacts')
    raw=Path(source_manifest).read_bytes() if source_manifest else (source/'manifest.json').read_bytes()
    m=json.loads(raw);require(m['purpose']=='joint_voc_v2_training','Never derive training labels from evaluation')
    items=json.loads((source/'new-training-items.json').read_text());require(len(items)>=questions,'Incomplete training groups')
    vectors=np.load(source/'new-features.npy',allow_pickle=False);require(len(vectors)>=questions,'Missing training features')
    prefixes=read_jsonl(source/'prefix-states.jsonl')[:questions]
    batches=[r for r in read_jsonl(source/'resource-batches.jsonl') if r['block_index']<questions//8]
    require(len(prefixes)==questions and len(batches)==questions//8*38,'Incomplete resource contexts')
    require([r['state'] for r in prefixes]==[r['state'] for r in items[:questions]],'Training prefix order differs')
    output.mkdir(parents=True)
    (output/'new-training-items.json').write_text(json.dumps(items[:questions])+'\n')
    np.save(output/'new-features.npy',vectors[:questions],allow_pickle=False);shutil.copyfile(source/'old-features.npy',output/'old-features.npy')
    for name,rows in (('prefix-states.jsonl',prefixes),('resource-batches.jsonl',batches)):
        (output/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    m.update(status='complete',new_training_questions=questions,
        counts={'queries':len(batches)*8,'batches':len(batches),'errors':0},partial_source_derivative=True,
        scope=f'CPU integration check on first{questions} fully collected TRAINING questions only; NOT full128 collection or deployed model.',
        original_running_manifest_sha256=hashlib.sha256(raw).hexdigest())
    (output/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');(output/'ORIGINAL_RUNNING_MANIFEST.json').write_bytes(raw)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--questions',type=int,default=64);p.add_argument('--source-manifest');a=p.parse_args()
    derive(a.source,a.output,a.questions,a.source_manifest)
