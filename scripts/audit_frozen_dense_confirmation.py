"""Independent grading, exact policy replay and resource clocks for confirmation."""
from pathlib import Path
import argparse,hashlib,json,subprocess
from scripts.audit_compare_study import digest,require
from scripts.audit_dense_stop import official,measurement
from scripts.audit_joint_v2 import checkpoint_pairing
from scripts.cost_latency_metrics import summarize_batches
from scripts.dense_stop_design import evaluation_size,OLD
from scripts.frozen_dense_confirmation import REGISTRY,FIRST,MODEL_FILES,PRIMARY
from scripts.global_gpu_profiles import verify
from scripts.import_advantage_archive import seal_paths
from scripts.verify_study_source import verify as verify_source


def audit(public,seal,reader_python=None,reader_path=None):
    public=Path(public);root=public/'run';reg=json.loads(REGISTRY.read_text());done=json.loads((root/'completed.json').read_text())
    require((root/'exit_code.txt').read_text().strip()=='0' and done['status']=='complete' and done['no_new_training']
        and done['no_new_calibration'],'Require complete frozen confirmation')
    for p in seal_paths(public):require(hashlib.sha256(subprocess.check_output(['git','show',seal+':'+p.as_posix()])).hexdigest()==digest(p),'Sealed confirmation model/choice changed')
    lock=json.loads((root/'model/CONFIRMATION_LOCK.json').read_text());freeze=json.loads((root/'MODEL_FREEZE.json').read_text())
    require(lock['primary_configuration']==reg['primary_configuration']==PRIMARY and not lock['test_outcomes_read'],'Changed frozen primary')
    require(all(digest(root/'model'/p)==h for p,h in freeze['sha256'].items()),'Copied frozen model changed')
    for name in MODEL_FILES:require(digest(root/'model'/name)==digest(FIRST/'run/model'/name)==reg['frozen_policy_input_sha256'][str(FIRST/'run/model'/name)],'Previously trained head/primary was changed')
    for p,sha in reg['frozen_policy_input_sha256'].items():require(digest(p)==sha,'Frozen dependency changed')
    source=verify_source(public)
    for split,sha in reg['dataset_sha256'].items():require(digest(f'outputs/pinned-gsm8k/{split}.parquet')==sha,'Pinned official gold changed')
    gold=official(reader_python,reader_path)
    paths=dict(head=root/'model/head.json',cost=root/'model/resource-model.json',means=root/'model/mean-gains.json',
        previous=OLD/'model/head.json',previous_cost=OLD/'model/resource-model.json')
    models={k:json.loads(p.read_text()) for k,p in paths.items()};definitions=reg['configurations']
    _,timing=measurement(root,'timing8',models,gold,registry=REGISTRY,definitions=definitions)
    batches,test=measurement(root,'test',models,gold,registry=REGISTRY,definitions=definitions)
    locked=json.loads((root/'EVALUATION_LOCK.json').read_text());require(evaluation_size(locked['timing_seconds'],locked['remaining_seconds'])==locked['questions']==test['questions'],'Sample size was not time-only')
    profile=json.loads((public/'ALLOCATED_PROFILE.json').read_text());price=verify(json.loads((public/'PRICE_SNAPSHOT.json').read_text()),'asia-southeast1','g2-standard-4','nvidia-l4',profile['zone'])
    plan=json.loads((root/'study-plan.json').read_text());require(plan['source_commit']==source['executed_commit'] and plan['provider_start_epoch']==profile['provider_start_epoch'],'Wrong confirmation allocation/source')
    baseline='Qwen/Qwen3-0.6B::Fixed_512_batch_8'
    result=dict(status='passed',raw_files_rewritten=False,fixture_only=False,source_integrity=source,
        configuration_definitions=definitions,previous_controller_label='Previous Advantage',price=price,
        test=test,timing=timing,primary_configuration=PRIMARY,primary_baseline=baseline,
        secondary_baselines=['Qwen/Qwen3-0.6B::ConfidenceStop90_batch_8','Qwen/Qwen3-0.6B::MeanGain_price_0.1_batch_8'],
        checkpoint_pairing=checkpoint_pairing(batches,PRIMARY,baseline),summary=summarize_batches(batches,price['gpu_usd_per_hour'],price['cpu_memory_usd_per_hour']),
        frozen_model_inputs_unchanged=True,new_training=False,new_calibration=False,choice_seal_commit=seal,
        raw_file_sha256={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()},source_sha256=digest(__file__),
        scope='A fresh cohort for one previously selected exploratory primary with fixed neighboring secondaries and all15 original controls. Exact policy replay, official grading and full resource clocks reproduce; no new fitting or adaptive pooling.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('public','seal-commit','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--arrow-python');p.add_argument('--arrow-pythonpath');a=p.parse_args();r=audit(a.public,a.seal_commit,a.arrow_python,a.arrow_pythonpath)
    Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status=r['status'],test=r['test'])))
