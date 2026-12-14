"""One fixed fresh replication within the carried cumulative USD70 ceiling."""
from pathlib import Path
import json,math
from scripts.advantage_design import ART as PARENT,REGISTRY as ORIGINAL,ENCODER,configurations
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl

ART=Path('artifacts/advantage-replication-20261112')
REGISTRY=Path('examples/cohorts/advantage-replication-20261112/manifest.json')
ROOT=Path('outputs/advantage-replication')
IMAGE='voc-adv-env-20261112'

def guard(prior,hourly,failed=0.):
 closed=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
 require(abs(prior-closed)<1e-9 and 1<=hourly<=1.1 and 0<=failed<.3,'Changed carried replication account')
 seconds=min(9000,math.floor((70-prior-.3-failed)*3600/hourly)-120)
 guest=seconds-600
 timing=json.loads((PARENT/'run/timing8/manifest.json').read_text())['wall_s']
 require(1.2*timing*8+600<=guest,'Insufficient remaining cap for a complete fixed64 replication')
 return dict(prior_closed_planning_usd=prior,project_total_limit_usd=70.,storage_network_shutdown_reserve_usd=.3,
  failed_request_planning_reserve_usd=failed,hourly_guard_usd=hourly,provider_seconds_limit=seconds,guest_seconds_limit=guest,
  shutdown_compute_cushion_seconds=120,allowance_reset=False,further_stage_authorized=False,
  worst_cumulative_planning_usd=prior+.3+failed+(seconds+120)*hourly/3600)

def prepare():
 require(not REGISTRY.exists(),'Never overwrite a replication registration')
 audit=json.loads((PARENT/'AUDIT.json').read_text());require(audit['status']=='passed' and audit['test']['questions']==64,'Require closed audited A64')
 original=json.loads(ORIGINAL.read_text());bank=ORIGINAL.parent/'test192.jsonl'
 require(digest(bank)==original['cohort_sha256']['test192.jsonl'],'Original unused bank changed')
 rows=read_jsonl(bank)[64:128];old=read_jsonl(ORIGINAL.parent/'test64.jsonl')
 require(len(rows)==64 and not {r['id'] for r in rows}&{r['id'] for r in old},'Replication overlaps A64')
 ART.mkdir(parents=True,exist_ok=True);REGISTRY.parent.mkdir(parents=True,exist_ok=True)
 dst=REGISTRY.parent/'test64.jsonl';dst.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 data=json.loads(Path('configs/advantage_test64_data.json').read_text());data['name']='advantage-replication-test64';data['data']['path']='../'+str(dst)
 cp=Path('configs/advantage_replication_test64_data.json');cp.write_text(json.dumps(data,indent=2)+'\n')
 spec=json.loads(Path('configs/advantage_test64.json').read_text());spec['run_config']=cp.name
 sp=Path('configs/advantage_replication_test64.json');sp.write_text(json.dumps(spec,indent=2)+'\n')
 freeze=json.loads((PARENT/'run/MODEL_FREEZE.json').read_text())['sha256']
 for name,sha in freeze.items():require(digest(PARENT/'run/model'/name)==sha,'Frozen A64 head changed')
 helpers=('measure_advantage_voc.py','advantage_design.py','advantage_models.py','advantage_head.py','semantic_advantage_head.py','advantage_policy.py',
  'train_advantage_voc.py','collect_advantage.py','lora_value_math.py','lora_value_controller.py','joint_confidence_value_v3.py',
  'restart_risk_policy.py','batch_tail_cost.py','batch_tail_allocator.py','measure_lora_study.py','measure_batch_voc.py','continuous_backend.py')
 reg=dict(role='independent_frozen_model_replication_B64',parent_audit_sha256=digest(PARENT/'AUDIT.json'),parent_import_sha256=digest(PARENT/'IMPORT_FULL.json'),
  parent_registry_sha256=digest(ORIGINAL),original_bank_sha256=digest(bank),original_bank_slice=[64,128],
  cohort_sha256={'test64.jsonl':digest(dst)},config_sha256={str(cp):digest(cp),str(sp):digest(sp)},
  source_parquet_sha256=original['source_parquet_sha256'],model_sha256=freeze,
  encoder_sha256={str(p):digest(p) for p in (ENCODER/'controller.json',ENCODER/'adapter_and_head.safetensors',ENCODER/'resource-model.json')},
  inference_helper_sha256={'scripts/'+n:digest('scripts/'+n) for n in helpers},configurations=configurations(),questions=64,
  primary_configuration=audit['primary_configuration'],primary_baseline=audit['primary_baseline'],
  further_extension_allowed=False,training_performed=False,test_outcomes_used_for_parameters=False,
  scope='One fixed64 replication on the next unused registered-bank questions. Same frozen model and22 strategies. A64 and B64 remain separate; no favorable-cohort selection or pooled confirmatory claim.')
 REGISTRY.write_text(json.dumps(reg,indent=2)+'\n')
 prior=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
 (ART/'AUTHORIZATION.json').write_text(json.dumps(dict(authorized_cumulative_planning_ceiling_usd=70.,prior_closed_conservative_planning_usd=prior,
  remaining_planning_allowance_usd=70-prior,allowance_reset=False,new_model_training=False,
  basis='User authorized continued work toward the three cost–accuracy experiments within cumulativeUSD70. A64 closed and13 CPU-only variants failed their gates; one fresh frozen-policy replication tests the observed frontier without changing parameters.',
  further_stage_authorized=False),indent=2)+'\n')
 return reg

if __name__=='__main__':print(json.dumps(dict(registered=len(prepare()['configurations']))))
