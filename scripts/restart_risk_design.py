"""One newly authorized USD4 restart-risk study; never reset prior expenses."""
from pathlib import Path
import hashlib,json,math
from scripts.audit_compare_study import digest,require

ART=Path('artifacts/restart-risk-20261111')
REGISTRY=Path('examples/cohorts/restart-risk-20261111/manifest.json')
PREVIOUS=Path('artifacts/batch-tail-stage-a-20261111')
OLD=Path('artifacts/lora-voc-20261111/run/model')
PRICES=(0.,.025,.05,.1,.2,.4,.8)
MODEL='Qwen/Qwen3-0.6B'

def configurations():
    rows=[]
    def add(name,family,**kw):
        name+='_batch_8';rows.append(dict(name=name,configuration_id=MODEL+'::'+name,family=family,batch_size=8,**kw))
    for b in (0,128,512,1024,1536):add('Fixed_'+str(b),'fixed',budget=b)
    add('FixedVerify512','fixed',budget=512,action_id='VERIFY512')
    add('PriorLoRA_budgeted_1','lora_old',mode='budgeted')
    add('ConfidenceStop80','confidence',threshold=.8)
    for price in PRICES:add('RiskVoC_price_'+f'{price:g}','risk' if price else 'risk_accuracy',price=price,tail_weight=.35)
    add('RiskVoC_NoTailSelected','risk_ablation',primary_price=True,tail_weight=0.)
    require(len(rows)==16,'Changed registered grid');return rows

def guard(prior,hourly,failed=0.):
    closed=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
    require(abs(prior-closed)<1e-9 and math.isfinite(hourly) and 1<=hourly<=1.1 and 0<=failed<.2,'Invalid closed/new account')
    seconds=min(10680,math.floor((4-.6-failed)/hourly*3600)-120)
    require(seconds>=9000,'Not enough guarded allowance')
    return dict(prior_closed_planning_usd=prior,new_stage_allowance_usd=4.,project_total_limit_usd=prior+4,
        storage_network_shutdown_reserve_usd=.6,failed_request_planning_reserve_usd=failed,hourly_guard_usd=hourly,
        provider_seconds_limit=seconds,guest_seconds_limit=seconds-600,shutdown_compute_cushion_seconds=120,
        worst_cumulative_planning_usd=prior+.6+failed+(seconds+120)*hourly/3600,allowance_reset=False,
        further_stage_authorized=False)

def prepare():
    import pyarrow.parquet as pq
    require(not REGISTRY.exists(),'Never replace a registered study');ART.mkdir(parents=True,exist_ok=True)
    source=Path('outputs/pinned-gsm8k/train.parquet');prior=json.loads((PREVIOUS/'FINAL_ALLOCATION.json').read_text())
    require(digest(source)==json.loads(Path('examples/cohorts/batch-tail-stage-a-20261111/manifest.json').read_text())['official_train_parquet_sha256'],'Official bank changed')
    excluded=set();historic=set();sources={}
    for p in sorted(Path('examples/cohorts').rglob('*.jsonl')):
        sources[str(p)]=digest(p)
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if 'question' in r:excluded.add(' '.join(r['question'].split()))
            if 'id' in r:historic.add(r['id'])
    for p in sorted(Path('artifacts').rglob('manifest.json')):
        ids=json.loads(p.read_text()).get('dataset',{}).get('ids',[])
        if ids:sources[str(p)]=digest(p);historic.update(ids)
    items=json.loads((PREVIOUS/'old512-training-items.json').read_text())['items']+json.loads((PREVIOUS/'run/training/new-training-items.json').read_text())
    require(len(items)==640,'Changed cached fitting set');excluded.update(r['question_key'] for r in items)
    rows=pq.read_table(source).to_pylist();order=sorted(range(len(rows)),key=lambda i:hashlib.sha256(('restart-risk-20261111:'+rows[i]['question']).encode()).hexdigest());test=[]
    for i in order:
        r=rows[i];key=' '.join(r['question'].split());identifier=f'gsm8k:train:{i}'
        if key in excluded or identifier in historic:continue
        test.append(dict(id=identifier,question=r['question'],answer=r['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2'));excluded.add(key)
        if len(test)==64:break
    require(len(test)==64,'Insufficient fresh bank')
    timing=[dict(id=r['state']['problem_id'],question=r['state']['question'],answer=rows[int(r['state']['problem_id'].rsplit(':',1)[1])]['answer'].rsplit('####',1)[1].strip(),grader='numeric_v2') for r in items[-128:-120]]
    REGISTRY.parent.mkdir(parents=True);banks={};configs={}
    for name,bank in (('timing8',timing),('test64',test)):
        p=REGISTRY.parent/(name+'.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in bank));banks[p.name]=digest(p)
        data=json.loads(Path('configs/tail_stage_a_timing8_data.json').read_text());data.update(name='restart-risk-'+name,purpose='development' if name=='timing8' else 'evaluation');data['data']['path']='../'+str(p)
        dst=Path('configs')/('restart_risk_'+name+'_data.json');dst.write_text(json.dumps(data,indent=2)+'\n');configs[str(dst)]=digest(dst)
        spec=json.loads(Path('configs/tail_stage_a_timing8.json').read_text());spec['run_config']=dst.name
        dst=Path('configs')/('restart_risk_'+name+'.json');dst.write_text(json.dumps(spec,indent=2)+'\n');configs[str(dst)]=digest(dst)
    inputs=[PREVIOUS/'old512-training-items.json',PREVIOUS/'run/training/new-training-items.json',PREVIOUS/'run/training/resource-batches.jsonl',PREVIOUS/'run/training/manifest.json',OLD/'controller.json',OLD/'adapter_and_head.safetensors']
    reg=dict(scope='Prospective64-question held-out train-split evaluation; eight common blocks, no prior-cohort pooling.',cohort_sha256=banks,config_sha256=configs,exclusion_sources_sha256=sources,training_input_sha256={str(p):digest(p) for p in inputs},official_train_parquet_sha256=digest(source),configurations=configurations(),primary_rule='Among six positive prices with training-OOF MC accuracy >= reference, minimum predicted normalized wall+latency; otherwise maximum MC accuracy. Tie by lower price. No fresh outcomes used.',baseline=MODEL+'::Fixed_512_batch_8',epochs=4,seeds=[242,243,244,245,242],prices=list(PRICES),tail_weight=.35,token_tail_quantile=.9,source_sha256=digest(__file__))
    REGISTRY.write_text(json.dumps(reg,indent=2)+'\n')
    (ART/'AUTHORIZATION.json').write_text(json.dumps(dict(authorized_incremental_usd=4.,prior_closed_conservative_planning_usd=prior['closed_cumulative_conservative_planning_usd'],authorized_cumulative_planning_ceiling_usd=prior['closed_cumulative_conservative_planning_usd']+4,basis='User explicitly added USD4 to optimize fallback and restart-tail cost, retrain and evaluate, preserve all three experiments on panfeng-jiang.',allowance_reset=False,further_stage_authorized=False),indent=2)+'\n')
    return reg

if __name__=='__main__':print(json.dumps({'registered_configurations':len(prepare()['configurations'])}))
