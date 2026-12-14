"""Strict regional OnDemand resource profiles and cost-weighted runtime guards.

SKU descriptions must match plain GPU/Core/RAM names, not discount, commitment,
duration or virtual-workstation SKUs. Actual source pages are separately hashed.
"""
from __future__ import annotations
import math
import re

from scripts.audit_compare_study import require
from scripts.verify_resource_prices import CATALOG,utc

MACHINES={'n1-standard-4':(4,15,'N1 Predefined Instance'),
          'n1-highmem-2':(2,13,'N1 Predefined Instance'),
          'g2-standard-4':(4,16,'G2 Instance')}
GPUS={'nvidia-tesla-t4':('NVIDIA T4','Nvidia Tesla T4 GPU'),
      'nvidia-l4':('NVIDIA L4','Nvidia L4 GPU'),
      'nvidia-tesla-v100':('NVIDIA V100','Nvidia Tesla V100 GPU')}


def verify(snapshot,region,machine,accelerator,zone=None):
    require(snapshot['source_url']==CATALOG and snapshot['complete'] is True and
        snapshot['currency']=='USD' and snapshot['region']=='global','Need complete global official USD snapshot')
    require(machine in MACHINES and accelerator in GPUS,'Unregistered hardware')
    require((machine.startswith('g2-'))==(accelerator=='nvidia-l4'),'GPU and machine family mismatch')
    if zone is not None:require(zone.rsplit('-',1)[0]==region,'Machine zone outside verified region')
    cores,ram,family=MACHINES[machine];label,gpu_prefix=GPUS[accelerator];observed=utc(snapshot['retrieved_at_utc'])
    selected={}
    for resource,prefix in (('gpu',gpu_prefix),('cpu',family+' Core'),('ram',family+' Ram')):
        rows=[r for r in snapshot['skus'] if region in r['serviceRegions'] and
              r['category']['usageType']=='OnDemand' and re.fullmatch(re.escape(prefix)+r' running in .+',r['description'])]
        require(len(rows)==1,'Missing or ambiguous regular '+resource+' SKU for '+region+'/'+machine+'/'+accelerator)
        row=rows[0];versions=[p for p in row['pricingInfo'] if utc(p['effectiveTime'])<=observed]
        require(versions,'No effective regional rate');p=max(versions,key=lambda x:utc(x['effectiveTime']));e=p['pricingExpression']
        require(e['usageUnit']==('GiBy.h' if resource=='ram' else 'h') and e['displayQuantity']==1 and
                len(e['tieredRates'])==1 and e['tieredRates'][0]['startUsageAmount']==0,'Unexpected unit/tier')
        v=e['tieredRates'][0]['unitPrice'];require(v['currencyCode']=='USD' and p['currencyConversionRate']==1,'Currency mismatch')
        rate=int(v['units'])+int(v['nanos'])/1e9;require(rate>0,'Nonpositive resource price')
        selected[resource]={'sku_id':row['skuId'],'description':row['description'],'effective_time':p['effectiveTime'],
                            'usd_per_unit_hour':rate,'usage_unit':e['usageUnit']}
    gpu=selected['gpu']['usd_per_unit_hour'];other=cores*selected['cpu']['usd_per_unit_hour']+ram*selected['ram']['usd_per_unit_hour']
    guard=max(1.,math.ceil((gpu+other)*1.2*10)/10)
    return {'status':'passed','currency':'USD','region':region,'zone':zone,'provisioning_model':'STANDARD',
        'machine_type':machine,'gpu_type':accelerator,'gpu_model':label,'gpu_count':1,'vcpus':cores,'ram_gib':ram,
        'gpu_usd_per_hour':gpu,'cpu_memory_usd_per_hour':other,'gpu_cpu_memory_usd_per_hour':gpu+other,
        'conservative_hourly_guard_usd':guard,'resource_skus':selected,'source_url':CATALOG,
        'catalog_retrieved_at_utc':snapshot['retrieved_at_utc'],'invoice_claim':False,'coupon_credits_applied':False,
        'scope':'Public standard single-GPU resource rates before credits/taxes. Serving wall time and full session expenses are distinct.'}


def runtime_guard(prior_planning_usd,hourly_guard,limit=45.):
    require(limit==45. and 0<=prior_planning_usd<limit and math.isfinite(hourly_guard) and hourly_guard>=1.,'Invalid cumulative guard')
    # Reserve another quarter-dollar inside the existing cap for shutdown margin.
    seconds=min(36000,math.floor((limit-prior_planning_usd-.25)/hourly_guard*3600))
    require(seconds>=7500,'Insufficient residual allowance for protected complete study')
    return {'provider_running_seconds_limit':seconds,'conservative_hourly_guard_usd':hourly_guard,
            'prior_conservative_planning_usd':prior_planning_usd,'project_total_limit_usd':limit,
            'worst_project_planning_usd':prior_planning_usd+seconds*hourly_guard/3600,
            'shutdown_dollar_margin':.25,'allowance_reset':False}


def candidates(snapshot,quotas,inventory):
    quota={r['name']:{q['metric']:q['limit']-q['usage'] for q in r['quotas']} for r in quotas};groups={}
    for item in inventory:
        if item['name'] not in GPUS:continue
        zone=item['zone'].split('/')[-1];region=zone.rsplit('-',1)[0]
        groups.setdefault((region,item['name']),[]).append(zone)
    preferred=['europe-west4','europe-west1','asia-east1','asia-southeast1','asia-south1','europe-west2',
               'europe-west3','asia-northeast1','europe-central2','us-west2','asia-east2','asia-northeast3',
               'asia-southeast2','us-west4','me-west1','northamerica-northeast1','australia-southeast1','southamerica-east1']
    result=[];excluded=[]
    for (region,accelerator),zones in sorted(groups.items()):
        metric={'nvidia-tesla-t4':'NVIDIA_T4_GPUS','nvidia-l4':'NVIDIA_L4_GPUS','nvidia-tesla-v100':'NVIDIA_V100_GPUS'}[accelerator]
        if quota.get(region,{}).get(metric,0)<1:continue
        machines=('g2-standard-4',) if accelerator=='nvidia-l4' else ('n1-standard-4','n1-highmem-2')
        for machine in machines:
            try:price=verify(snapshot,region,machine,accelerator)
            except ValueError as e:
                excluded.append({'region':region,'machine_type':machine,'gpu_type':accelerator,'reason':str(e)});continue
            result.append({'profile_id':region+'__'+accelerator+'__'+machine,'region':region,'zones':sorted(zones),
                'machine_type':machine,'gpu_type':accelerator,'price':price})
    # Previously untried regions first; seek low-overhead L4/T4 before pricier V100.
    result.sort(key=lambda p:(p['gpu_type']=='nvidia-tesla-v100',preferred.index(p['region']) if p['region'] in preferred else 99,
        0 if p['gpu_type']=='nvidia-l4' else 1,p['machine_type']=='n1-highmem-2',p['price']['gpu_cpu_memory_usd_per_hour']))
    return result,excluded
