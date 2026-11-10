"""Verify regional T4 + N1 CPU/RAM public prices, never the guard rate."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require


CATALOG='https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus'
DESCRIPTIONS={
    'gpu':'Nvidia Tesla T4 GPU attached to Spot Preemptible VMs running in Virginia',
    'cpu':'Spot Preemptible N1 Predefined Instance Core running in Virginia',
    'ram':'Spot Preemptible N1 Predefined Instance Ram running in Virginia'}
STANDARD_DESCRIPTIONS={
    'gpu':'Nvidia Tesla T4 GPU running in Virginia',
    'cpu':'N1 Predefined Instance Core running in Virginia',
    'ram':'N1 Predefined Instance Ram running in Virginia'}


def utc(value):
    result=datetime.fromisoformat(value.replace('Z','+00:00'))
    require(result.tzinfo is not None,'Price timestamps need explicit time zones')
    return result


def verify(snapshot,machine,provisioning_model='SPOT'):
    if snapshot.get('region')=='global':
        from scripts.global_gpu_profiles import MACHINES,verify as verify_global
        require(provisioning_model=='STANDARD','Global profile uses regular OnDemand rates')
        require(machine['name'] in MACHINES and (machine['guestCpus'],machine['memoryMb']/1024)==MACHINES[machine['name']][:2],
                'Global machine resource counts differ')
        return verify_global(snapshot,machine['zone'].rsplit('-',1)[0],machine['name'],machine['gpu_type'],machine['zone'])
    if machine.get('name')=='g2-standard-4':
        from scripts.verify_l4_prices import verify_l4
        return verify_l4(snapshot,machine,provisioning_model)
    require(provisioning_model in ('SPOT','STANDARD','FLEX_START'),'Unrecognized provisioning model')
    region=snapshot['region'];central=region in ('us-central1','us-west1')
    require(snapshot['source_url']==CATALOG and snapshot['complete'] is True and
            snapshot['currency']=='USD' and region in ('us-east4','us-central1','us-west1'),'Incomplete or wrong catalog source/region')
    require(not central or provisioning_model in ('STANDARD','FLEX_START'),'Americas T4 profile requires regular or defined-duration pricing')
    observed=utc(snapshot['retrieved_at_utc'])
    zones=tuple(region+'-'+z for z in (('a','b') if region=='us-west1' else ('a','b','c','f') if central else ('a','b','c')))
    resources={'n1-standard-4':(4,15360),'n1-highmem-2':(2,13312)}
    require(machine['name'] in resources and machine['zone'] in zones and
            (machine['guestCpus'],machine['memoryMb'])==resources[machine['name']],'Measured VM resource counts differ')
    selected={}
    descriptions=DESCRIPTIONS if provisioning_model=='SPOT' else STANDARD_DESCRIPTIONS
    if central:descriptions={k:v.replace('Virginia','Americas') for k,v in descriptions.items()}
    if provisioning_model=='FLEX_START':
        descriptions={**descriptions,'gpu':descriptions['gpu'].replace('GPU running','GPU attached to DWS Defined Duration VMs running')}
    service_regions={'us-central1','us-east1','us-west1'} if central else {'us-east4'}
    usage='Preemptible' if provisioning_model=='SPOT' else 'OnDemand'
    for resource,description in descriptions.items():
        candidates=[s for s in snapshot['skus'] if s['description']==description and
                    set(s['serviceRegions'])==service_regions and s['category']['usageType']==usage]
        require(len(candidates)==1,'Missing or ambiguous regional '+resource+' SKU')
        sku=candidates[0]
        versions=[p for p in sku['pricingInfo'] if utc(p['effectiveTime'])<=observed]
        require(versions,'No effective price at capture time')
        price=max(versions,key=lambda p:utc(p['effectiveTime']));expression=price['pricingExpression']
        require(expression['usageUnit']==('GiBy.h' if resource=='ram' else 'h') and
                expression['displayQuantity']==1,'Wrong pricing units')
        tiers=expression['tieredRates']
        require(len(tiers)==1 and tiers[0]['startUsageAmount']==0,'Unexpected tiered resource pricing')
        money=tiers[0]['unitPrice']
        require(money['currencyCode']=='USD' and price['currencyConversionRate']==1,'Wrong currency/conversion')
        rate=int(money['units'])+int(money['nanos'])/1e9
        require(rate>0,'Nonpositive public resource price')
        selected[resource]={'sku_id':sku['skuId'],'description':description,'effective_time':price['effectiveTime'],
                            'usd_per_unit_hour':rate,'usage_unit':expression['usageUnit']}
    cpu_ram=machine['guestCpus']*selected['cpu']['usd_per_unit_hour']+machine['memoryMb']/1024*selected['ram']['usd_per_unit_hour']
    return {'status':'passed','currency':'USD','region':region,'zone':machine['zone'],
        'provisioning_model':provisioning_model,'machine_type':machine['name'],'gpu_count':1,'vcpus':machine['guestCpus'],'ram_gib':machine['memoryMb']/1024,
        'gpu_model':'NVIDIA T4','gpu_usd_per_hour':selected['gpu']['usd_per_unit_hour'],
        'cpu_memory_usd_per_hour':cpu_ram,'gpu_cpu_memory_usd_per_hour':selected['gpu']['usd_per_unit_hour']+cpu_ram,
        'resource_skus':selected,'catalog_retrieved_at_utc':snapshot['retrieved_at_utc'],
        'source_url':CATALOG,'invoice_claim':False,'coupon_credits_applied':False,
        'scope':'Public catalog rate estimate before credits/taxes; excludes disks, network, model loading and session idle from per-query serving costs. Session allocation is accounted separately.',
        'price_freshness':'Catalog latest response can be up to12 hours old; save effective/capture times and recapture around the measurement session.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','machine','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--provisioning-model',choices=('SPOT','STANDARD','FLEX_START'),default='SPOT')
    args=parser.parse_args();report=verify(json.loads(Path(args.snapshot).read_text()),json.loads(Path(args.machine).read_text()),args.provisioning_model)
    report.update(snapshot_sha256=digest(args.snapshot),machine_record_sha256=digest(args.machine),source_sha256=digest(__file__))
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','gpu_usd_per_hour','cpu_memory_usd_per_hour')}))


if __name__=='__main__':main()
