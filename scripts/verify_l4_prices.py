"""Strict official OnDemand G2/L4 price check for the capacity fallback only."""
from scripts.audit_compare_study import require
from scripts.verify_resource_prices import CATALOG, utc

DESCRIPTIONS={'gpu':'Nvidia L4 GPU running in Americas','cpu':'G2 Instance Core running in Americas',
              'ram':'G2 Instance Ram running in Americas'}


def verify_l4(snapshot,machine,provisioning_model='STANDARD'):
    require(provisioning_model=='STANDARD','L4 fallback requires STANDARD')
    region=snapshot['region'];zones={'us-central1':('a','b','c'),'us-east1':('b','c','d'),'us-west1':('a','b','c')}
    require(snapshot['source_url']==CATALOG and snapshot['complete'] is True and snapshot['currency']=='USD' and
            region in zones,'Wrong L4 catalog source/region')
    require(machine['name']=='g2-standard-4' and machine['zone'] in tuple(region+'-'+z for z in zones[region]) and
            machine['guestCpus']==4 and machine['memoryMb']==16384,'Wrong G2 resource counts')
    observed=utc(snapshot['retrieved_at_utc']);selected={}
    for resource,description in DESCRIPTIONS.items():
        candidates=[s for s in snapshot['skus'] if s['description']==description and region in s['serviceRegions'] and
                    s['category']['usageType']=='OnDemand']
        require(len(candidates)==1,'Ambiguous/missing regular L4 SKU')
        sku=candidates[0];versions=[p for p in sku['pricingInfo'] if utc(p['effectiveTime'])<=observed]
        require(versions,'No current L4 price');price=max(versions,key=lambda p:utc(p['effectiveTime']));e=price['pricingExpression']
        require(e['usageUnit']==('GiBy.h' if resource=='ram' else 'h') and e['displayQuantity']==1 and
                len(e['tieredRates'])==1 and e['tieredRates'][0]['startUsageAmount']==0,'Wrong L4 pricing units/tiers')
        money=e['tieredRates'][0]['unitPrice'];require(money['currencyCode']=='USD' and price['currencyConversionRate']==1,'Currency changed')
        rate=int(money['units'])+int(money['nanos'])/1e9;require(rate>0,'Nonpositive L4 rate')
        selected[resource]={'sku_id':sku['skuId'],'description':description,'effective_time':price['effectiveTime'],
                            'usd_per_unit_hour':rate,'usage_unit':e['usageUnit']}
    cpu_ram=4*selected['cpu']['usd_per_unit_hour']+16*selected['ram']['usd_per_unit_hour'];gpu=selected['gpu']['usd_per_unit_hour']
    require(gpu+cpu_ram<1.,'L4 exceeds unchanged hourly guard')
    return {'status':'passed','currency':'USD','region':region,'zone':machine['zone'],'provisioning_model':'STANDARD',
        'machine_type':'g2-standard-4','gpu_count':1,'vcpus':4,'ram_gib':16,'gpu_model':'NVIDIA L4',
        'gpu_usd_per_hour':gpu,'cpu_memory_usd_per_hour':cpu_ram,'gpu_cpu_memory_usd_per_hour':gpu+cpu_ram,
        'resource_skus':selected,'catalog_retrieved_at_utc':snapshot['retrieved_at_utc'],'source_url':CATALOG,
        'invoice_claim':False,'coupon_credits_applied':False,
        'scope':'Public regional list rates; service wall-time costs exclude session loading/idle, disk and network, accounted separately.'}
