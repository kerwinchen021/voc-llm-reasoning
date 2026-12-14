import copy
import unittest

from scripts.verify_l4_prices import DESCRIPTIONS
from scripts.verify_resource_prices import CATALOG, verify


class L4PriceTests(unittest.TestCase):
    def test_shared_americas_sku_keeps_explicit_region_and_actual_zone(self):
        snapshot,machine=self.fixture()
        for region,zone in [('us-east1','us-east1-d'),('us-west1','us-west1-b')]:
            snapshot['region']=region;machine['zone']=zone
            r=verify(snapshot,machine,'STANDARD')
            self.assertEqual(r['region'],region);self.assertEqual(r['zone'],zone)
            self.assertAlmostEqual(r['gpu_cpu_memory_usd_per_hour'],.706832255)

    def fixture(self):
        rows=[]
        for name,description in DESCRIPTIONS.items():
            rows.append({'skuId':name,'description':description,'serviceRegions':['us-central1','us-east1','us-west1'],
                'category':{'usageType':'OnDemand'},'pricingInfo':[{'effectiveTime':'2026-11-10T08:00:00Z',
                'currencyConversionRate':1,'pricingExpression':{'usageUnit':'GiBy.h' if name=='ram' else 'h',
                'displayQuantity':1,'tieredRates':[{'startUsageAmount':0,'unitPrice':{'currencyCode':'USD','units':'0',
                    'nanos':{'gpu':560040239,'cpu':24988212,'ram':2927448}[name]}}]}}]})
        return {'source_url':CATALOG,'complete':True,'currency':'USD','region':'us-central1',
                'retrieved_at_utc':'2026-11-10T18:00:00Z','skus':rows},\
               {'name':'g2-standard-4','zone':'us-central1-a','guestCpus':4,'memoryMb':16384}

    def test_regular_g2_uses_one_l4_four_cores_and_sixteen_gib(self):
        snapshot,machine=self.fixture();r=verify(snapshot,machine,'STANDARD')
        self.assertAlmostEqual(r['gpu_cpu_memory_usd_per_hour'],.706832255)
        self.assertEqual(r['gpu_model'],'NVIDIA L4');self.assertFalse(r['invoice_claim'])

    def test_rejects_discounted_or_duration_sku_wrong_region_and_resources(self):
        snapshot,machine=self.fixture()
        for change in ('spot','duration','wrong_region','wrong_ram','future'):
            s=copy.deepcopy(snapshot);m=dict(machine)
            if change=='spot':s['skus'][0]['category']['usageType']='Preemptible'
            if change=='duration':s['skus'][0]['description']='Nvidia L4 GPU attached to DWS Defined Duration VMs running in Americas'
            if change=='wrong_region':m['zone']='us-east4-a'
            if change=='wrong_ram':m['memoryMb']=15360
            if change=='future':s['skus'][0]['pricingInfo'][0]['effectiveTime']='2027-01-01T00:00:00Z'
            with self.subTest(change=change),self.assertRaises(ValueError):verify(s,m,'STANDARD')
        with self.assertRaises(ValueError):verify(snapshot,machine,'SPOT')


if __name__=='__main__':unittest.main()
