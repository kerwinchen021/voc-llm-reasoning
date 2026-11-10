import copy
import unittest

from scripts.verify_resource_prices import CATALOG,DESCRIPTIONS,STANDARD_DESCRIPTIONS,verify


class ResourcePriceTests(unittest.TestCase):
    def test_flex_requires_defined_duration_gpu_and_regular_cpu_ram(self):
        snapshot,machine=self.fixture();snapshot['region']='us-central1';machine['zone']='us-central1-b'
        for resource,row in zip(('gpu','cpu','ram'),snapshot['skus']):
            row['description']=STANDARD_DESCRIPTIONS[resource].replace('Virginia','Americas')
            row['category']['usageType']='OnDemand';row['serviceRegions']=['us-central1','us-east1','us-west1']
        with self.assertRaises(ValueError):verify(snapshot,machine,'FLEX_START')
        snapshot['skus'][0]['description']=snapshot['skus'][0]['description'].replace('GPU running','GPU attached to DWS Defined Duration VMs running')
        self.assertEqual(verify(snapshot,machine,'FLEX_START')['provisioning_model'],'FLEX_START')
        with self.assertRaises(ValueError):verify(snapshot,machine,'STANDARD')

    def test_central_t4_requires_americas_regular_skus_and_fifteen_gib(self):
        snapshot,machine=self.fixture();snapshot['region']='us-central1';machine['zone']='us-central1-b'
        for resource,row in zip(('gpu','cpu','ram'),snapshot['skus']):
            row['description']=STANDARD_DESCRIPTIONS[resource].replace('Virginia','Americas')
            row['category']['usageType']='OnDemand';row['serviceRegions']=['us-central1','us-east1','us-west1']
            row['pricingInfo'][0]['pricingExpression']['tieredRates'][0]['unitPrice']['nanos']={'gpu':350000000,'cpu':31611000,'ram':4237000}[resource]
        result=verify(snapshot,machine,'STANDARD')
        self.assertAlmostEqual(result['gpu_cpu_memory_usd_per_hour'],.539999)
        self.assertEqual(result['region'],'us-central1');self.assertEqual(result['zone'],'us-central1-b')
        machine.update(name='n1-highmem-2',guestCpus=2,memoryMb=13312)
        small=verify(snapshot,machine,'STANDARD')
        self.assertAlmostEqual(small['gpu_cpu_memory_usd_per_hour'],.468303)
        self.assertEqual(small['vcpus'],2);self.assertEqual(small['ram_gib'],13)
        machine['memoryMb']=14336
        with self.assertRaises(ValueError):verify(snapshot,machine,'STANDARD')
        with self.assertRaises(ValueError):verify(snapshot,machine,'SPOT')

    def test_same_region_recovery_keeps_rate_and_actual_zone(self):
        snapshot,machine=self.fixture()
        for zone in ('us-east4-b','us-east4-c'):
            machine['zone']=zone
            result=verify(snapshot,machine)
            self.assertEqual(result['zone'],zone)
            self.assertAlmostEqual(result['gpu_usd_per_hour'],.2129)
        machine['zone']='us-central1-a'
        with self.assertRaises(ValueError):verify(snapshot,machine)

    def test_standard_and_spot_skus_cannot_be_interchanged(self):
        snapshot,machine=self.fixture()
        for resource,row in zip(('gpu','cpu','ram'),snapshot['skus']):
            row['description']=STANDARD_DESCRIPTIONS[resource];row['category']['usageType']='OnDemand'
        result=verify(snapshot,machine,'STANDARD')
        self.assertEqual(result['provisioning_model'],'STANDARD')
        with self.assertRaises(ValueError):verify(snapshot,machine,'SPOT')
        snapshot['skus'][0]['category']['usageType']='Preemptible'
        with self.assertRaises(ValueError):verify(snapshot,machine,'STANDARD')
    def fixture(self):
        skus=[]
        for resource,description in DESCRIPTIONS.items():
            nanos={'gpu':212900000,'cpu':16630000,'ram':2232000}[resource]
            skus.append({'skuId':resource,'description':description,'serviceRegions':['us-east4'],
                'category':{'usageType':'Preemptible'},'pricingInfo':[{'effectiveTime':'2026-11-09T08:00:00Z',
                'currencyConversionRate':1,'pricingExpression':{'usageUnit':'GiBy.h' if resource=='ram' else 'h',
                'displayQuantity':1,'tieredRates':[{'startUsageAmount':0,'unitPrice':{'currencyCode':'USD','units':'0','nanos':nanos}}]}}]})
        return {'source_url':CATALOG,'complete':True,'currency':'USD','region':'us-east4',
                'retrieved_at_utc':'2026-11-10T04:10:00Z','skus':skus},\
               {'name':'n1-standard-4','zone':'us-east4-a','guestCpus':4,'memoryMb':15360}

    def test_counts_gpu_cpu_and_gib_without_applying_credit_or_guard(self):
        snapshot,machine=self.fixture();result=verify(snapshot,machine)
        self.assertAlmostEqual(result['gpu_usd_per_hour'],.2129)
        self.assertAlmostEqual(result['cpu_memory_usd_per_hour'],.1)
        self.assertAlmostEqual(result['gpu_cpu_memory_usd_per_hour'],.3129)
        self.assertFalse(result['invoice_claim']);self.assertFalse(result['coupon_credits_applied'])

    def test_rejects_wrong_region_provisioning_units_future_price_or_resources(self):
        snapshot,machine=self.fixture()
        for change in ('region','usage','unit','future','resources'):
            s=copy.deepcopy(snapshot);m=dict(machine)
            if change=='region':s['skus'][0]['serviceRegions']=['us-central1']
            if change=='usage':s['skus'][0]['category']['usageType']='OnDemand'
            if change=='unit':s['skus'][2]['pricingInfo'][0]['pricingExpression']['usageUnit']='h'
            if change=='future':s['skus'][0]['pricingInfo'][0]['effectiveTime']='2027-01-01T00:00:00Z'
            if change=='resources':m['memoryMb']=16384
            with self.subTest(change=change),self.assertRaises(ValueError):verify(s,m)


if __name__=='__main__':unittest.main()
