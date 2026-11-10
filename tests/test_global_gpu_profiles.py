import copy
import unittest

from scripts.global_gpu_profiles import runtime_guard,verify
from scripts.verify_resource_prices import CATALOG


class GlobalProfileTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for name,rate,unit in [('Nvidia L4 GPU',560040239,'h'),('G2 Instance Core',24988212,'h'),('G2 Instance Ram',2927448,'GiBy.h')]:
            rows.append({'skuId':name,'description':name+' running in Americas','serviceRegions':['us-central1','us-east1','us-west1'],
                'category':{'usageType':'OnDemand'},'pricingInfo':[{'effectiveTime':'2026-11-10T08:00:00Z','currencyConversionRate':1,
                'pricingExpression':{'usageUnit':unit,'displayQuantity':1,'tieredRates':[{'startUsageAmount':0,
                'unitPrice':{'currencyCode':'USD','units':'0','nanos':rate}}]}}]})
        return {'source_url':CATALOG,'complete':True,'currency':'USD','region':'global',
                'retrieved_at_utc':'2026-11-10T19:00:00Z','skus':rows}

    def test_global_regular_sku_uses_region_hardware_and_true_units(self):
        r=verify(self.fixture(),'us-west1','g2-standard-4','nvidia-l4','us-west1-b')
        self.assertAlmostEqual(r['gpu_cpu_memory_usd_per_hour'],.706832255)
        self.assertEqual(r['conservative_hourly_guard_usd'],1.)
        self.assertEqual(r['zone'],'us-west1-b')

    def test_no_commitment_spot_duration_or_ambiguous_price_can_pass(self):
        for change in ('duration','spot','commitment','duplicate','wrong_unit'):
            s=copy.deepcopy(self.fixture())
            if change=='duration':s['skus'][0]['description']='Nvidia L4 GPU attached to DWS Defined Duration VMs running in Americas'
            if change=='spot':s['skus'][0]['category']['usageType']='Preemptible'
            if change=='commitment':s['skus'][0]['category']['usageType']='Commit1Yr'
            if change=='duplicate':s['skus'].append(copy.deepcopy(s['skus'][0]))
            if change=='wrong_unit':s['skus'][2]['pricingInfo'][0]['pricingExpression']['usageUnit']='h'
            with self.subTest(change=change),self.assertRaises(ValueError):verify(s,'us-west1','g2-standard-4','nvidia-l4')

    def test_cost_weighted_runtime_never_resets_total_allowance(self):
        for prior in (31.605833333333333,33.25,37.):
            for rate in (1.,1.2,3.3):
                p=runtime_guard(prior,rate)
                self.assertLessEqual(p['worst_project_planning_usd'],44.75)
                self.assertLessEqual(p['provider_running_seconds_limit'],36000)
                self.assertEqual(p['prior_conservative_planning_usd'],prior)
        with self.assertRaises(ValueError):runtime_guard(44.,3.3)
        with self.assertRaises(ValueError):runtime_guard(0.,1.,limit=60.)

    def test_zone_and_machine_gpu_family_mismatch_are_rejected(self):
        with self.assertRaises(ValueError):verify(self.fixture(),'us-west1','g2-standard-4','nvidia-tesla-t4')
        with self.assertRaises(ValueError):verify(self.fixture(),'us-west1','g2-standard-4','nvidia-l4','europe-west1-b')


if __name__=='__main__':unittest.main()
